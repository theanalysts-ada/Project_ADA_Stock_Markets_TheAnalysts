"""Part IV exploration: types of corporate news found without predefined labels.

Each 8-K lists the SEC items it reports ("2.02,7.01,9.01"). We treat the items as the words of a
short document, weight them with TF-IDF (rare items count more) and group filings with k-means.
A cluster is a combination of events that firms tend to report together, which a single SEC
category does not capture.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from statsmodels.stats.multitest import multipletests

# Item numbers used until August 2004, translated to the current numbering.
OLD_ITEMS = {
    "1": "5.01", "2": "2.01", "3": "1.03", "4": "4.01", "5": "8.01", "6": "5.02",
    "7": "9.01", "8": "5.03", "9": "7.01", "10": "5.05", "11": "5.04", "12": "2.02",
}
# Item 9.01 only lists the attached exhibits: it says nothing about the event.
IGNORED_ITEMS = {"9.01", ""}
ITEM_NAMES = {
    "1.01": "Material agreement", "1.02": "Agreement ended", "1.03": "Bankruptcy",
    "2.01": "Acquisition or sale", "2.02": "Earnings", "2.03": "New debt", "2.04": "Debt acceleration",
    "2.05": "Restructuring", "2.06": "Impairment", "3.01": "Delisting notice", "3.02": "Equity sale",
    "3.03": "Shareholder rights", "4.01": "Auditor change", "4.02": "Restatement", "5.01": "Change of control",
    "5.02": "Executive change", "5.03": "Bylaws change", "5.04": "Plan blackout", "5.05": "Ethics code",
    "5.07": "Shareholder vote", "7.01": "Investor disclosure", "8.01": "Other events",
}
# An item present in at least half of a cluster's filings enters its name.
NAME_SHARE = 50
# Filings are close to discrete item combinations, so the silhouette score keeps rising with k
# (0.57 at k = 4, 0.90 at k = 28) and cannot pick k. Ten types keep the results readable.
N_TYPES = 10
# Silhouette distances are pairwise, so they are computed on a random sample of filings.
SILHOUETTE_SAMPLE = 5_000


def item_documents(items: pd.Series) -> pd.Series:
    """'12,7' -> '2.02': current item numbers, without exhibits, sorted and space-separated.

    Args:
        items: Raw SEC item lists, one string per filing (e.g. "2.02,9.01").

    Returns:
        One item document per filing, with the same index (empty string when no item is left).
    """
    def clean(raw: str) -> str:
        """Current item codes of one filing, without ignored items, sorted.

        Args:
            raw: Comma-separated item list of one filing.

        Returns:
            The item codes, space-separated.
        """
        codes = {OLD_ITEMS.get(code.strip(), code.strip()) for code in raw.split(",")}
        return " ".join(sorted(codes - IGNORED_ITEMS))

    items = items.fillna("").astype(str)
    lookup = {raw: clean(raw) for raw in items.unique()}
    return items.map(lookup)


def cluster_items(
    docs: pd.Series, k: int = N_TYPES, ks: range = range(4, 21, 2), seed: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """k-means with k clusters on TF-IDF item vectors, and the silhouette score of each k in ks.

    Identical item combinations are clustered once, weighted by how often they occur.

    Args:
        docs: Item documents from item_documents (no empty ones).
        k: Number of clusters kept.
        ks: Values of k for the silhouette curve (only those below the number of combinations).
        seed: Random seed.

    Returns:
        The cluster of each item combination (indexed by combination), and the silhouette curve
        (indexed by k).
    """
    combos = docs.value_counts()
    vectors = TfidfVectorizer(token_pattern=r"\S+").fit(docs).transform(combos.index)
    rng = np.random.default_rng(seed)
    sample = combos.index.get_indexer(rng.choice(docs.to_numpy(), size=min(SILHOUETTE_SAMPLE, len(docs))))
    scores, labels = {}, {}
    # The silhouette diagnostic needs fewer clusters than distinct combinations.
    for n in sorted({k, *(n for n in ks if n < len(combos))}):
        fit = KMeans(n, n_init=10, random_state=seed).fit(vectors, sample_weight=combos.to_numpy())
        scores[n] = silhouette_score(vectors[sample], fit.labels_[sample])
        labels[n] = fit.labels_
    return pd.Series(labels[k], index=combos.index), pd.Series(scores, name="silhouette").rename_axis("k")


def cluster_profiles(docs: pd.Series, combo_labels: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Share of filings (%) of each cluster that report each item, and a readable name per cluster.

    Args:
        docs: Item documents from item_documents.
        combo_labels: Cluster of each item combination, from cluster_items.

    Returns:
        One row per named cluster, sorted by size: number of filings and share of filings reporting
        each item (%), rounded to 1 decimal; and the cluster name of each combination.
    """
    combos = docs.value_counts()
    present = combos.index.to_series().str.get_dummies(sep=" ").mul(combos, axis=0)
    cluster = combo_labels.loc[combos.index]
    size = combos.groupby(cluster).sum()
    profile = 100 * present.groupby(cluster).sum().div(size, axis=0)

    names = {}
    for label, shares in profile.iterrows():
        main = shares[shares >= NAME_SHARE].sort_values(ascending=False).index[:3]
        name = " + ".join(ITEM_NAMES.get(code, code) for code in main)
        names[label] = name or f"Mixed ({ITEM_NAMES.get(shares.idxmax(), shares.idxmax())})"
    names = pd.Series(names)
    # Two clusters can share their main items: number the repeats.
    names += names.groupby(names).cumcount().map(lambda n: f" ({n + 1})" if n else "")

    profile = profile.rename(index=names, columns=lambda code: f"{code} {ITEM_NAMES.get(code, '')}".strip())
    profile.insert(0, "filings", size.rename(names))
    profile = profile.sort_values("filings", ascending=False)
    return profile.round(1), combo_labels.map(names)


def news_type_flags(typed: pd.DataFrame) -> pd.DataFrame:
    """One news type per issuer, session and half (night / day).

    When an issuer files several 8-Ks in the same half-session, the one with the most items is kept.

    Args:
        typed: Timed 8-Ks with cik, i, timing, doc and news_type.

    Returns:
        One row per (cik, i): night_type and day_type (missing when nothing was filed in that half).
    """
    typed = typed.assign(n_items=typed["doc"].str.count(" ") + 1)
    typed = typed.sort_values("n_items", ascending=False).drop_duplicates(["cik", "i", "timing"])
    flags = typed.pivot(index=["cik", "i"], columns="timing", values="news_type")
    return flags.rename(columns={"night": "night_type", "day": "day_type"}).reset_index()


def news_type_regression(days: pd.DataFrame) -> pd.DataFrame:
    """Signed and absolute abnormal reaction (bp) to each news type.

    A night filing is matched with the overnight return of its session and a day filing with the
    intraday return. Abnormal return = return - mean return of all stocks on the same date, so only
    the event rows enter the regression (no intercept, one dummy per type). Errors are clustered by
    date and stock; p-values are Holm-adjusted over all coefficients of the table.

    Args:
        days: Stock-days with date, ticker, r_night, r_day, night_type and day_type.

    Returns:
        One row per half, outcome and news type: coef (bp), 95% CI, p-value, events and p (Holm),
        rounded to 3 decimals.
    """
    rows = []
    for half in ["night", "day"]:
        r = 10000 * days[f"r_{half}"].astype(float)
        outcomes = {"signed": r, "absolute": r.abs()}
        events = days[f"{half}_type"].notna()
        sample = days.loc[events, ["date", "ticker", f"{half}_type"]]
        X = pd.get_dummies(sample[f"{half}_type"], dtype=float)
        clusters = np.column_stack([pd.factorize(sample["date"])[0], pd.factorize(sample["ticker"])[0]])
        for outcome, y in outcomes.items():
            abnormal = (y - y.groupby(days["date"]).transform("mean"))[events]
            fit = sm.OLS(abnormal, X).fit(cov_type="cluster", cov_kwds={"groups": clusters})
            ci = fit.conf_int()
            for name in X.columns:
                rows.append({
                    "half": half, "outcome": outcome, "news type": name,
                    "coef (bp)": fit.params[name], "CI low": ci.loc[name, 0], "CI high": ci.loc[name, 1],
                    "p-value": fit.pvalues[name], "events": int(X[name].sum()),
                })
    table = pd.DataFrame(rows)
    table["p (Holm)"] = multipletests(table["p-value"], method="holm")[1]
    return table.set_index(["half", "outcome", "news type"]).round(3)


def premium_shares(days: pd.DataFrame) -> pd.DataFrame:
    """Share of stock-days and of the summed overnight return and night - day gap, by overnight news type.

    A ratio above 1 means the news type contributes more to the overnight premium than its frequency.

    Args:
        days: Stock-days with r_night, r_day and night_type.

    Returns:
        One row per overnight news type (and "No overnight 8-K"): stock-days, the three shares (%)
        and the overnight ratio, sorted by stock-days and rounded to 2 decimals.
    """
    groups = days["night_type"].fillna("No overnight 8-K")
    night = days["r_night"].astype(float)
    gap = night - days["r_day"].astype(float)
    table = pd.DataFrame({
        "stock-days": groups.value_counts(),
        "share of stock-days (%)": 100 * groups.value_counts(normalize=True),
        "share of overnight returns (%)": 100 * night.groupby(groups).sum() / night.sum(),
        "share of night - day gap (%)": 100 * gap.groupby(groups).sum() / gap.sum(),
    })
    table["overnight ratio"] = table["share of overnight returns (%)"] / table["share of stock-days (%)"]
    return table.sort_values("stock-days", ascending=False).round(2)


def run_news_types(panel: pd.DataFrame, filings: pd.DataFrame, k: int = N_TYPES) -> dict[str, pd.DataFrame | pd.Series]:
    """Cluster the timed original 8-Ks of the panel's issuers and relate each type to returns.

    Args:
        panel: Stock-day panel from build_news_panel.
        filings: Filings with sessions, from assign_sessions, with an items column.
        k: Number of news types.

    Returns:
        silhouette (score per k), profile (cluster_profiles, with the share filed at night),
        reactions (news_type_regression) and premium (premium_shares).
    """
    days = panel.loc[panel["timed"] & ~panel["unknown"], ["date", "ticker", "cik", "i", "r_night", "r_day"]]
    days = days.dropna(subset=["r_night", "r_day"])
    eight_k = filings[
        filings["form"].eq("8-K") & filings["timing"].isin(["night", "day"])
        & filings["cik"].isin(days["cik"].unique()) & filings["date"].between(days["date"].min(), days["date"].max())
    ]
    docs = item_documents(eight_k["items"])
    eight_k, docs = eight_k[docs.ne("")], docs[docs.ne("")]

    combo_labels, silhouette = cluster_items(docs, k)
    profile, combo_names = cluster_profiles(docs, combo_labels)
    typed = eight_k.assign(doc=docs, news_type=docs.map(combo_names))
    night_share = typed.groupby("news_type")["timing"].apply(lambda t: 100 * t.eq("night").mean())
    profile.insert(1, "filed at night (%)", night_share.round(1))

    days = days.merge(news_type_flags(typed), on=["cik", "i"], how="left")
    return {
        "silhouette": silhouette.round(3),
        "profile": profile,
        "reactions": news_type_regression(days),
        "premium": premium_shares(days),
    }
