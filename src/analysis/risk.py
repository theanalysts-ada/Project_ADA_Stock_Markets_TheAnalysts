from collections.abc import Iterator

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis.crime import study_portfolios
from src.data.metadata import exclude_special_etfs
from src.data.quality import FILTERS, apply_quality_filter
from src.data.sample import foreign_stocks
from src.features.calendar import NIGHT_TYPES

BP_PER_UNIT = 10_000
TAIL_FRACTION = 0.05
CI_LOW, CI_HIGH = 0.025, 0.975

# Resample about one trading month at a time to preserve nearby sessions.
BLOCK_SESSIONS = 21
BOOTSTRAP_DRAWS = 1_000
MAIN_SPEC = f"Main, {BLOCK_SESSIONS}-session blocks"

# Regular 16:00-to-09:30 closure: 17 hours 30 minutes.
REFERENCE_NIGHT_HOURS = 17.5
# Pandas numbers Monday as 0. Each night is dated by its reopening.
NIGHT_BY_REOPENING_DAY = {1: "Mon–Tue", 2: "Tue–Wed", 3: "Wed–Thu", 4: "Thu–Fri"}


def risk_samples(df: pd.DataFrame, calendar: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Join each daily portfolio to the calendar, retaining sessions without returns.

    Args:
        df: Filtered daily prices with returns (input of study_portfolios).
        calendar: Night calendar with date, night_type and night_hours (output of build_night_calendar).

    Returns:
        Dictionary {portfolio name: calendar rows merged with that portfolio's daily returns}.
    """
    if calendar["night_hours"].isna().any():
        raise ValueError("Night calendar contains missing closure durations")
    samples = {}
    for name, portfolio in study_portfolios(df).items():
        if portfolio.empty:
            raise ValueError(f"No observations for {name}")
        outside = ~portfolio["date"].isin(calendar["date"])
        if outside.any():
            # Limit the error message to five example dates.
            dates = portfolio.loc[outside, "date"].dt.strftime("%Y-%m-%d").head(5).tolist()
            raise ValueError(f"Dates absent from the night calendar: {dates}")
        samples[name] = calendar.merge(portfolio, on="date", how="left", validate="one_to_one")
    return samples


def _daily_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Order market nights and reject duplicate dates or infinite returns.

    Args:
        df: One portfolio's daily table with date and r_night.

    Returns:
        The table sorted by date, with r_night as float.
    """
    if df["date"].duplicated().any():
        raise ValueError("Risk analysis requires one observation per date; aggregate tickers first")
    data = df.sort_values("date").reset_index(drop=True)
    data["r_night"] = data["r_night"].astype("float64")
    if np.isinf(data["r_night"]).any():
        raise ValueError("Overnight returns must be finite or missing")
    return data


def _routine_nights(data: pd.DataFrame) -> pd.DataFrame:
    """Exclude exceptional returns while retaining the session grid for bootstrap blocks.

    Args:
        data: Daily table with night_type and r_night.

    Returns:
        A copy of data where r_night is NaN on exceptional closures.
    """
    routine = data.copy()
    routine.loc[routine["night_type"] == "Exceptional closure", "r_night"] = np.nan
    return routine


def _block_samples(data: pd.DataFrame, block: int, n: int, seed: int) -> Iterator[pd.DataFrame]:
    """Resample complete session rows in contiguous blocks, retaining missing returns.

    Args:
        data: Table with one row per session.
        block: Number of consecutive sessions in each block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        A generator of n resampled tables, each with the same number of rows as data.
    """
    # Blocks must fit the sample; an interval needs more than one bootstrap draw.
    if not 1 <= block <= len(data) or n < 2:
        raise ValueError("block must be between 1 and the sample size; n must be at least 2")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(data) / block))
    for _ in range(n):
        starts = rng.integers(0, len(data) - block + 1, size=n_blocks)
        positions = np.concatenate([np.arange(start, start + block) for start in starts])
        yield data.iloc[positions[:len(data)]]


def _bootstrap_nights(data: pd.DataFrame, block: int, n: int, seed: int) -> pd.DataFrame:
    """Average returns by night type in each block-bootstrap sample.

    Args:
        data: Daily table with night_type and r_night.
        block: Number of consecutive sessions in each block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        One row per bootstrap sample, one column per observed night type (mean return, decimal form).
    """
    observed = data.loc[data["r_night"].notna(), "night_type"].dropna().unique()
    names = [name for name in NIGHT_TYPES if name in observed]
    if not names:
        raise ValueError("No observed overnight returns with a night type")

    return _bootstrap_group_means(data["r_night"], data["night_type"], names, block, n, seed)


def _bootstrap_group_means(returns: pd.Series, groups: pd.Series, names: list[str] | pd.Index, block: int, n: int,
                           seed: int) -> pd.DataFrame:
    """Average returns by group while resampling the full session grid.

    Args:
        returns: Overnight return of each session (decimal form).
        groups: Group label of each session, aligned with returns.
        names: Groups to keep, in column order.
        block: Number of consecutive sessions in each block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        One row per bootstrap sample, one column per group in names (mean return, decimal form).
    """
    sessions = pd.DataFrame({"group": groups, "r_night": returns})
    draws = []
    for sample in _block_samples(sessions, block, n, seed):
        means = sample.groupby("group", observed=True)["r_night"].mean()
        draws.append(means.reindex(names))
    return pd.DataFrame(draws).reset_index(drop=True)


def risk_type_analysis(samples: dict[str, pd.DataFrame], reference: str = "Weekday", block: int = BLOCK_SESSIONS,
                       n: int = BOOTSTRAP_DRAWS, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return routine-closure means and contrasts with 95% block-bootstrap intervals.

    Results are in basis points per night. Excluded and missing returns remain in the session
    sequence when sampling blocks. Intervals omit draws missing a category and
    are pointwise, without adjustment for multiple comparisons.

    Args:
        samples: Output of risk_samples.
        reference: Night type that the other types are compared with.
        block: Number of consecutive sessions in each bootstrap block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        Two tables: one row per portfolio and night type (n nights, mean hours, mean in bp and its 95% CI),
        and one row per portfolio and contrast with the reference (gap in bp and its 95% CI).
    """
    summaries, contrasts = [], []
    for name, data in samples.items():
        data = _routine_nights(_daily_sample(data))

        draws = _bootstrap_nights(data, block, n, seed)
        if reference not in draws.columns:
            raise ValueError(f"No observed nights for reference type {reference}")

        observed = data.loc[data["r_night"].notna()]
        summary = observed.groupby("night_type", observed=True).agg(
            n_nights=("r_night", "size"), mean_hours=("night_hours", "mean"),
            mean_return=("r_night", "mean"),
        ).reindex(draws.columns)

        summary["mean (bp)"] = BP_PER_UNIT * summary.pop("mean_return")
        summary["CI 95% low"] = BP_PER_UNIT * draws.quantile(CI_LOW)
        summary["CI 95% high"] = BP_PER_UNIT * draws.quantile(CI_HIGH)

        summary = summary.rename(columns={"n_nights": "n nights", "mean_hours": "mean hours"})
        summary["portfolio"] = name
        summaries.append(summary.rename_axis("night_type").reset_index())

        # Subtract within each draw to preserve covariance with the reference.
        differences = draws.subtract(draws[reference], axis="index").drop(columns=reference)

        means = summary["mean (bp)"]
        contrast = pd.DataFrame({
            "gap (bp)": means.drop(reference) - means.loc[reference],
            "CI 95% low": BP_PER_UNIT * differences.quantile(CI_LOW),
            "CI 95% high": BP_PER_UNIT * differences.quantile(CI_HIGH),
        })

        contrast.index = contrast.index.astype(str) + " - " + reference
        contrast["portfolio"] = name
        contrasts.append(contrast.rename_axis("contrast").reset_index())

    return pd.concat(summaries, ignore_index=True), pd.concat(contrasts, ignore_index=True)


# Closure duration and robustness checks

def _duration_fit(data: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Fit return = mu + beta * (hours - 17.5), in basis points.

    Args:
        data: Daily table with r_night and night_hours.

    Returns:
        The fitted OLS model (coefficients const and night_hours).
    """
    observed = data.dropna(subset=["r_night", "night_hours"])
    # Two fitted coefficients require varying hours and at least one residual degree of freedom.
    if len(observed) < 3 or observed["night_hours"].nunique() < 2:
        raise ValueError("Each regression sample needs at least three nights and varying durations")
    hours = observed["night_hours"].astype("float64") - REFERENCE_NIGHT_HOURS
    design = sm.add_constant(hours, has_constant="add")
    return sm.OLS(BP_PER_UNIT * observed["r_night"], design).fit()


def _bootstrap_duration(df: pd.DataFrame, block: int, n: int, seed: int) -> tuple[
        sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:
    """Fit the observed sample and resample duration-return pairs in session blocks.

    Args:
        df: Daily table with date, night_hours and r_night.
        block: Number of consecutive sessions in each block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        The fit on the observed sample, and one row of coefficients (const, night_hours) per bootstrap sample.
    """
    data = _daily_sample(df)[["night_hours", "r_night"]]
    fit = _duration_fit(data)
    draws = [_duration_fit(sample).params for sample in _block_samples(data, block, n, seed)]
    return fit, pd.DataFrame(draws).reset_index(drop=True)


def _regression_result(fit: sm.regression.linear_model.RegressionResultsWrapper, draws: pd.DataFrame,
                       block: int) -> dict:
    """Report coefficients and bootstrap intervals; mu - 17.5 * beta tests proportionality.

    Args:
        fit: Fit on the observed sample (output of _duration_fit).
        draws: Bootstrap coefficients (second output of _bootstrap_duration).
        block: Number of consecutive sessions in each block.

    Returns:
        A dict: mu (bp/night), beta (bp/hour) and the proportionality gap (bp), each with its 95% CI,
        number of nights, block size, number of resamples and R-squared.
    """
    low, high = draws.quantile(CI_LOW), draws.quantile(CI_HIGH)
    gap = draws["const"] - REFERENCE_NIGHT_HOURS * draws["night_hours"]
    return {
        "mu (bp/night)": fit.params["const"],
        "mu CI low": low["const"], "mu CI high": high["const"],
        "beta (bp/hour)": fit.params["night_hours"],
        "CI 95% low": low["night_hours"], "CI 95% high": high["night_hours"],
        "proportionality gap (bp)": fit.params["const"] - REFERENCE_NIGHT_HOURS * fit.params["night_hours"],
        "proportionality CI low": gap.quantile(CI_LOW),
        "proportionality CI high": gap.quantile(CI_HIGH),
        "n nights": int(fit.nobs), "block sessions": block,
        "bootstrap resamples": len(draws), "R-squared": fit.rsquared,
    }


def duration_regression(df: pd.DataFrame, block: int = BLOCK_SESSIONS, n: int = BOOTSTRAP_DRAWS,
                        seed: int = 0) -> dict:
    """Return duration estimates and percentile block-bootstrap intervals.

    Args:
        df: Daily table with date, night_hours and r_night.
        block: Number of consecutive sessions in each block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        A dict of coefficients and intervals (output of _regression_result).
    """
    fit, draws = _bootstrap_duration(df, block, n, seed)
    return _regression_result(fit, draws, block)


def _prediction_curve(fit: sm.regression.linear_model.RegressionResultsWrapper, draws: pd.DataFrame,
                      data: pd.DataFrame) -> pd.DataFrame:
    """Predict routine-closure means with pointwise bootstrap intervals.

    Args:
        fit: Fit on the observed sample (output of _duration_fit).
        draws: Bootstrap coefficients (second output of _bootstrap_duration).
        data: Daily table with night_type, night_hours and r_night.

    Returns:
        200 rows over the observed range of hours: night_hours, mean (bp) and its 95% CI.
    """
    routine = data.loc[(data["night_type"] != "Exceptional closure") & data["r_night"].notna()]
    if routine.empty:
        raise ValueError("Need observed routine closures to plot duration predictions")
    # 200 grid points give a smooth fitted line without a large prediction table.
    hours = np.linspace(routine["night_hours"].min(), routine["night_hours"].max(), 200)
    rows = []
    for hour in hours:
        extra_hours = hour - REFERENCE_NIGHT_HOURS
        bootstrap_returns = draws["const"] + draws["night_hours"] * extra_hours
        low, high = bootstrap_returns.quantile([CI_LOW, CI_HIGH])
        rows.append({
            "night_hours": hour,
            "mean (bp)": fit.params["const"] + fit.params["night_hours"] * extra_hours,
            "CI 95% low": low,
            "CI 95% high": high,
        })
    return pd.DataFrame(rows)


def duration_analysis(samples: dict[str, pd.DataFrame], n: int = BOOTSTRAP_DRAWS,
                      seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the duration model and robustness checks over the full study period.

    The main model uses routine closures, simple returns and 21-session blocks.
    Its bootstrap draws also supply the prediction bands.

    Args:
        samples: Output of risk_samples.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        Two tables: one row per portfolio and specification (output of _regression_result),
        and the prediction curve of the main model for each portfolio.
    """
    results, predictions = [], []
    for name, data in samples.items():
        all_nights = data
        data = _routine_nights(data)
        fit, draws = _bootstrap_duration(data, BLOCK_SESSIONS, n, seed)
        row = _regression_result(fit, draws, block=BLOCK_SESSIONS)
        row.update(portfolio=name, specification=MAIN_SPEC)
        results.append(row)
        curve = _prediction_curve(fit, draws, data)
        curve["portfolio"] = name
        predictions.append(curve)

        # 5 and 63 sessions approximate a week and a quarter: shorter/longer dependence checks.
        checks = [("5-session blocks", data, 5), ("63-session blocks", data, 63),
                  ("Include exceptional full-day closures", all_nights, BLOCK_SESSIONS)]
        for specification, subset, block in checks:
            row = duration_regression(subset, block=block, n=n, seed=seed)
            row.update(portfolio=name, specification=specification)
            results.append(row)
    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True)


def risk_filter_comparison(prices: pd.DataFrame, calendar: pd.DataFrame, start_year: int, meta: pd.DataFrame,
                           n: int = BOOTSTRAP_DRAWS, seed: int = 0) -> pd.DataFrame:
    """Fit routine closures under alternative quality filters.

    The liquidity filter is skipped.

    Args:
        prices: Daily prices with returns, dollar volume and the quality flags.
        calendar: Night calendar (output of build_night_calendar).
        start_year: Data before this year is ignored.
        meta: Ticker metadata, used to drop the special ETFs.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        One row per filter and portfolio: the output of duration_regression, with portfolio and filter.
    """
    columns = ["date", "ticker", "asset_type", "r_night", "r_day", "dollar_volume"]
    for drop_flags in FILTERS.values():
        for flag in drop_flags:
            if flag not in columns:
                columns.append(flag)
    # Match the baseline universe so only the quality filter varies.
    prices = prices.loc[~prices["ticker"].isin(foreign_stocks()), columns]

    results = []
    for filter_name, drop_flags in FILTERS.items():
        if filter_name == "liquidity":
            continue
        sample = apply_quality_filter(prices, start_year=start_year, drop_flags=drop_flags)
        sample = exclude_special_etfs(sample, meta)
        for name, data in risk_samples(sample, calendar).items():
            row = duration_regression(_routine_nights(data), n=n, seed=seed)
            row.update(portfolio=name, filter=filter_name)
            results.append(row)
    return pd.DataFrame(results)


# Risk by holding period and calendar effects

def _risk_periods(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the session grid intact and match night and day on the same dates.

    Args:
        data: Daily table with date, night_type, r_night and r_day.

    Returns:
        One row per session, columns Overnight, Intraday, Weekday and Weekend (returns in bp, NaN when not used).
    """
    data = _routine_nights(_daily_sample(data))
    paired = data["r_night"].notna() & data["r_day"].notna()
    return pd.DataFrame({
        "Overnight": data["r_night"].where(paired),
        "Intraday": data["r_day"].where(paired),
        "Weekday": data["r_night"].where(data["night_type"].eq("Weekday")),
        "Weekend": data["r_night"].where(data["night_type"].eq("Weekend")),
    }, dtype=float) * BP_PER_UNIT


def _risk_measures(values: np.ndarray) -> np.ndarray:
    """Compute sample volatility and the mean of the bottom 5% by rank.

    Args:
        values: Returns of one period; non-finite values are ignored.

    Returns:
        Array [volatility, mean of the worst 5%], NaN if fewer than two values.
    """
    observed = values[np.isfinite(values)]
    if len(observed) < 2:
        return np.array([np.nan, np.nan])
    count = int(np.ceil(TAIL_FRACTION * len(observed)))
    tail = np.partition(observed, count - 1)[:count]
    return np.array([observed.std(ddof=1), tail.mean()])


def risk_profiles(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare matched night/day returns and weekday/weekend risk per holding period.

    Args:
        samples: Output of risk_samples.

    Returns:
        One row per portfolio and period: comparison, n periods, mean, volatility and worst 5% mean (bp).
    """
    rows = []
    for name, data in samples.items():
        for period, returns in _risk_periods(data).items():
            volatility, tail = _risk_measures(returns.to_numpy())
            comparison = "Night and day" if period in ("Overnight", "Intraday") else "Routine closures"
            rows.append({
                "portfolio": name, "comparison": comparison, "period": period,
                "n periods": returns.count(), "mean (bp)": returns.mean(),
                "volatility (bp)": volatility, "worst 5% mean (bp)": tail,
            })
    return pd.DataFrame(rows)


def _risk_differences(periods: pd.DataFrame) -> np.ndarray:
    """Recompute the tail cutoffs separately for each period in each draw.

    Args:
        periods: Output of _risk_periods, or a bootstrap sample of it.

    Returns:
        2 x 2 array: rows Overnight − Intraday and Weekend − Weekday, columns volatility and worst 5% mean (bp).
    """
    measures = {key: _risk_measures(values.to_numpy()) for key, values in periods.items()}
    return np.array([measures["Overnight"] - measures["Intraday"],
                     measures["Weekend"] - measures["Weekday"]])


def risk_gaps(samples: dict[str, pd.DataFrame], block: int = BLOCK_SESSIONS, n: int = BOOTSTRAP_DRAWS,
              seed: int = 0) -> pd.DataFrame:
    """Use the same resampled sessions for both sides of each risk difference.

    Args:
        samples: Output of risk_samples.
        block: Number of consecutive sessions in each bootstrap block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        One row per portfolio and difference: volatility and worst 5% mean gaps (bp), each with its 95% CI.
    """
    rows = []
    for name, data in samples.items():
        periods = _risk_periods(data)
        gaps = _risk_differences(periods)
        draws = [_risk_differences(sample) for sample in _block_samples(periods, block, n, seed)]
        low, high = np.nanquantile(draws, [CI_LOW, CI_HIGH], axis=0)
        for i, label in enumerate(["Overnight − Intraday", "Weekend − Weekday"]):
            row = {"portfolio": name, "difference": label}
            for j, metric in enumerate(["volatility", "worst 5% mean"]):
                row[metric] = gaps[i, j]
                row[metric + " low"] = low[i, j]
                row[metric + " high"] = high[i, j]
            rows.append(row)
    return pd.DataFrame(rows)


def _calendar_contrasts(data: pd.DataFrame, groups: pd.Series, reference: str, block: int, n: int,
                        seed: int) -> pd.DataFrame:
    """Report intervals for each mean and for its paired gap to the reference.

    The reference has a zero gap and no gap interval.

    Args:
        data: Daily table with r_night.
        groups: Group label of each session, NaN for sessions not compared.
        reference: Group that the others are compared with.
        block: Number of consecutive sessions in each bootstrap block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        One row per group: n nights, mean (bp) with its 95% CI, and gap to the reference (bp) with its 95% CI.
    """
    observed = data["r_night"].notna() & groups.notna()
    grouped = data.loc[observed, "r_night"].groupby(groups[observed], observed=True)
    counts, means = grouped.size(), grouped.mean()
    if reference not in means:
        raise ValueError(f"No observed nights for reference group {reference}")
    draws = _bootstrap_group_means(data["r_night"], groups, means.index, block, n, seed)
    gaps = draws.subtract(draws[reference], axis="index").drop(columns=reference)
    return pd.DataFrame({
        "n nights": counts,
        "mean (bp)": BP_PER_UNIT * means,
        "mean CI 95% low": BP_PER_UNIT * draws.quantile(CI_LOW),
        "mean CI 95% high": BP_PER_UNIT * draws.quantile(CI_HIGH),
        "gap (bp)": BP_PER_UNIT * (means - means[reference]),
        "CI 95% low": BP_PER_UNIT * gaps.quantile(CI_LOW),
        "CI 95% high": BP_PER_UNIT * gaps.quantile(CI_HIGH),
    }).rename_axis("group").reset_index()


def _holiday_groups(night_types: pd.Series, regular: pd.Series) -> pd.Series:
    """Label regular nights on either side of a scheduled holiday closure.

    Args:
        night_types: Night type of each session.
        regular: True for regular weekday nights of standard length.

    Returns:
        "Near a holiday" or "Other regular nights" for regular nights, NaN otherwise.
    """
    holiday = night_types.isin(["Midweek holiday", "Long weekend"])
    # Shift on the full calendar so excluded nights still occupy their session.
    adjacent = holiday.shift(-1, fill_value=False) | holiday.shift(1, fill_value=False)
    labels = adjacent.map({True: "Near a holiday", False: "Other regular nights"})
    return labels.where(regular)


def _matched_holiday_gap(sessions: pd.DataFrame) -> float:
    """Weight within-weekday differences by the weekday mix of holiday-adjacent nights.

    Args:
        sessions: Table with return (bp), weekday and near (True near a holiday).

    Returns:
        Mean gap (bp) between holiday-adjacent nights and ordinary nights of the same weekday,
        NaN if a weekday has no ordinary night.
    """
    observed = sessions.dropna()
    near = observed["near"]
    ordinary = observed.loc[~near].groupby("weekday")["return"].mean()
    adjacent = observed.loc[near]
    matched = adjacent["weekday"].map(ordinary)
    if matched.isna().any():
        return np.nan
    return (adjacent["return"] - matched).mean()


def _holiday_adjustment(data: pd.DataFrame, groups: pd.Series, block: int, n: int,
                        seed: int) -> tuple[float, float, float]:
    """Match after resampling so both weekday means and weights vary across draws.

    Args:
        data: Daily table with date and r_night.
        groups: Output of _holiday_groups.
        block: Number of consecutive sessions in each bootstrap block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        The weekday-matched gap (bp) and the low and high bounds of its 95% CI.
    """
    sessions = pd.DataFrame({
        "return": data["r_night"].where(groups.notna()) * BP_PER_UNIT,
        "weekday": data["date"].dt.dayofweek,
        "near": groups.eq("Near a holiday"),
    })
    gap = _matched_holiday_gap(sessions)
    draws = [_matched_holiday_gap(sample) for sample in _block_samples(sessions, block, n, seed)]
    low, high = np.nanquantile(draws, [CI_LOW, CI_HIGH])
    return gap, low, high


def calendar_comparison(samples: dict[str, pd.DataFrame], block: int = BLOCK_SESSIONS,
                        n: int = BOOTSTRAP_DRAWS, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare regular nights by weekday and by proximity to a holiday.

    Args:
        samples: Output of risk_samples.
        block: Number of consecutive sessions in each bootstrap block.
        n: Number of bootstrap samples.
        seed: Seed of the random generator.

    Returns:
        Two tables (output of _calendar_contrasts per portfolio): weekday nights compared with Mon–Tue,
        and nights near a holiday compared with other regular nights, with the weekday-adjusted gap.
    """
    weekdays, holidays = [], []
    for name, data in samples.items():
        data = _daily_sample(data)
        regular = data["night_type"].eq("Weekday") & data["night_hours"].eq(REFERENCE_NIGHT_HOURS)

        reopening_day = data["date"].dt.dayofweek
        labels = reopening_day.map(NIGHT_BY_REOPENING_DAY).where(regular)
        weekday_order = pd.CategoricalDtype(list(NIGHT_BY_REOPENING_DAY.values()), ordered=True)
        weekday = _calendar_contrasts(data, labels.astype(weekday_order), "Mon–Tue", block, n, seed)
        weekdays.append(weekday.assign(portfolio=name))

        groups = _holiday_groups(data["night_type"], regular)
        holiday = _calendar_contrasts(data, groups, "Other regular nights", block, n, seed)
        adjusted = ["adjusted gap (bp)", "adjusted low", "adjusted high"]
        holiday.loc[holiday["group"].eq("Near a holiday"), adjusted] = _holiday_adjustment(
            data, groups, block, n, seed
        )
        holidays.append(holiday.assign(portfolio=name))

    return pd.concat(weekdays, ignore_index=True), pd.concat(holidays, ignore_index=True)


def run_risk_study(study: pd.DataFrame, calendar: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute the duration, risk and calendar results from the same portfolios.

    Args:
        study: Filtered daily prices with returns (input of risk_samples).
        calendar: Night calendar (output of build_night_calendar).

    Returns:
        Dictionary of tables: summaries, contrasts, results, predictions, profiles, risk_gaps, weekdays, holidays.
    """
    samples = risk_samples(study, calendar)
    summaries, contrasts = risk_type_analysis(samples)
    results, predictions = duration_analysis(samples)
    weekdays, holidays = calendar_comparison(samples)
    return {
        "summaries": summaries,
        "contrasts": contrasts,
        "results": results,
        "predictions": predictions,
        "profiles": risk_profiles(samples),
        "risk_gaps": risk_gaps(samples),
        "weekdays": weekdays,
        "holidays": holidays,
    }
