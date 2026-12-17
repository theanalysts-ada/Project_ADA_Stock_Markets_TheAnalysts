"""Rebuild the "price tag" chapter JSON (estimated trading costs of the strategies of Part VII).

Run `python -m scripts.export_costs_story docs` from the root of the repository.
"""

import argparse
import json
from pathlib import Path

from src.analysis.costs import net_books, picked_spreads, spread_by_period, stock_spreads
from src.analysis.witness import (add_clues, boosted_witness, decision_inputs, decision_panel, strategy_books,
                                  strategy_table)
from src.data.load import build_prices, download_data, load_prices
from src.data.quality import flag_suspicious
from src.features.returns import add_dollar_volume, add_price_night, add_returns

# Short names for the chart, in the order of the chart
LABELS = {
    "All stocks": "Every stock",
    "Quiet spikes": "Quiet spikes",
    "Quiet spikes, most traded fifth": "Quiet spikes, large stocks",
    "Model, top 10 %": "Model's top 10 %",
    "Model, top 10 % of the most traded fifth": "Model's top 10 %, large stocks",
}


def costs_studies(prices, panel, scores):
    """Gross and net results of the strategies of Part VII, with the same steps as the notebook.

    Args:
        prices: Flagged prices (add_returns, add_price_night, add_dollar_volume, flag_suspicious).
        panel: Output of add_clues(decision_panel(...)).
        scores: Scores of boosted_witness (the sharper witness of VII.3b).

    Returns:
        (gross, net, spreads, by_period): strategy_table before costs, strategy_table after each stock's
        estimated spread, picked_spreads, and the spread of the witness's large stocks by period.
    """
    spreads = stock_spreads(prices)

    gross = strategy_table(strategy_books(panel, scores), costs_bp=())
    net = strategy_table(net_books(panel, scores, spreads), costs_bp=())
    return gross, net, picked_spreads(panel, scores, spreads), spread_by_period(panel, scores, spreads)


def write_costs_story(gross, net, spreads, by_period, docs):
    """Write the chart data (assets/data/verdict/costs.json) and the numbers of the text (_data/costs.json).

    Args:
        gross: strategy_table before costs.
        net: strategy_table after each stock's spread.
        spreads: Output of picked_spreads.
        by_period: Output of spread_by_period.
        docs: The docs/ folder of the site.
    """
    # 1. Chart: for each strategy, the gain before costs, the mean spread paid, and the result after costs
    rows = []
    for name, label in LABELS.items():
        rows.append({
            "strategy": label,
            "gross": round(float(gross.loc[name, "mean night (bp)"]), 1),
            "gross_low": round(float(gross.loc[name, "low"]), 1),
            "gross_high": round(float(gross.loc[name, "high"]), 1),
            "spread": round(float(spreads.loc[name, "mean spread (bp)"]), 1),
            "net": round(float(net.loc[name, "mean night (bp)"]), 1),
            "net_low": round(float(net.loc[name, "low"]), 1),
            "net_high": round(float(net.loc[name, "high"]), 1),
        })

    # 2. Numbers quoted in the text, with one decimal
    def one(x):
        return f"{float(x):.1f}"

    headline = {
        "quiet_gross": one(gross.loc["Quiet spikes", "mean night (bp)"]),
        "quiet_spread": one(spreads.loc["Quiet spikes", "median spread (bp)"]),
        "quiet_cost": one(spreads.loc["Quiet spikes", "mean spread (bp)"]),
        "quiet_net": one(net.loc["Quiet spikes", "mean night (bp)"]),
        "all_spread": one(spreads.loc["All stocks", "median spread (bp)"]),
        "large_spread": one(spreads.loc["Quiet spikes, most traded fifth", "median spread (bp)"]),
        "model_large_gross": one(gross.loc["Model, top 10 % of the most traded fifth", "mean night (bp)"]),
        "model_large_spread": one(spreads.loc["Model, top 10 % of the most traded fifth", "median spread (bp)"]),
        "model_large_cost": one(spreads.loc["Model, top 10 % of the most traded fifth", "mean spread (bp)"]),
        "model_large_net": one(net.loc["Model, top 10 % of the most traded fifth", "mean night (bp)"]),
        "model_large_widest":
            f'{spreads.loc["Model, top 10 % of the most traded fifth", "cost from widest 10 % (%)"]:.0f}',
        "spread_first": one(by_period.iloc[0]),
        "spread_last": one(by_period.iloc[-1]),
        "best_net": one(net["mean night (bp)"].max()),
        "worst_net": one(net["mean night (bp)"].min()),
    }

    # 3. Write the two files (same as export_news_story.py)
    for path, payload in {
        docs / "assets/data/verdict/costs.json": {
            "strategies": rows,
            "periods": [{"period": p, "spread": float(v)} for p, v in by_period.items()],
        },
        docs / "_data/costs.json": headline,
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    args = parser.parse_args()
    download_data()
    build_prices()
    prices = flag_suspicious(add_dollar_volume(add_price_night(add_returns(load_prices()))))
    panel = add_clues(decision_panel(prices, *decision_inputs(prices)), prices)
    scores, _, _ = boosted_witness(panel)
    gross, net, spreads, by_period = costs_studies(prices, panel, scores)
    print(by_period)
    write_costs_story(gross, net, spreads, by_period, args.docs)
