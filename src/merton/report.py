"""Run both modes and write every table and figure.

    PYTHONPATH=src python -m merton.report
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, study  # noqa: E402
from .data import load_prices  # noqa: E402

NAMES = {
    "buy_and_hold": "Buy and hold",
    "merton": "Merton (formula value)",
    "merton_hedge": "Merton (traded daily)",
    "markowitz": "Markowitz",
    "bayes_merton": "Bayesian Merton",
}


def _bars(summaries: dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    frame = pd.DataFrame({label: s["stocks_beating_buy_and_hold"] for label, s in summaries.items()}).drop("buy_and_hold")
    frame.index = [NAMES[i] for i in frame.index]
    frame.plot.bar(ax=ax, color=["#B91C1C", "#1D4ED8"], rot=0)
    ax.axhline(29, color="grey", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Stocks (of 29) where it beat buy and hold")
    ax.set_title("Hindsight vs out-of-sample drift, 2010-2024")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "hindsight_vs_out_of_sample.png", dpi=150)
    plt.close(fig)


def _example(result: study.Result, stock: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key in ["buy_and_hold", "merton_hedge", "markowitz", "bayes_merton"]:
        axes[0].plot(result.values[key].index, result.values[key][stock], label=NAMES[key])
    axes[0].set_yscale("log")
    axes[0].set_title(f"{stock}: value of 1 invested, out-of-sample drift")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(result.values["merton"].index, result.values["merton"][stock], label="Formula M(t)")
    axes[1].plot(result.values["merton_hedge"].index, result.values["merton_hedge"][stock], label="Daily hedge", linestyle="--")
    axes[1].set_title(f"{stock}: Merton formula vs its daily hedge")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / f"example_{stock}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    prices = load_prices()
    summaries = {}
    for hindsight, tag, label in ((False, "out_of_sample", "Out of sample"), (True, "hindsight", "Hindsight")):
        result = study.run(prices, hindsight)
        result.parameters.to_csv(config.OUTPUT_DIR / f"parameters_{tag}.csv", float_format="%.4f")
        result.stats.to_csv(config.OUTPUT_DIR / f"stats_by_stock_{tag}.csv", float_format="%.4f")
        summaries[label] = study.summary(result)
        summaries[label].to_csv(config.OUTPUT_DIR / f"summary_{tag}.csv", float_format="%.4f")
        study.hedge_error(result).rename("hedge_gap_pct").to_csv(config.OUTPUT_DIR / f"hedge_gap_{tag}.csv", float_format="%.3f")
        if not hindsight:
            _example(result, "MSFT")
    _bars({"Hindsight": summaries["Hindsight"], "Out of sample": summaries["Out of sample"]})
    print(f"Wrote tables to {config.OUTPUT_DIR} and figures to {config.FIGURE_DIR}")


if __name__ == "__main__":
    main()
