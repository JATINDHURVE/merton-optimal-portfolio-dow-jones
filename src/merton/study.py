"""Run every portfolio for every stock, with drift chosen out of sample or with hindsight.

* out_of_sample: mu and sigma come from 2005-2009, before the 2010-2024 test.
* hindsight: mu and sigma come from the test period itself. This is what the original
  coursework notebook did; it is kept only to show how much the look-ahead flatters
  the results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, metrics, portfolios as pf
from .data import split_returns

STRATEGIES = ["buy_and_hold", "merton", "merton_hedge", "markowitz", "bayes_merton"]


@dataclass
class Result:
    parameters: pd.DataFrame  # per stock: mu, sigma, Merton fraction, Markowitz weight
    values: dict[str, pd.DataFrame]  # strategy -> value paths
    stats: pd.DataFrame  # (strategy, stock) x metric


def run(prices: pd.DataFrame, hindsight: bool) -> Result:
    estimation, test = split_returns(prices)
    sample = test if hindsight else estimation
    mu, sigma = pf.estimate(sample, config.TRADING_DAYS)
    sample_years = len(sample) / config.TRADING_DAYS
    s0 = sigma / np.sqrt(sample_years)  # standard error of the drift estimate

    R = pf.cumulative_return(test)
    t = pf.years(R, config.TRADING_DAYS)
    horizon = t[-1]
    fraction = mu / sigma**2
    w = pf.markowitz_weight(mu, sigma, horizon)

    values = {
        "buy_and_hold": pf.buy_and_hold(test),
        "merton": pf.merton(R, t, mu, sigma),
        "merton_hedge": pf.constant_mix(test, fraction),
        "markowitz": pf.constant_mix(test, w),
        "bayes_merton": pf.bayes_merton(R, t, mu, s0, sigma),
    }
    stats = pd.concat({name: metrics.summarise(v, config.TRADING_DAYS) for name, v in values.items()}, names=["strategy", "stock"])
    parameters = pd.DataFrame({"mu": mu, "sigma": sigma, "merton_fraction": fraction, "markowitz_weight": w, "drift_std_error": s0})
    return Result(parameters, values, stats)


def summary(result: Result) -> pd.DataFrame:
    """Cross-stock summary per strategy."""
    s = result.stats
    bh = s.loc["buy_and_hold", "final_value"]
    rows = {}
    for name in STRATEGIES:
        part = s.loc[name]
        rows[name] = {
            "median_final_value": part["final_value"].median(),
            "median_cagr_pct": part["cagr_pct"].median(),
            "median_sharpe": part["sharpe"].median(),
            "median_max_drawdown_pct": part["max_drawdown_pct"].median(),
            "stocks_beating_buy_and_hold": int((part["final_value"] > bh).sum()) if name != "buy_and_hold" else np.nan,
            "stocks_wiped_out": int(part["wiped_out"].sum()),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "strategy"
    return out


def hedge_error(result: Result) -> pd.Series:
    """Gap between the closed-form Merton value and its daily-rebalanced hedge at the end, in %."""
    closed, hedge = result.values["merton"].iloc[-1], result.values["merton_hedge"].iloc[-1]
    return (hedge / closed - 1) * 100
