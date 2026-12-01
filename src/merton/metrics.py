"""Performance statistics for value paths (one column per stock), without loops."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarise(values: pd.DataFrame, trading_days: int = 252) -> pd.DataFrame:
    """Final value, CAGR, Sharpe ratio (zero risk-free rate) and maximum relative drawdown."""
    daily = values.pct_change().iloc[1:].replace([np.inf, -np.inf], np.nan)
    years = (len(values) - 1) / trading_days
    final = values.iloc[-1]
    wiped_out = (values <= 0).any()
    return pd.DataFrame(
        {
            "final_value": final,
            "cagr_pct": (final.clip(lower=0) ** (1 / years) - 1) * 100,
            "sharpe": daily.mean() / daily.std() * np.sqrt(trading_days),
            "max_drawdown_pct": (1 - values / values.cummax()).max() * 100,
            "wiped_out": wiped_out,
        }
    )
