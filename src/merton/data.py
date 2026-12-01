"""Download and load daily adjusted closes from Yahoo Finance.

Prices are cached in data/ and are not part of the repository.
"""

from __future__ import annotations

import pandas as pd

from . import config

CACHE = config.DATA_DIR / "prices.csv"


def download_prices() -> pd.DataFrame:
    import yfinance as yf

    tickers = sorted(set(config.MEMBERS.values()))
    frame = yf.download(tickers, start=config.ESTIMATION[0], end="2025-01-01", auto_adjust=True, progress=False)
    closes = frame["Close"]
    # Name columns by the January 2010 ticker, not today's.
    closes = closes.rename(columns={v: k for k, v in config.MEMBERS.items()})[list(config.MEMBERS)]
    config.DATA_DIR.mkdir(exist_ok=True)
    closes.to_csv(CACHE)
    return closes


def load_prices() -> pd.DataFrame:
    return pd.read_csv(CACHE, index_col=0, parse_dates=True)


def split_returns(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily simple returns for the estimation window and for the test window."""
    returns = prices.pct_change()
    estimation = returns.loc[config.ESTIMATION[0] : config.ESTIMATION[1]].iloc[1:]
    test = returns.loc[config.TEST[0] : config.TEST[1]]
    return estimation, test
