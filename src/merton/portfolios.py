"""Portfolio value paths for one risky asset and cash (zero interest).

Model: the simple return process R(t), with dR = dX/X, has drift mu under the physical
measure and no drift under the risk-neutral measure:

    P: R(t) ~ N(mu t, sigma^2 t)        Q: R(t) ~ N(0, sigma^2 t)

Merton's optimal portfolio is the likelihood ratio of the two distributions:

    M(t) = exp( mu / sigma^2 * R(t) - 0.5 * (mu / sigma)^2 * t )

and it is replicated by holding mu / sigma^2 times its value in the stock:
dM = (mu / sigma^2) M dR. Everything below works on DataFrames, one column per stock.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate(returns: pd.DataFrame, trading_days: int = 252) -> tuple[pd.Series, pd.Series]:
    """Annualised drift and volatility of daily simple returns."""
    return returns.mean() * trading_days, returns.std() * np.sqrt(trading_days)


def cumulative_return(returns: pd.DataFrame) -> pd.DataFrame:
    """R(t): running sum of daily simple returns, starting at 0."""
    start = pd.DataFrame(0.0, index=[returns.index[0] - pd.Timedelta(days=1)], columns=returns.columns)
    return pd.concat([start, returns.cumsum()])


def years(path: pd.DataFrame, trading_days: int = 252) -> np.ndarray:
    """Time in years at each point of a path that starts at t = 0."""
    return np.arange(len(path)) / trading_days


def merton(R: pd.DataFrame, t: np.ndarray, mu: pd.Series, sigma: pd.Series) -> pd.DataFrame:
    """Closed-form Merton portfolio value, starting at 1."""
    k = (mu / sigma**2)[R.columns].values
    drag = 0.5 * ((mu / sigma) ** 2)[R.columns].values
    return pd.DataFrame(np.exp(R.values * k - drag * t[:, None]), index=R.index, columns=R.columns)


def constant_mix(returns: pd.DataFrame, fraction: pd.Series) -> pd.DataFrame:
    """Rebalance daily to hold `fraction` of wealth in the stock and the rest in cash.

    With fraction = mu / sigma^2 this is the discrete hedge of Merton's portfolio.
    A value at or below zero means the strategy was wiped out; it stays at zero.
    """
    growth = 1 + returns * fraction
    value = growth.clip(lower=0).cumprod()
    start = pd.DataFrame(1.0, index=[returns.index[0] - pd.Timedelta(days=1)], columns=returns.columns)
    return pd.concat([start, value])


def buy_and_hold(returns: pd.DataFrame) -> pd.DataFrame:
    return constant_mix(returns, pd.Series(1.0, index=returns.columns))


def markowitz_weight(mu: pd.Series, sigma: pd.Series, t: float) -> pd.Series:
    """Mean-variance optimal weight in the stock over horizon t (formula from the course materials)."""
    a = np.exp(mu**2 * t / sigma**2)
    b = np.exp(mu * (mu + sigma**2) * t / sigma**2)
    c = np.exp((-mu + mu**2 / sigma**2 + sigma**2) * t)
    return (a - b) / (2 * a - b - c)


def bayes_merton(R: pd.DataFrame, t: np.ndarray, mu0: pd.Series, s0: pd.Series, sigma: pd.Series) -> pd.DataFrame:
    """Bayesian Merton portfolio: the average of Merton portfolios over mu ~ N(mu0, s0^2).

    Integrating M(t; mu) against the normal density of mu gives

        M_B(t) = exp( (s0^2 R^2 + 2 mu0 R sigma^2 - mu0^2 sigma^2 t) / (2 sigma^2 (sigma^2 + s0^2 t)) )
                 / sqrt(1 + s0^2 t / sigma^2)
    """
    tt, r = t[:, None], R.values
    s2, v0, m0 = (sigma**2)[R.columns].values, (s0**2)[R.columns].values, mu0[R.columns].values
    exponent = (v0 * r**2 + 2 * m0 * r * s2 - m0**2 * s2 * tt) / (2 * s2 * (s2 + v0 * tt))
    value = np.exp(exponent) / np.sqrt(1 + v0 * tt / s2)
    return pd.DataFrame(value, index=R.index, columns=R.columns)
