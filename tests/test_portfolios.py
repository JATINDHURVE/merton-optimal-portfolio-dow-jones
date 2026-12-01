import numpy as np
import pandas as pd
import pytest

from merton import metrics
from merton import portfolios as pf


def _simulated_returns(mu, sigma, steps_per_year, years, seed=0):
    rng = np.random.default_rng(seed)
    n = steps_per_year * years
    dt = 1 / steps_per_year
    r = mu * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
    idx = pd.date_range("2000-01-01", periods=n, freq="min")
    return pd.DataFrame({"X": r}, index=idx)


def test_merton_starts_at_one_and_is_flat_without_drift():
    R = pd.DataFrame({"X": [0.0, 0.05, -0.02]})
    t = np.array([0.0, 0.5, 1.0])
    assert pf.merton(R, t, pd.Series({"X": 0.1}), pd.Series({"X": 0.2}))["X"].iloc[0] == pytest.approx(1.0)
    flat = pf.merton(R, t, pd.Series({"X": 0.0}), pd.Series({"X": 0.2}))
    assert flat["X"].tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_daily_hedge_replicates_merton_when_volatility_is_right():
    mu, sigma, steps = 0.08, 0.2, 100_000
    returns = _simulated_returns(mu, sigma, steps, 1)
    R = pf.cumulative_return(returns)
    t = pf.years(R, steps)
    m, s = pd.Series({"X": mu}), pd.Series({"X": sigma})
    closed = pf.merton(R, t, m, s)["X"].iloc[-1]
    hedged = pf.constant_mix(returns, m / s**2)["X"].iloc[-1]
    assert hedged / closed == pytest.approx(1.0, abs=0.01)


def test_hedge_drifts_away_when_volatility_is_misspecified():
    returns = _simulated_returns(0.08, 0.15, 10_000, 5)  # true volatility 15%
    R = pf.cumulative_return(returns)
    t = pf.years(R, 10_000)
    m, assumed = pd.Series({"X": 0.08}), pd.Series({"X": 0.30})  # assumed 30%
    closed = pf.merton(R, t, m, assumed)["X"].iloc[-1]
    hedged = pf.constant_mix(returns, m / assumed**2)["X"].iloc[-1]
    assert hedged > closed * 1.005  # the formula charges for variance that never happened


def test_bayes_closed_form_equals_average_over_drifts():
    R = pd.DataFrame({"X": [0.0, 0.3, 0.8]})
    t = np.array([0.0, 1.0, 3.0])
    mu0, s0, sigma = 0.07, 0.05, 0.25
    closed = pf.bayes_merton(R, t, pd.Series({"X": mu0}), pd.Series({"X": s0}), pd.Series({"X": sigma}))["X"]
    grid = np.linspace(mu0 - 8 * s0, mu0 + 8 * s0, 4001)
    density = np.exp(-0.5 * ((grid - mu0) / s0) ** 2) / (s0 * np.sqrt(2 * np.pi))
    for i in range(3):
        values = np.exp(grid / sigma**2 * R["X"].iloc[i] - 0.5 * (grid / sigma) ** 2 * t[i])
        assert closed.iloc[i] == pytest.approx(np.trapz(values * density, grid), rel=1e-6)


def test_bayes_with_no_uncertainty_is_plain_merton():
    R = pd.DataFrame({"X": [0.0, 0.2, 0.5]})
    t = np.array([0.0, 1.0, 2.0])
    mu, sigma = pd.Series({"X": 0.1}), pd.Series({"X": 0.2})
    plain = pf.merton(R, t, mu, sigma)
    bayes = pf.bayes_merton(R, t, mu, pd.Series({"X": 1e-9}), sigma)
    assert bayes["X"].tolist() == pytest.approx(plain["X"].tolist())


def test_constant_mix_with_full_weight_is_buy_and_hold():
    returns = pd.DataFrame({"X": [0.1, -0.05, 0.02]}, index=pd.date_range("2020-01-02", periods=3))
    value = pf.buy_and_hold(returns)["X"]
    assert value.iloc[-1] == pytest.approx(1.1 * 0.95 * 1.02)


def test_leverage_can_wipe_out_and_metrics_flag_it():
    returns = pd.DataFrame({"X": [0.05, -0.30, 0.10]}, index=pd.date_range("2020-01-02", periods=3))
    value = pf.constant_mix(returns, pd.Series({"X": 4.0}))
    stats = metrics.summarise(value)
    assert value["X"].iloc[-1] == 0 and bool(stats.loc["X", "wiped_out"])


def test_metrics_on_a_known_path():
    value = pd.DataFrame({"X": [1.0, 1.2, 0.6, 0.9]})
    stats = metrics.summarise(value, trading_days=3)
    assert stats.loc["X", "final_value"] == pytest.approx(0.9)
    assert stats.loc["X", "max_drawdown_pct"] == pytest.approx(50.0)
    assert stats.loc["X", "cagr_pct"] == pytest.approx((0.9 - 1) * 100)
