<div align="center">

# Merton's Optimal Portfolio on Dow Jones Stocks

**Does Merton's continuous-time optimal portfolio beat buy and hold once the drift is chosen without hindsight?**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![tests](https://img.shields.io/badge/tests-8%20passing-2EA44F?logo=pytest&logoColor=white)](tests/)
[![data](https://img.shields.io/badge/data-Yahoo%20Finance-6001D2)](https://finance.yahoo.com/)
[![status](https://img.shields.io/badge/status-complete-147D64)]()
[![license](https://img.shields.io/badge/license-MIT-64748B)](LICENSE)

</div>

For each of the 29 Dow Jones stocks that were index members on 1 January 2010, this
project builds Merton's optimal portfolio, its daily hedge, a Markowitz mean-variance
portfolio and a Bayesian Merton portfolio, and compares them with buying and holding
the stock from 2010 to 2024.

Project for *Portfolio Optimization in Continuous Time*, Frankfurt School of Finance &
Management (individual project, fall 2024), rebuilt and corrected as a tested package.

![Hindsight vs out-of-sample](reports/figures/hindsight_vs_out_of_sample.png)

## Results

Median across the 29 stocks, 2010–2024, value of 1 invested:

| strategy | hindsight drift: final value | beats buy & hold | **out-of-sample drift: final value** | **beats buy & hold** |
|---|---:|---:|---:|---:|
| Buy and hold | 3.71 | – | 3.71 | – |
| Merton (formula value) | 5.87 | 29 of 29 | 2.60 | 6 of 29 |
| Merton (traded daily) | 5.79 | 29 of 29 | 3.72 | 11 of 29 |
| Markowitz | 4.27 | 29 of 29 | 3.54 | 11 of 29 |
| Bayesian Merton | 4.15 | 18 of 29 | 1.50 | 3 of 29 |

*Hindsight* estimates each stock's drift from the 2010–2024 returns it is then tested
on, as the original coursework did. *Out of sample* estimates it from 2005–2009 only.
No strategy was wiped out in either mode.

## What the results say

1. **With hindsight, Merton's portfolio looks perfect: it beats buy and hold on all 29
   stocks.** That is guaranteed by construction: knowing each stock's true drift tells
   the portfolio exactly how much leverage to take.
2. **Without hindsight the advantage disappears.** Using only 2005–2009 data, the traded
   Merton portfolio beats buy and hold on 11 of 29 stocks, and its median outcome (3.72)
   is the same as buy and hold (3.71). Drift is the hard part, and five years of data
   that include the 2008 crisis is a poor guide to the next fifteen.
3. **The hedge only works when the volatility is right.** Merton's formula value and
   the portfolio that actually trades it (rebalanced daily to hold μ/σ² in the stock)
   end within about 1% of each other when σ is the volatility that actually happened
   (median gap −1.3%). With σ estimated from the 2005–2009 crisis years, volatility
   was over-estimated, the formula charges for variance that never arrived, and the
   two drift apart (median gap +24%). The formula is only a price for the trading
   strategy if the volatility assumption holds.
4. **The Bayesian portfolio is hurt most by uncertain drift.** With the drift's
   standard error set to σ/√5 (five years of data), the prior is wide, and the
   portfolio reacts strongly to the realised path. It did worst out of sample.

![MSFT example](reports/figures/example_MSFT.png)

## Corrections to the original coursework notebook

| # | original | fix |
|---|---|---|
| 1 | Drift and volatility estimated on the same 2010–2025 data the portfolios were tested on | Estimated on 2005–2009 only; the hindsight version is kept for comparison |
| 2 | Today's Dow Jones members (survivorship bias, which the brief warned about) | Members on 1 January 2010, mapped to their current tickers (Kraft → MDLZ, UTX → RTX) |
| 3 | Merton's formula applied to cumulative **log** returns with **log-return** drift | Simple return process R(t) = Σ daily simple returns, as the model specifies |
| 4 | The "Markowitz portfolio" was a series of one-day returns plotted as a value, so its Sharpe ratio and drawdown were not meaningful | A real value path: the Markowitz weight held with daily rebalancing |
| 5 | Performance statistics built in loops over stocks | One vectorised table for every stock and strategy |

## Method

- **Model.** The simple return process dR = dX/X has drift μ under the physical measure
  and none under the risk-neutral measure, with volatility σ (zero interest rate).
- **Merton.** M(t) = exp(μ/σ² · R(t) − ½ (μ/σ)² t): the likelihood ratio of the two
  measures. It is replicated by holding μ/σ² times its value in the stock, which is the
  "traded daily" version.
- **Markowitz.** A fixed weight in the stock for the 15-year horizon, from the
  mean-variance formula in the course materials, rebalanced daily.
- **Bayesian Merton.** The average of Merton portfolios over μ ~ N(μ₀, s₀²), in closed
  form, with μ₀ the estimated drift and s₀ its standard error (σ divided by the square
  root of the estimation years).
- **Statistics.** Final value, CAGR, Sharpe ratio (zero risk-free rate) and maximum
  relative drawdown.

## Data

Daily adjusted closes from Yahoo Finance, 2005–2024, downloaded by
`scripts/download_data.py`; no price data is stored in this repository. Kraft Foods
(KFT) is Mondelez (MDLZ) today and United Technologies (UTX) is RTX. Alcoa (AA) is
excluded: the pre-2016 Alcoa Inc. history is not available from free sources.

## Limitations

- One estimation window and one test period; another split would give other numbers.
- Zero interest rate, no transaction costs, no borrowing costs for leverage or shorting.
- Yahoo Finance adjusted prices are back-adjusted and can change slightly over time.
- Only Part 1 of the coursework (single stocks) is included. Part 2 (mean reversion in
  currency triplets) is not.

## Reproducing

Python 3.12.

```bash
pip install -r requirements.txt
python -m pytest -q                       # 8 tests, offline
python scripts/download_data.py           # Yahoo Finance prices into data/
PYTHONPATH=src python -m merton.report    # tables in outputs/, figures in reports/figures/
```

## Repository structure

```
merton-optimal-portfolio-dow-jones/
├── src/merton/
│   ├── config.py       stocks, dates
│   ├── data.py         download, load, split into estimation and test returns
│   ├── portfolios.py   Merton, daily hedge, Markowitz, Bayesian Merton, buy and hold
│   ├── metrics.py      final value, CAGR, Sharpe, drawdown
│   ├── study.py        runs everything in either mode
│   └── report.py       writes all tables and figures
├── scripts/download_data.py
├── tests/              8 tests (hedge convergence, Bayesian closed form, metrics)
├── outputs/            parameters, per-stock statistics, summaries, hedge gaps
└── reports/figures/
```

## License and credits

MIT. See [LICENSE](LICENSE). Built by **Jatin Dhurve**. The Markowitz weight formula
and the Merton and Bayesian Merton formulas follow the course materials of
*Portfolio Optimization in Continuous Time* (Frankfurt School).
