"""Every fixed choice of the study in one place."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "reports" / "figures"

# Drift and volatility are estimated on the five years BEFORE the test starts.
ESTIMATION = ("2005-01-01", "2009-12-31")
TEST = ("2010-01-01", "2024-12-31")
TRADING_DAYS = 252

# Dow Jones Industrial Average members on 1 January 2010 (avoids survivorship bias),
# mapped to the Yahoo ticker that carries the same company's price history today.
# Alcoa (AA) is excluded: the pre-2016 Alcoa Inc. history is not available for free.
MEMBERS = {
    "MMM": "MMM", "AXP": "AXP", "T": "T", "BAC": "BAC", "BA": "BA", "CAT": "CAT",
    "CVX": "CVX", "CSCO": "CSCO", "KO": "KO", "DD": "DD", "XOM": "XOM", "GE": "GE",
    "HPQ": "HPQ", "HD": "HD", "INTC": "INTC", "IBM": "IBM", "JNJ": "JNJ", "JPM": "JPM",
    "KFT": "MDLZ",  # Kraft Foods Inc. was renamed Mondelez International in 2012
    "MCD": "MCD", "MRK": "MRK", "MSFT": "MSFT", "PFE": "PFE", "PG": "PG", "TRV": "TRV",
    "UTX": "RTX",  # United Technologies became Raytheon Technologies (RTX) in 2020
    "VZ": "VZ", "WMT": "WMT", "DIS": "DIS",
}
EXCLUDED = {"AA": "pre-2016 Alcoa Inc. history not available from free sources"}
