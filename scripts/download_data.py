"""Download daily adjusted closes for the January 2010 Dow Jones members into data/.

    python scripts/download_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from merton.data import download_prices  # noqa: E402

if __name__ == "__main__":
    prices = download_prices()
    print(f"Saved {prices.shape[1]} stocks, {prices.shape[0]} days to data/prices.csv")
