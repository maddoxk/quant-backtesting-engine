"""Seed bundled market data. Tries yfinance for real data; falls back to synthetic GBM."""
import os
import sys
import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT_DIR, exist_ok=True)

TICKERS = ["SPY", "AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "XOM", "JNJ", "PG", "KO"]
START = "2014-01-01"
END = "2024-12-31"


def try_yfinance():
    import yfinance as yf
    frames = {}
    for t in TICKERS:
        df = yf.download(t, start=START, end=END, auto_adjust=True, progress=False)
        if df is None or df.empty:
            raise RuntimeError(f"empty data for {t}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index.name = "Date"
        frames[t] = df
    return frames


def synthetic():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(START, END)
    n = len(dates)
    frames = {}
    base = {"SPY": 180, "AAPL": 80, "MSFT": 40, "GOOGL": 55, "AMZN": 18,
            "JPM": 58, "XOM": 100, "JNJ": 95, "PG": 80, "KO": 40}
    drifts = {"SPY": 0.08, "AAPL": 0.18, "MSFT": 0.20, "GOOGL": 0.14, "AMZN": 0.22,
              "JPM": 0.10, "XOM": 0.02, "JNJ": 0.06, "PG": 0.07, "KO": 0.05}
    vols = {"SPY": 0.16, "AAPL": 0.28, "MSFT": 0.26, "GOOGL": 0.27, "AMZN": 0.33,
            "JPM": 0.25, "XOM": 0.24, "JNJ": 0.15, "PG": 0.15, "KO": 0.15}
    dt = 1 / 252
    for t in TICKERS:
        mu, sig, p0 = drifts[t], vols[t], base[t]
        shocks = rng.normal((mu - 0.5 * sig**2) * dt, sig * np.sqrt(dt), n)
        close = p0 * np.exp(np.cumsum(shocks))
        intraday = rng.normal(0, sig * np.sqrt(dt) * 0.5, n)
        openp = close * np.exp(-intraday)
        high = np.maximum(openp, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
        low = np.minimum(openp, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
        vol = rng.integers(5_000_000, 80_000_000, n)
        df = pd.DataFrame({"Open": openp, "High": high, "Low": low,
                           "Close": close, "Volume": vol}, index=dates)
        df.index.name = "Date"
        frames[t] = df
    return frames


def main():
    source = "synthetic"
    try:
        frames = try_yfinance()
        source = "yfinance (real, auto-adjusted)"
    except Exception as e:
        print(f"yfinance failed ({e}); using synthetic GBM data", file=sys.stderr)
        frames = synthetic()
    for t, df in frames.items():
        df.to_csv(os.path.join(OUT_DIR, f"{t}.csv"))
    with open(os.path.join(OUT_DIR, "SOURCE.txt"), "w") as f:
        f.write(source + "\n")
    print(f"Wrote {len(frames)} CSVs to {OUT_DIR}")
    print(f"DATA_SOURCE={source}")


if __name__ == "__main__":
    main()
