"""Data loading from bundled CSVs (offline, no live API)."""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")


def load_prices(ticker, field="Close", data_dir=None):
    """Load a single price series for a ticker from bundled CSV."""
    data_dir = data_dir or DATA_DIR
    path = os.path.join(data_dir, f"{ticker}.csv")
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return df[field].rename(ticker)


def load_ohlcv(ticker, data_dir=None):
    """Load full OHLCV frame for a ticker."""
    data_dir = data_dir or DATA_DIR
    path = os.path.join(data_dir, f"{ticker}.csv")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def load_universe(tickers, field="Close", data_dir=None):
    """Load aligned price panel (DataFrame, columns=tickers) from bundled CSVs."""
    series = [load_prices(t, field=field, data_dir=data_dir) for t in tickers]
    panel = pd.concat(series, axis=1).sort_index()
    panel = panel.dropna(how="all").ffill().dropna()
    return panel


def data_source(data_dir=None):
    data_dir = data_dir or DATA_DIR
    path = os.path.join(data_dir, "SOURCE.txt")
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    return "unknown"
