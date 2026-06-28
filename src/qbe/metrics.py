"""Performance metrics for return series. All operate on periodic (e.g. daily) returns."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _as_returns(returns):
    return pd.Series(returns).dropna()


def cumulative_returns(returns):
    return (1.0 + _as_returns(returns)).cumprod()


def equity_curve(returns, starting_value=1.0):
    return starting_value * cumulative_returns(returns)


def annual_return(returns, periods_per_year=TRADING_DAYS):
    """Geometric annualized return."""
    r = _as_returns(returns)
    if len(r) == 0:
        return np.nan
    total = (1.0 + r).prod()
    years = len(r) / periods_per_year
    if years <= 0:
        return np.nan
    return total ** (1.0 / years) - 1.0


def cagr(returns, periods_per_year=TRADING_DAYS):
    return annual_return(returns, periods_per_year)


def annual_volatility(returns, periods_per_year=TRADING_DAYS):
    r = _as_returns(returns)
    return r.std(ddof=1) * np.sqrt(periods_per_year)


def sharpe_ratio(returns, risk_free=0.0, periods_per_year=TRADING_DAYS):
    """Annualized Sharpe ratio. risk_free is an annual rate."""
    r = _as_returns(returns)
    if len(r) < 2:
        return np.nan
    rf_period = risk_free / periods_per_year
    excess = r - rf_period
    sd = excess.std(ddof=1)
    if sd == 0:
        return np.nan
    return np.sqrt(periods_per_year) * excess.mean() / sd


def sortino_ratio(returns, risk_free=0.0, periods_per_year=TRADING_DAYS):
    """Annualized Sortino ratio (downside deviation in denominator)."""
    r = _as_returns(returns)
    if len(r) < 2:
        return np.nan
    rf_period = risk_free / periods_per_year
    excess = r - rf_period
    downside = excess[excess < 0]
    if len(downside) == 0:
        return np.nan
    dd = np.sqrt((downside ** 2).mean())
    if dd == 0:
        return np.nan
    return np.sqrt(periods_per_year) * excess.mean() / dd


def drawdown_series(returns):
    """Drawdown path from peak equity (<= 0)."""
    eq = equity_curve(returns)
    peak = eq.cummax()
    return eq / peak - 1.0


def max_drawdown(returns):
    dd = drawdown_series(returns)
    if len(dd) == 0:
        return np.nan
    return dd.min()


def calmar_ratio(returns, periods_per_year=TRADING_DAYS):
    mdd = max_drawdown(returns)
    if mdd == 0 or np.isnan(mdd):
        return np.nan
    return annual_return(returns, periods_per_year) / abs(mdd)


def rolling_sharpe(returns, window=126, periods_per_year=TRADING_DAYS):
    r = _as_returns(returns)
    mean = r.rolling(window).mean()
    std = r.rolling(window).std(ddof=1)
    return np.sqrt(periods_per_year) * mean / std


def monthly_returns(returns):
    """Calendar-month compounded returns indexed by period-end."""
    r = _as_returns(returns)
    return r.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)


def monthly_return_table(returns):
    """Year x Month matrix of monthly returns (for heatmap)."""
    m = monthly_returns(returns)
    df = pd.DataFrame({
        "year": m.index.year,
        "month": m.index.month,
        "ret": m.values,
    })
    table = df.pivot(index="year", columns="month", values="ret")
    table = table.reindex(columns=range(1, 13))
    return table


def tearsheet_metrics(returns, risk_free=0.0, periods_per_year=TRADING_DAYS):
    r = _as_returns(returns)
    return {
        "CAGR": cagr(r, periods_per_year),
        "Annual Volatility": annual_volatility(r, periods_per_year),
        "Sharpe": sharpe_ratio(r, risk_free, periods_per_year),
        "Sortino": sortino_ratio(r, risk_free, periods_per_year),
        "Max Drawdown": max_drawdown(r),
        "Calmar": calmar_ratio(r, periods_per_year),
        "Best Day": r.max(),
        "Worst Day": r.min(),
        "Win Rate": (r > 0).mean(),
        "Total Return": (1.0 + r).prod() - 1.0,
    }
