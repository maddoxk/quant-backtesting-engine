"""Vectorized portfolio accounting with transaction costs and slippage.

Convention: `weights` is a DataFrame of *target* portfolio weights (columns =
assets) decided at the close of day t using information available up to t. To
avoid look-ahead, those weights are applied to the *next* day's asset returns.
"""
import numpy as np
import pandas as pd


def simulate_portfolio(prices, target_weights, cost_bps=1.0, slippage_bps=1.0,
                       lag=1):
    """Simulate a long/short weight-based portfolio.

    Parameters
    ----------
    prices : DataFrame
        Price panel (index = dates, columns = assets).
    target_weights : DataFrame
        Target weights decided at each date (same columns as prices).
    cost_bps : float
        Per-side commission in basis points of traded notional.
    slippage_bps : float
        Per-side slippage in basis points of traded notional.
    lag : int
        Bars to delay weights before they earn returns (>=1 avoids look-ahead).

    Returns
    -------
    dict with keys: returns, gross_returns, turnover, costs, weights, equity.
    """
    prices = prices.sort_index()
    asset_returns = prices.pct_change().fillna(0.0)

    # Align weights to price index, hold last decision forward.
    w = target_weights.reindex(prices.index).ffill().fillna(0.0)
    w = w.reindex(columns=prices.columns).fillna(0.0)

    # Weights effective for returns are lagged (decided in the past).
    w_eff = w.shift(lag).fillna(0.0)

    gross = (w_eff * asset_returns).sum(axis=1)

    # Turnover = sum of absolute changes in effective weights between bars.
    turnover = w_eff.diff().abs().sum(axis=1).fillna(w_eff.abs().sum(axis=1))
    # First bar establishes the initial position from flat.
    if len(turnover) > 0:
        turnover.iloc[0] = w_eff.iloc[0].abs().sum()

    cost_rate = (cost_bps + slippage_bps) / 10000.0
    costs = turnover * cost_rate

    net = gross - costs
    equity = (1.0 + net).cumprod()

    return {
        "returns": net,
        "gross_returns": gross,
        "turnover": turnover,
        "costs": costs,
        "weights": w_eff,
        "equity": equity,
    }
