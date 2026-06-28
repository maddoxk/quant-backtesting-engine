import numpy as np
import pandas as pd
import pytest

from qbe.portfolio import simulate_portfolio


def make_prices(returns_dict):
    """Build a price panel from per-asset daily return lists (first bar = base)."""
    idx = pd.bdate_range("2020-01-01", periods=len(next(iter(returns_dict.values()))) + 1)
    data = {}
    for k, rets in returns_dict.items():
        px = [100.0]
        for r in rets:
            px.append(px[-1] * (1 + r))
        data[k] = px
    return pd.DataFrame(data, index=idx)


def test_pnl_accounting_single_asset_full_invest():
    # One asset, always 100% long. With lag=1, day-0 weight earns day-1 return.
    prices = make_prices({"A": [0.02, -0.01, 0.03]})
    w = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0]}, index=prices.index)
    sim = simulate_portfolio(prices, w, cost_bps=0, slippage_bps=0, lag=1)
    asset_ret = prices["A"].pct_change().fillna(0.0)
    # Portfolio gross return each day == asset return (fully invested, lagged weight=1).
    np.testing.assert_allclose(sim["gross_returns"].values[1:], asset_ret.values[1:], atol=1e-12)


def test_positions_and_returns_reconcile():
    prices = make_prices({"A": [0.01, 0.02, -0.03, 0.04], "B": [-0.01, 0.0, 0.02, 0.01]})
    w = pd.DataFrame(0.5, index=prices.index, columns=["A", "B"])
    sim = simulate_portfolio(prices, w, cost_bps=0, slippage_bps=0, lag=1)
    asset_ret = prices.pct_change().fillna(0.0)
    manual = (sim["weights"] * asset_ret).sum(axis=1)
    np.testing.assert_allclose(sim["gross_returns"].values, manual.values, atol=1e-12)


def test_transaction_costs_reduce_pnl():
    prices = make_prices({"A": [0.01, -0.02, 0.03, 0.01], "B": [0.0, 0.01, -0.01, 0.02]})
    # Alternate weights to force turnover.
    w = pd.DataFrame(index=prices.index, columns=["A", "B"], dtype=float)
    w.iloc[:] = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    free = simulate_portfolio(prices, w, cost_bps=0, slippage_bps=0, lag=1)
    costly = simulate_portfolio(prices, w, cost_bps=10, slippage_bps=5, lag=1)
    # Net total return must be strictly lower with costs.
    assert costly["returns"].sum() < free["returns"].sum()
    # And gross is identical.
    np.testing.assert_allclose(free["gross_returns"].values, costly["gross_returns"].values, atol=1e-12)


def test_cost_equals_turnover_times_rate():
    prices = make_prices({"A": [0.01, 0.0, 0.0], "B": [0.0, 0.0, 0.0]})
    w = pd.DataFrame(index=prices.index, columns=["A", "B"], dtype=float)
    w.iloc[:] = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    sim = simulate_portfolio(prices, w, cost_bps=10, slippage_bps=0, lag=1)
    expected = sim["turnover"] * (10 / 10000.0)
    np.testing.assert_allclose(sim["costs"].values, expected.values, atol=1e-15)


def test_no_lookahead_first_lagged_weight_is_flat():
    prices = make_prices({"A": [0.05, 0.05]})
    w = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=prices.index)
    sim = simulate_portfolio(prices, w, cost_bps=0, slippage_bps=0, lag=1)
    # Effective weight on the very first bar must be 0 (decision not yet active).
    assert sim["weights"].iloc[0].abs().sum() == pytest.approx(0.0)
    # So the first bar earns no return.
    assert sim["gross_returns"].iloc[0] == pytest.approx(0.0)


def test_flat_portfolio_zero_returns():
    prices = make_prices({"A": [0.03, -0.04, 0.02]})
    w = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.0]}, index=prices.index)
    sim = simulate_portfolio(prices, w, cost_bps=10, slippage_bps=10, lag=1)
    assert sim["returns"].abs().sum() == pytest.approx(0.0)
