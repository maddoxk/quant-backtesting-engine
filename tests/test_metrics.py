import numpy as np
import pandas as pd
import pytest

from qbe import metrics as M


def const_returns(r, n=252):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series([r] * n, index=idx)


def test_cagr_constant_growth():
    # 0.1% per day, compounded for exactly one year of 252 days.
    r = const_returns(0.001, 252)
    expected = (1.001 ** 252) - 1.0
    assert M.cagr(r) == pytest.approx(expected, rel=1e-9)


def test_zero_vol_zero_returns():
    r = const_returns(0.0, 100)
    assert M.annual_volatility(r) == pytest.approx(0.0)


def test_sharpe_sign_matches_mean():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    pos = pd.Series(rng.normal(0.001, 0.01, 300), index=idx)
    neg = pd.Series(rng.normal(-0.001, 0.01, 300), index=idx)
    assert M.sharpe_ratio(pos) > 0
    assert M.sharpe_ratio(neg) < 0


def test_sortino_ge_sharpe_when_downside_smaller():
    # Positively-skewed series: small frequent losses, rare large gains.
    # Downside deviation < total stdev, so Sortino must exceed Sharpe.
    idx = pd.bdate_range("2020-01-01", periods=500)
    rng = np.random.default_rng(1)
    base = -np.abs(rng.normal(0.002, 0.001, 500))
    jumps = (rng.random(500) < 0.1) * rng.normal(0.05, 0.01, 500)
    r = pd.Series(base + jumps, index=idx)
    assert M.sortino_ratio(r) > M.sharpe_ratio(r)


def test_max_drawdown_known_path():
    # Up 10%, then down to -50% from peak.
    idx = pd.bdate_range("2020-01-01", periods=2)
    # day1 +10% -> equity 1.1 ; day2 -50% -> equity 0.55 ; dd from peak 1.1 = -0.5
    r = pd.Series([0.10, -0.50], index=idx)
    assert M.max_drawdown(r) == pytest.approx(-0.5, rel=1e-9)


def test_drawdown_is_nonpositive():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0003, 0.012, 200), index=idx)
    dd = M.drawdown_series(r)
    assert (dd <= 1e-12).all()


def test_equity_curve_reconciles_with_returns():
    idx = pd.bdate_range("2020-01-01", periods=50)
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0, 0.01, 50), index=idx)
    eq = M.equity_curve(r)
    # Final equity must equal product of (1+r).
    assert eq.iloc[-1] == pytest.approx((1.0 + r).prod(), rel=1e-12)


def test_monthly_table_shape():
    idx = pd.bdate_range("2020-01-01", "2021-12-31")
    r = pd.Series(0.0005, index=idx)
    table = M.monthly_return_table(r)
    assert list(table.columns) == list(range(1, 13))
    assert set(table.index) == {2020, 2021}
