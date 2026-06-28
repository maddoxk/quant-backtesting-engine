"""Strategy 2: Cross-sectional momentum.

Each month, rank assets by their trailing total return (skipping the most
recent month to avoid short-term reversal). Go long the top quantile and short
the bottom quantile, dollar-neutral, equal weight within each leg. Weights are
held constant between monthly rebalances.
"""
import numpy as np
import pandas as pd


class CrossSectionalMomentum:
    name = "Cross-Sectional Momentum"

    def __init__(self, lookback=252, skip=21, top_frac=0.3, long_short=True,
                 rebalance="ME"):
        self.lookback = lookback
        self.skip = skip
        self.top_frac = top_frac
        self.long_short = long_short
        self.rebalance = rebalance

    def __call__(self, prices):
        # Momentum signal: return over [t-lookback, t-skip].
        mom = prices.shift(self.skip) / prices.shift(self.lookback) - 1.0

        rebal = [d for d in prices.resample(self.rebalance).last().index
                 if d in prices.index]

        weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        n = prices.shape[1]
        k = max(1, int(round(n * self.top_frac)))

        for d in rebal:
            row = mom.loc[d].dropna()
            if len(row) < 2 * k:
                continue
            ranked = row.sort_values()
            longs, shorts = ranked.index[-k:], ranked.index[:k]
            w = pd.Series(0.0, index=prices.columns)
            w[longs] = 1.0 / len(longs)
            if self.long_short:
                w[shorts] = -1.0 / len(shorts)
            weights.loc[d] = w.values

        return weights.ffill().fillna(0.0)
