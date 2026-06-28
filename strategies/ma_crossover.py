"""Strategy 1: Moving-average crossover (trend following).

Long an asset when its fast SMA is above its slow SMA, flat otherwise.
Capital is split equally across all assets currently signalled long.
"""
import pandas as pd


class MovingAverageCrossover:
    name = "MA Crossover"

    def __init__(self, fast=50, slow=200, allow_short=False):
        self.fast = fast
        self.slow = slow
        self.allow_short = allow_short

    def __call__(self, prices):
        fast = prices.rolling(self.fast).mean()
        slow = prices.rolling(self.slow).mean()
        signal = (fast > slow).astype(float)
        if self.allow_short:
            signal = signal * 2.0 - 1.0  # +1 long, -1 short
        signal = signal.where(slow.notna(), 0.0)
        gross = signal.abs().sum(axis=1)
        weights = signal.div(gross.replace(0.0, pd.NA), axis=0).fillna(0.0)
        return weights
