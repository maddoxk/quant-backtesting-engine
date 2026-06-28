"""Strategy 3: Mean reversion (z-score / Bollinger style).

For each asset compute a rolling z-score of price vs its moving average.
Bet against deviations: short when z is high (overbought), long when z is low
(oversold). Position size scales with -z, capped, and the book is normalized to
unit gross leverage each day.
"""
import numpy as np
import pandas as pd


class MeanReversion:
    name = "Mean Reversion"

    def __init__(self, window=20, z_cap=2.0, entry=1.0):
        self.window = window
        self.z_cap = z_cap
        self.entry = entry

    def __call__(self, prices):
        ma = prices.rolling(self.window).mean()
        sd = prices.rolling(self.window).std(ddof=0)
        z = (prices - ma) / sd.replace(0.0, np.nan)

        # Contrarian raw signal, only act beyond entry threshold.
        raw = -z.clip(-self.z_cap, self.z_cap)
        raw = raw.where(z.abs() >= self.entry, 0.0)
        raw = raw.where(sd.notna(), 0.0).fillna(0.0)

        gross = raw.abs().sum(axis=1)
        weights = raw.div(gross.replace(0.0, np.nan), axis=0).fillna(0.0)
        return weights
