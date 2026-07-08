import numpy as np
import pandas as pd
import yfinance as yf

goog = yf.download("GOOG", start="2008-01-01", end="2018-01-01")

def rolling_slope(series: pd.Series, window: int = 20) -> float:
    """Slope of a linear fit (y = closing prices, x = 0..window-1) over the window."""
    if series.isna().any():
        return np.nan
    x = np.arange(window)
    slope, _intercept = np.polyfit(x, series.values, 1)
    return slope

goog["slope"] = goog["Close"].rolling(window=20).apply(
    lambda window: rolling_slope(pd.Series(window), 20), raw=False
)

goog["signal"] = np.where(goog["slope"] > 0, 1, np.where(goog["slope"] < 0, -1, 0))

goog["returns"] = goog["Close"].pct_change()
goog["strategy"] = goog["signal"].shift(1) * goog["returns"]

strategy_return = goog["strategy"].cumsum().iloc[-1]
print("Cumulative strategy return:", strategy_return)