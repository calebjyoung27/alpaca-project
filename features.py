"""
Takes a raw OHLCV DataFrame and creates a matrix of technical indicators,
log returns, and rolling statistics.
"""

import pandas as pd

from indicators import (
    macd,
    adx,
    rsi,
    stochastic_oscillator,
    bollinger_bands,
    obv,
    log_returns,
    rolling_mean_std,
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]

    features = pd.DataFrame(index=df.index)

    macd_line, macd_signal, macd_hist = macd(close)
    features["macd"] = macd_line
    features["macd_signal"] = macd_signal
    features["macd_hist"] = macd_hist

    _, _, adx_line = adx(high, low, close)
    features["adx"] = adx_line

    features["rsi_14"] = rsi(close)

    stoch_k, stoch_d = stochastic_oscillator(high, low, close)
    features["stoch_k"] = stoch_k
    features["stoch_d"] = stoch_d

    bb_middle, bb_upper, bb_lower = bollinger_bands(close)
    features["bb_upper"] = bb_upper
    features["bb_middle"] = bb_middle
    features["bb_lower"] = bb_lower

    features["obv"] = obv(close, volume)

    features["log_return"] = log_returns(close)

    roll_mean_10, roll_std_10 = rolling_mean_std(close, 10)
    roll_mean_20, roll_std_20 = rolling_mean_std(close, 20)
    features["roll_mean_10"] = roll_mean_10
    features["roll_std_10"] = roll_std_10
    features["roll_mean_20"] = roll_mean_20
    features["roll_std_20"] = roll_std_20

    return features