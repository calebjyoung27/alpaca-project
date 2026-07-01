"""
strategies.py

Each strategy function takes an OHLCV DataFrame and returns a position
Series of 0s/1s -- the *target* position at each bar -- ready to feed
straight into backtester.run_backtest(). This keeps every strategy
interchangeable through the same reusable engine.
"""

import pandas as pd

from indicators import macd, adx, rsi, bollinger_bands, ema, chaikin_money_flow, stochastic_oscillator


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1, index=df.index, name="position")


def strategy_1_macd_adx(df: pd.DataFrame, adx_threshold: float = 25.0) -> pd.Series:
    macd_line, signal_line, _ = macd(df["close"])
    _, _, adx_line = adx(df["high"], df["low"], df["close"])

    position = pd.Series(0, index=df.index, name="position")
    in_position = False

    for i in range(len(df)):
        macd_val = macd_line.iloc[i]
        signal_val = signal_line.iloc[i]
        adx_val = adx_line.iloc[i]

        # Indicators aren't valid yet during the warm-up period -- stay flat.
        if pd.isna(macd_val) or pd.isna(signal_val) or pd.isna(adx_val):
            position.iloc[i] = 0
            continue

        if not in_position and macd_val > signal_val and adx_val > adx_threshold:
            in_position = True
        elif in_position and macd_val < signal_val:
            in_position = False

        position.iloc[i] = 1 if in_position else 0

    return position


def strategy_2_rsi_bollinger(
    df: pd.DataFrame,
    rsi_period: int = 14,
    bb_period: int = 20,
    bb_std: float = 2.0,
    rsi_oversold: float = 30.0,
    rsi_overbought: float = 70.0,
) -> pd.Series:
    rsi_line = rsi(df["close"], rsi_period)
    _, upper_band, lower_band = bollinger_bands(df["close"], bb_period, bb_std)

    position = pd.Series(0, index=df.index, name="position")
    in_position = False

    for i in range(len(df)):
        rsi_val = rsi_line.iloc[i]
        close_val = df["close"].iloc[i]
        lower_val = lower_band.iloc[i]
        upper_val = upper_band.iloc[i]

        if pd.isna(rsi_val) or pd.isna(lower_val) or pd.isna(upper_val):
            position.iloc[i] = 0
            continue

        if not in_position and rsi_val < rsi_oversold and close_val < lower_val:
            in_position = True
        elif in_position and rsi_val > rsi_overbought and close_val > upper_val:
            in_position = False

        position.iloc[i] = 1 if in_position else 0

    return position


def strategy_3_custom(
    df: pd.DataFrame,
    cmf_period: int = 20,
    cmf_buy: float = 0.05,
    cmf_sell: float = -0.05,
    ema_fast: int = 20,
    ema_slow: int = 50,
    stoch_k_period: int = 14,
    stoch_oversold: float = 20.0,
    stoch_overbought: float = 80.0,
) -> pd.Series:
    cmf = chaikin_money_flow(df["high"], df["low"], df["close"], df["volume"], cmf_period)
    ema_fast_line = ema(df["close"], ema_fast)
    ema_slow_line = ema(df["close"], ema_slow)
    percent_k, _ = stochastic_oscillator(df["high"], df["low"], df["close"], stoch_k_period)

    position = pd.Series(0, index=df.index, name="position")
    in_position = False

    for i in range(len(df)):
        cmf_val = cmf.iloc[i]
        fast_val = ema_fast_line.iloc[i]
        slow_val = ema_slow_line.iloc[i]
        k_val = percent_k.iloc[i]

        if pd.isna(cmf_val) or pd.isna(fast_val) or pd.isna(slow_val) or pd.isna(k_val):
            position.iloc[i] = 0
            continue

        buy_condition = (cmf_val > cmf_buy) and (fast_val > slow_val) and (k_val < stoch_oversold)
        sell_condition = (cmf_val < cmf_sell) and (fast_val < slow_val) and (k_val > stoch_overbought)

        if not in_position and buy_condition:
            in_position = True
        elif in_position and sell_condition:
            in_position = False

        position.iloc[i] = 1 if in_position else 0

    return position