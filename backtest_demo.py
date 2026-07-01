"""
Runs all three strategies on the backtesting engine and creates
the evaluation statistics and charts.
"""

import os
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from strategies import (
    buy_and_hold,
    strategy_1_macd_adx,
    strategy_2_rsi_bollinger,
    strategy_3_custom,
)
from backtester import run_backtest
from metrics import compute_all
from indicators import macd, adx, rsi, bollinger_bands, ema, chaikin_money_flow, stochastic_oscillator
from charts import (
    plot_price_with_signals,
    plot_price_with_bollinger_rsi,
    plot_price_with_custom_indicators,
    plot_equity_curve,
    plot_drawdowns,
)

load_dotenv()
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

SYMBOL_DEFAULT = "AAPL"
LOOKBACK_DAYS = 1826  # at least 5 years, per the assignment's historical data requirement


def get_symbol() -> str:
    """Let the user choose which ticker to backtest."""
    typed = input(f"Enter a ticker symbol to backtest (default: {SYMBOL_DEFAULT}): ").strip().upper()
    return typed if typed else SYMBOL_DEFAULT


def fetch_backtest_data(symbol: str, lookback_days: int) -> pd.DataFrame:
    """Pull daily bars for backtesting -- saved separately from last week's 30-day CSV."""
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    end = datetime.now()
    start = end - timedelta(days=lookback_days)
    request = StockBarsRequest(
        symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end
    )
    bars = client.get_stock_bars(request)
    df = bars.df
    if not df.empty:
        df = df.xs(symbol, level="symbol")
    return df


if __name__ == "__main__":
    if not API_KEY or not SECRET_KEY:
        raise SystemExit(
            "Missing credentials. Set ALPACA_API_KEY and ALPACA_SECRET_KEY "
            "(env vars or .env file) before running this script."
        )

    SYMBOL = get_symbol()

    print(f"Fetching {LOOKBACK_DAYS} days of daily bars for {SYMBOL}...")
    df = fetch_backtest_data(SYMBOL, LOOKBACK_DAYS)
    print(f"Got {len(df)} bars.\n")

    os.makedirs("data", exist_ok=True)
    df.to_csv(f"data/{SYMBOL}_backtest_bars.csv")

    # --- Run every strategy through the same reusable engine ---
    results = {}
    results["Buy & Hold"] = run_backtest(df, buy_and_hold(df))

    s1_position = strategy_1_macd_adx(df)
    results["Strategy 1 (MACD/ADX)"] = run_backtest(df, s1_position)

    s2_position = strategy_2_rsi_bollinger(df)
    results["Strategy 2 (RSI/Bollinger)"] = run_backtest(df, s2_position)

    s3_position = strategy_3_custom(df)
    results["Strategy 3 (Custom)"] = run_backtest(df, s3_position)

    # --- Performance comparison table ---
    table = pd.DataFrame({name: compute_all(res) for name, res in results.items()}).T
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print("=== Performance Comparison ===")
    print(table)
    table.to_csv("data/performance_comparison.csv")

    # --- Charts ---
    macd_line, signal_line, _ = macd(df["close"])
    _, _, adx_line = adx(df["high"], df["low"], df["close"])

    price_fig_s1 = plot_price_with_signals(
        df, results["Strategy 1 (MACD/ADX)"]["trades"], macd_line, signal_line, adx_line, SYMBOL
    )
    price_fig_s1.write_html("price_chart_strategy1.html")

    rsi_line = rsi(df["close"])
    middle_band, upper_band, lower_band = bollinger_bands(df["close"])

    price_fig_s2 = plot_price_with_bollinger_rsi(
        df, results["Strategy 2 (RSI/Bollinger)"]["trades"],
        rsi_line, upper_band, middle_band, lower_band, SYMBOL,
    )
    price_fig_s2.write_html("price_chart_strategy2.html")

    ema_fast_line = ema(df["close"], 20)
    ema_slow_line = ema(df["close"], 50)
    cmf = chaikin_money_flow(df["high"], df["low"], df["close"], df["volume"])
    percent_k, _ = stochastic_oscillator(df["high"], df["low"], df["close"])

    price_fig_s3 = plot_price_with_custom_indicators(
        df, results["Strategy 3 (Custom)"]["trades"],
        ema_fast_line, ema_slow_line, cmf, percent_k, SYMBOL,
    )
    price_fig_s3.write_html("price_chart_strategy3.html")

    equity_fig = plot_equity_curve(results)
    equity_fig.write_html("equity_curve.html")

    drawdown_fig = plot_drawdowns(results)
    drawdown_fig.write_html("drawdown_chart.html")

    print(
        "\nCharts saved: price_chart_strategy1.html, price_chart_strategy2.html, "
        "price_chart_strategy3.html, equity_curve.html, drawdown_chart.html"
    )