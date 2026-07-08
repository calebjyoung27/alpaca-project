import os
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from features import build_features
from pca_transform import apply_pca, print_pca_summary
from model import create_binary_target, time_based_split, train_gradient_boosting, generate_signal
from backtester import run_backtest
from metrics import compute_all
from strategies import buy_and_hold
from charts import plot_price_with_ml_signal, plot_equity_curve, plot_drawdowns

load_dotenv()
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

LOOKBACK_DAYS = 1826  # at least 5 years, per the assignment's data requirement


def get_symbol() -> str:
    typed = input("Enter a ticker symbol (e.g. AAPL, MSFT, SPY, QQQ, NVDA): ").strip().upper()
    return typed if typed else "AAPL"


def fetch_data(symbol: str, lookback_days: int) -> pd.DataFrame:
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    end = datetime.now()
    start = end - timedelta(days=lookback_days)
    request = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end)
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

    symbol = get_symbol()

    print(f"\nFetching {LOOKBACK_DAYS} days of daily bars for {symbol}...")
    df = fetch_data(symbol, LOOKBACK_DAYS)
    print(f"Got {len(df)} bars.")

    feats = build_features(df).dropna()
    print(f"\nFeature matrix shape (after dropping warm-up NaNs): {feats.shape}")

    pca_result = apply_pca(feats, variance_threshold=0.80)
    print()
    print_pca_summary(pca_result)
    X = pca_result["components"]

    target = create_binary_target(df["close"]).reindex(X.index)
    valid_idx = target.dropna().index
    X = X.loc[valid_idx]
    y = target.loc[valid_idx]

    X_train, X_test, y_train, y_test = time_based_split(X, y, test_size=0.2)
    print(f"\nTrain period: {X_train.index[0].date()} to {X_train.index[-1].date()} ({len(X_train)} days)")
    print(f"Test period:  {X_test.index[0].date()} to {X_test.index[-1].date()} ({len(X_test)} days)")

    model = train_gradient_boosting(X_train, y_train)
    from sklearn.metrics import accuracy_score
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    print(f"\nTrain accuracy: {train_acc:.4f}")
    print(f"Test accuracy:  {test_acc:.4f}")

    signal_df = generate_signal(model, X_test, threshold=0.6)
    ml_position = signal_df["signal"]

    df_test = df.loc[X_test.index]

    results = {}
    results["Buy & Hold"] = run_backtest(df_test, buy_and_hold(df_test))
    results["ML Signal"] = run_backtest(df_test, ml_position)

    table = pd.DataFrame({name: compute_all(res) for name, res in results.items()}).T
    table["Final Value"] = {name: res["final_value"] for name, res in results.items()}
    table["Total P&L"] = {name: res["total_pnl"] for name, res in results.items()}
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    print("\n=== Performance Comparison (test period only) ===")
    print(table)

    os.makedirs("data", exist_ok=True)
    table.to_csv(f"data/{symbol}_ml_performance_comparison.csv")
    print(f"\nSaved comparison table to data/{symbol}_ml_performance_comparison.csv")

    print("\n=== ML Signal Trades ===")
    print(results["ML Signal"]["trades"])

    price_fig = plot_price_with_ml_signal(
        df_test, results["ML Signal"]["trades"], signal_df["prob_up"], symbol
    )
    price_fig.write_html(f"{symbol}_price_chart_ml_signal.html")

    equity_fig = plot_equity_curve(results)
    equity_fig.write_html(f"{symbol}_equity_curve_ml.html")

    drawdown_fig = plot_drawdowns(results)
    drawdown_fig.write_html(f"{symbol}_drawdown_chart_ml.html")

    print(
        f"\nCharts saved: {symbol}_price_chart_ml_signal.html, "
        f"{symbol}_equity_curve_ml.html, {symbol}_drawdown_chart_ml.html"
    )