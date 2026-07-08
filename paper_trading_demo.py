import os
import logging
from datetime import datetime, timedelta

import joblib
import pandas as pd
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.common.exceptions import APIError

from features import build_features

load_dotenv()
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

MODELS_DIR = "models"
THRESHOLD = 0.6
FETCH_LOOKBACK_DAYS = 120

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler("paper_trading_log.txt"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


def fetch_latest_data(symbol: str, lookback_days: int) -> pd.DataFrame:
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    end = datetime.now()
    start = end - timedelta(days=lookback_days)
    request = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end)
    bars = client.get_stock_bars(request)
    df = bars.df
    if not df.empty:
        df = df.xs(symbol, level="symbol")
    return df


def get_current_position_qty(trading_client: TradingClient, symbol: str) -> int:
    try:
        position = trading_client.get_open_position(symbol)
        return int(float(position.qty))
    except APIError:
        return 0


if __name__ == "__main__":
    if not API_KEY or not SECRET_KEY:
        raise SystemExit(
            "Missing credentials. Set ALPACA_API_KEY and ALPACA_SECRET_KEY "
            "(env vars or .env file) before running this script."
        )

    typed = input("Enter the ticker symbol to trade (must match a saved pipeline, e.g. AAPL): ").strip().upper()
    symbol = typed or "AAPL"
    pipeline_path = os.path.join(MODELS_DIR, f"{symbol}_pipeline.joblib")

    if not os.path.exists(pipeline_path):
        raise SystemExit(
            f"No trained pipeline found at {pipeline_path}. Run train_and_save_model.py for {symbol} first."
        )

    pipeline = joblib.load(pipeline_path)
    model = pipeline["model"]
    scaler = pipeline["scaler"]
    pca = pipeline["pca"]
    n_components = pipeline["n_components"]
    feature_columns = pipeline["feature_columns"]

    log.info(f"=== Paper trading run for {symbol} ===")

    df = fetch_latest_data(symbol, FETCH_LOOKBACK_DAYS)
    log.info(f"Fetched {len(df)} bars. Latest bar date: {df.index[-1]}")

    feats = build_features(df).dropna()
    if feats.empty:
        raise SystemExit("Not enough data to compute features after the indicator warm-up period.")
    latest_features = feats.iloc[[-1]][feature_columns]
    log.info("Latest feature row:\n" + latest_features.to_string())

    X_scaled = scaler.transform(latest_features)
    components_full = pca.transform(X_scaled)
    components = pd.DataFrame(
        components_full[:, :n_components],
        index=latest_features.index,
        columns=[f"PC{i + 1}" for i in range(n_components)],
    )
    log.info(f"PCA components (PC1..PC{n_components}): {components.iloc[0].round(4).tolist()}")

    prob_up = model.predict_proba(components)[:, 1][0]
    signal = 1 if prob_up > THRESHOLD else 0
    log.info(f"Predicted P(next-day return > 0) = {prob_up:.4f}  ->  signal = {'LONG' if signal else 'FLAT'}")

    trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
    current_qty = get_current_position_qty(trading_client, symbol)
    log.info(f"Current paper account position: {current_qty} share(s) of {symbol}")

    latest_price = float(df["close"].iloc[-1])

    if signal == 1 and current_qty == 0:
        account = trading_client.get_account()
        cash = float(account.cash)
        qty = int(cash // latest_price)
        if qty > 0:
            order = MarketOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY
            )
            submitted = trading_client.submit_order(order_data=order)
            log.info(
                f"SUBMITTED BUY order: {qty} share(s) of {symbol} at market. "
                f"Order ID: {submitted.id}, status: {submitted.status}"
            )
        else:
            log.info("Signal is LONG, but available cash isn't enough to buy even 1 share.")

    elif signal == 0 and current_qty > 0:
        order = MarketOrderRequest(
            symbol=symbol, qty=current_qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY
        )
        submitted = trading_client.submit_order(order_data=order)
        log.info(
            f"SUBMITTED SELL order: {current_qty} share(s) of {symbol} at market. "
            f"Order ID: {submitted.id}, status: {submitted.status}"
        )

    else:
        log.info("No order submitted -- current position already matches today's signal.")

    log.info("=== Run complete ===\n")