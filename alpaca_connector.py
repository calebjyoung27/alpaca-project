import os
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.live import StockDataStream  
from dotenv import load_dotenv
load_dotenv()
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

def get_historical_bars(symbol: str, lookback_days: int = 5, timeframe: TimeFrame = TimeFrame.Day):
    """
    Download historical OHLCV bars for `symbol` covering the last `lookback_days`.

    Returns:
        pandas.DataFrame with columns:
        open, high, low, close, volume, trade_count, vwap
    """
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

    end = datetime.now()
    start = end - timedelta(days=lookback_days)

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=timeframe,
        start=start,
        end=end,
    )

    bars = client.get_stock_bars(request)

    df = bars.df
    if not df.empty:
        df = df.xs(symbol, level="symbol")
    return df

async def _on_quote(quote):
    print(
        f"{quote.symbol}  "
        f"bid: {quote.bid_price:>8.2f} x{quote.bid_size:<6} "
        f"ask: {quote.ask_price:>8.2f} x{quote.ask_size:<6}  "
        f"@ {quote.timestamp}"
    )


def stream_quotes(symbol: str):
    """
    Open a stream of bid/ask quotes for `symbol` and
    print each update as it arrives.
    """
    stream = StockDataStream(API_KEY, SECRET_KEY)
    stream.subscribe_quotes(_on_quote, symbol)

    print(f"Streaming live quotes for {symbol}... press Ctrl+C to stop.")
    try:
        stream.run()
    except KeyboardInterrupt:
        print("\nStream stopped.")

def save_to_csv(df, symbol: str, directory: str = "data") -> str:
    """
    Write a bars DataFrame to a CSV file at "<directory>/<symbol>_bars.csv".
    Returns the path written to.
    """
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, f"{symbol}_bars.csv")
    df.to_csv(filepath)
    print(f"Saved {len(df)} rows to {filepath}")
    return filepath

def plot_ohlcv(df, symbol: str):
    """
    Build a candlestick + volume chart for a bars DataFrame and display it
    in the browser. Returns the Plotly Figure.
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.03,
        subplot_titles=(f"{symbol} Price", "Volume"),
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(x=df.index, y=df["volume"], name="Volume"),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"{symbol} - OHLCV ({len(df)} bars)",
        xaxis_rangeslider_visible=False,
        height=700,
    )

    fig.show()
    return fig

if __name__ == "__main__":
    SYMBOL = "AAPL"

    print(f"Fetching 30 days of daily OHLCV bars for {SYMBOL}...\n")
    df = get_historical_bars(SYMBOL, lookback_days=1826, timeframe=TimeFrame.Day)
    print(df.tail())

    save_to_csv(df, SYMBOL)
    plot_ohlcv(df, SYMBOL)

    print()
    stream_quotes(SYMBOL)