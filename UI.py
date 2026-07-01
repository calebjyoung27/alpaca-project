import threading
import streamlit as st
from alpaca.data.live import StockDataStream

API_KEY = "PK27BAU2QGG7ORGBCS4FBPOBFF"
SECRET_KEY = "6pQKK9RUivD172mfn5cpyZ4nGPHHP5bH35TKkxsqMQdF"

st.set_page_config(page_title="Live Quote Viewer", page_icon="📈")

latest = {"symbol": None, "bid": None, "ask": None, "last_trade": None}

if "stream_obj" not in st.session_state:
    st.session_state.stream_obj = None
if "stream_thread" not in st.session_state:
    st.session_state.stream_thread = None

async def _on_quote(quote):
    """Fires every time a new bid/ask quote arrives."""
    latest["bid"] = quote.bid_price
    latest["ask"] = quote.ask_price

async def _on_trade(trade):
    """Fires every time a new trade arrives."""
    latest["last_trade"] = trade.price

def _run_stream(symbol: str, stream: StockDataStream):
    stream.subscribe_quotes(_on_quote, symbol)
    stream.subscribe_trades(_on_trade, symbol)
    stream.run()


def start_stream(symbol: str):
    """Stop any existing stream and start a fresh one for `symbol`."""
    old_stream = st.session_state.stream_obj
    if old_stream is not None:
        try:
            old_stream.stop()
        except Exception:
            pass

    latest.update({"symbol": symbol, "bid": None, "ask": None, "last_trade": None})

    new_stream = StockDataStream(API_KEY, SECRET_KEY)
    st.session_state.stream_obj = new_stream

    thread = threading.Thread(target=_run_stream, args=(symbol, new_stream), daemon=True)
    thread.start()
    st.session_state.stream_thread = thread

st.title("Live Quote Viewer")

symbol_input = st.text_input("Ticker symbol", value="AAPL").strip().upper()

if st.button("Track this symbol"):
    start_stream(symbol_input)
    st.success(f"Now streaming {symbol_input}...")


@st.fragment(run_every="1s")
def show_quote():
    if latest["symbol"] is None:
        st.info("Enter a ticker above and click 'Track this symbol' to begin.")
        return

    st.subheader(latest["symbol"])
    col1, col2, col3 = st.columns(3)
    col1.metric("Bid", f"${latest['bid']:.2f}" if latest["bid"] is not None else "—")
    col2.metric("Ask", f"${latest['ask']:.2f}" if latest["ask"] is not None else "—")
    col3.metric(
        "Last Trade",
        f"${latest['last_trade']:.2f}" if latest["last_trade"] is not None else "—",
    )


show_quote()