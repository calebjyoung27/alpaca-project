import plotly.graph_objects as go
from plotly.subplots import make_subplots

from metrics import drawdown_series


def _add_trade_markers(fig, trades, row=1, col=1):
    if trades.empty:
        return
    buys = trades[trades["action"] == "BUY"]
    sells = trades[trades["action"] == "SELL"]
    fig.add_trace(
        go.Scatter(
            x=buys["date"], y=buys["price"], mode="markers", name="Buy",
            marker=dict(symbol="triangle-up", size=11, color="green"),
        ),
        row=row, col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=sells["date"], y=sells["price"], mode="markers", name="Sell",
            marker=dict(symbol="triangle-down", size=11, color="red"),
        ),
        row=row, col=col,
    )


def plot_price_with_signals(df, trades, macd_line, signal_line, adx_line, symbol, adx_threshold=25.0):
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.25, 0.25],
        vertical_spacing=0.04,
        subplot_titles=(f"{symbol} Price & Signals", "MACD", "ADX"),
    )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["close"], name="Close", line=dict(color="#1f77b4")), row=1, col=1
    )
    _add_trade_markers(fig, trades, row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=macd_line, name="MACD", line=dict(color="#1f77b4")), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=signal_line, name="Signal", line=dict(color="orange")), row=2, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=adx_line, name="ADX", line=dict(color="purple")), row=3, col=1)
    fig.add_hline(y=adx_threshold, line_dash="dash", line_color="gray", row=3, col=1)

    fig.update_layout(height=900, title=f"{symbol} - Strategy 1 (MACD/ADX)")
    return fig


def plot_price_with_bollinger_rsi(
    df, trades, rsi_line, upper_band, middle_band, lower_band, symbol,
    rsi_oversold=30.0, rsi_overbought=70.0,
):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.05,
        subplot_titles=(f"{symbol} Price & Bollinger Bands", "RSI"),
    )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["close"], name="Close", line=dict(color="#1f77b4")), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=upper_band, name="Upper Band", line=dict(color="gray", dash="dot")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=middle_band, name="Middle Band (SMA)", line=dict(color="gray")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=lower_band, name="Lower Band", line=dict(color="gray", dash="dot")),
        row=1, col=1,
    )
    _add_trade_markers(fig, trades, row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=rsi_line, name="RSI", line=dict(color="purple")), row=2, col=1)
    fig.add_hline(y=rsi_overbought, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=rsi_oversold, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(height=800, title=f"{symbol} - Strategy 2 (RSI/Bollinger Bands)")
    return fig


def plot_price_with_custom_indicators(
    df, trades, ema_fast_line, ema_slow_line, cmf, percent_k, symbol,
    cmf_buy=0.05, cmf_sell=-0.05, stoch_oversold=20.0, stoch_overbought=80.0,
):
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.25, 0.25],
        vertical_spacing=0.04,
        subplot_titles=(f"{symbol} Price & EMAs", "Chaikin Money Flow", "Stochastic %K"),
    )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["close"], name="Close", line=dict(color="#1f77b4")), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=ema_fast_line, name="EMA Fast", line=dict(color="orange")), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=ema_slow_line, name="EMA Slow", line=dict(color="brown")), row=1, col=1
    )
    _add_trade_markers(fig, trades, row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=cmf, name="CMF", line=dict(color="teal")), row=2, col=1)
    fig.add_hline(y=cmf_buy, line_dash="dash", line_color="green", row=2, col=1)
    fig.add_hline(y=cmf_sell, line_dash="dash", line_color="red", row=2, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=percent_k, name="%K", line=dict(color="purple")), row=3, col=1)
    fig.add_hline(y=stoch_overbought, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=stoch_oversold, line_dash="dash", line_color="green", row=3, col=1)

    fig.update_layout(height=900, title=f"{symbol} - Strategy 3 (Custom: CMF/EMA/Stochastic)")
    return fig


def plot_price_with_ml_signal(df, trades, prob_up, symbol, threshold=0.6):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.05,
        subplot_titles=(f"{symbol} Price & Signals", "Model Predicted P(next-day return > 0)"),
    )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["close"], name="Close", line=dict(color="#1f77b4")), row=1, col=1
    )
    _add_trade_markers(fig, trades, row=1, col=1)

    fig.add_trace(
        go.Scatter(x=prob_up.index, y=prob_up, name="P(up)", line=dict(color="teal")), row=2, col=1
    )
    fig.add_hline(y=threshold, line_dash="dash", line_color="gray", row=2, col=1)

    fig.update_layout(height=800, title=f"{symbol} - ML Signal (Gradient Boosting)")
    return fig


def plot_equity_curve(results: dict):
    fig = go.Figure()
    for name, res in results.items():
        fig.add_trace(go.Scatter(x=res["portfolio_value"].index, y=res["portfolio_value"], name=name))
    fig.update_layout(
        title="Equity Curve Comparison",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        height=500,
    )
    return fig


def plot_drawdowns(results: dict):
    fig = go.Figure()
    for name, res in results.items():
        dd = drawdown_series(res["portfolio_value"])
        fig.add_trace(go.Scatter(x=dd.index, y=dd * 100, name=name))
    fig.update_layout(
        title="Drawdown Comparison",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        height=500,
    )
    return fig