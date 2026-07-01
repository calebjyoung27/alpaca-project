"""
Backtesting engine that follows the rules specified in the assignment.
"""

import pandas as pd


def run_backtest(df: pd.DataFrame, position: pd.Series, initial_capital: float = 100_000.0) -> dict:
    """
    Simulate trading a single symbol against a target position series.

    Args:
        df: OHLCV DataFrame indexed by timestamp; must contain a 'close' column.
        position: Series of 0/1 target positions aligned to df.index.
        initial_capital: starting cash.

    Returns:
        dict with keys:
            'portfolio_value' : pd.Series, total account value at each bar
            'daily_returns'   : pd.Series, day-over-day pct change
            'trades'          : pd.DataFrame log of every buy/sell executed
            'final_value'     : float
    """
    position = position.reindex(df.index).fillna(0)

    cash = initial_capital
    shares = 0
    current_position = 0

    portfolio_values = []
    trade_log = []

    for date, row in df.iterrows():
        price = row["close"]
        target = position.loc[date]

        if target == 1 and current_position == 0:
            shares = int(cash // price)  # whole shares only, no leverage
            cost = shares * price
            cash -= cost
            current_position = 1
            trade_log.append(
                {"date": date, "action": "BUY", "price": price, "shares": shares, "value": cost}
            )

        elif target == 0 and current_position == 1:
            proceeds = shares * price
            cash += proceeds
            trade_log.append(
                {"date": date, "action": "SELL", "price": price, "shares": shares, "value": proceeds}
            )
            shares = 0
            current_position = 0

        portfolio_values.append(cash + shares * price)

    portfolio_value = pd.Series(portfolio_values, index=df.index, name="portfolio_value")
    daily_returns = portfolio_value.pct_change().fillna(0)
    trades = pd.DataFrame(trade_log)

    return {
        "portfolio_value": portfolio_value,
        "daily_returns": daily_returns,
        "trades": trades,
        "final_value": portfolio_value.iloc[-1],
    }