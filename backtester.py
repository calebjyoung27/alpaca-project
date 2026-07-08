import pandas as pd

def run_backtest(df: pd.DataFrame, position: pd.Series, initial_capital: float = 100_000.0) -> dict:
    position = position.reindex(df.index).fillna(0)

    cash = initial_capital
    shares = 0
    current_position = 0
    cost_basis = 0.0

    portfolio_values = []
    trade_log = []

    for date, row in df.iterrows():
        price = row["close"]
        target = position.loc[date]

        if target == 1 and current_position == 0:
            shares = int(cash // price)
            cost = shares * price
            cash -= cost
            cost_basis = cost
            current_position = 1
            trade_log.append(
                {"date": date, "action": "BUY", "price": price, "shares": shares, "value": cost, "pnl": None}
            )

        elif target == 0 and current_position == 1:
            proceeds = shares * price
            cash += proceeds
            trade_pnl = proceeds - cost_basis
            trade_log.append(
                {"date": date, "action": "SELL", "price": price, "shares": shares, "value": proceeds, "pnl": trade_pnl}
            )
            shares = 0
            current_position = 0
            cost_basis = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio_value = pd.Series(portfolio_values, index=df.index, name="portfolio_value")
    daily_returns = portfolio_value.pct_change().fillna(0)
    pnl = portfolio_value - initial_capital
    trades = pd.DataFrame(trade_log)

    return {
        "portfolio_value": portfolio_value,
        "daily_returns": daily_returns,
        "trades": trades,
        "pnl": pnl,
        "final_value": portfolio_value.iloc[-1],
        "total_pnl": portfolio_value.iloc[-1] - initial_capital,
    }