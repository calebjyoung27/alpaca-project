import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def total_return(portfolio_value: pd.Series) -> float:
    return portfolio_value.iloc[-1] / portfolio_value.iloc[0] - 1


def cagr(portfolio_value: pd.Series) -> float:
    n_years = len(portfolio_value) / TRADING_DAYS_PER_YEAR
    if n_years == 0:
        return 0.0
    total_ret = portfolio_value.iloc[-1] / portfolio_value.iloc[0]
    return total_ret ** (1 / n_years) - 1


def volatility(daily_returns: pd.Series) -> float:
    return daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def sharpe_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = daily_returns - (risk_free_rate / TRADING_DAYS_PER_YEAR)
    if excess.std() == 0:
        return 0.0
    return (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)


def sortino_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = daily_returns - (risk_free_rate / TRADING_DAYS_PER_YEAR)
    downside = excess[excess < 0]
    downside_std = downside.std()
    if downside_std == 0 or pd.isna(downside_std):
        return 0.0
    return (excess.mean() / downside_std) * np.sqrt(TRADING_DAYS_PER_YEAR)


def max_drawdown(portfolio_value: pd.Series) -> float:
    running_max = portfolio_value.cummax()
    drawdown = portfolio_value / running_max - 1
    return drawdown.min()


def drawdown_series(portfolio_value: pd.Series) -> pd.Series:
    running_max = portfolio_value.cummax()
    return portfolio_value / running_max - 1


def win_rate(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0

    buys = trades[trades["action"] == "BUY"]["value"].reset_index(drop=True)
    sells = trades[trades["action"] == "SELL"]["value"].reset_index(drop=True)

    n_complete = min(len(buys), len(sells))
    if n_complete == 0:
        return 0.0

    profits = sells.iloc[:n_complete].values - buys.iloc[:n_complete].values
    return (profits > 0).sum() / n_complete


def compute_all(results: dict, risk_free_rate: float = 0.0) -> dict:
    pv = results["portfolio_value"]
    dr = results["daily_returns"]
    trades = results["trades"]
    return {
        "Total Return": total_return(pv),
        "CAGR": cagr(pv),
        "Volatility": volatility(dr),
        "Sharpe Ratio": sharpe_ratio(dr, risk_free_rate),
        "Sortino Ratio": sortino_ratio(dr, risk_free_rate),
        "Max Drawdown": max_drawdown(pv),
        "Win Rate": win_rate(trades),
    }