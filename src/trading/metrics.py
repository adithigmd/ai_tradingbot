import numpy as np
import pandas as pd


def compute_drawdown(equity: pd.Series) -> tuple[float, pd.Series]:
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_dd = float(drawdown.min())  # negative number
    return max_dd, drawdown


def compute_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    # Avoid divide-by-zero
    if returns.std(ddof=0) == 0:
        return 0.0
    return float((returns.mean() / returns.std(ddof=0)) * np.sqrt(periods_per_year))


def compute_trade_stats(decisions_df: pd.DataFrame) -> dict:
    # A "trade" here means an action BUY or SELL (not HOLD)
    trades = decisions_df[decisions_df["Action"].isin(["BUY", "SELL"])].copy()
    n_trades = int(len(trades))

    # Win rate: count SELLs where equity increased since previous SELL (simple proxy)
    # (We’ll keep it simple now; later we can compute per-position PnL precisely.)
    sells = trades[trades["Action"] == "SELL"].copy()
    if len(sells) < 2:
        win_rate = 0.0
    else:
        sell_equity = sells["Equity"].astype(float).values
        wins = (sell_equity[1:] > sell_equity[:-1]).sum()
        win_rate = float(wins / (len(sell_equity) - 1))

    return {"n_trades": n_trades, "win_rate": win_rate}
