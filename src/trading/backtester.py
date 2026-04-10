import argparse
import joblib
import json
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, RESULTS_MODELS, RESULTS_BACKTESTS
from src.features.build_features import FEATURE_COLS


def decide_thresholds(proba: np.ndarray, top_pct: float, sell_pct: float, use_fixed: bool = False):
    """
    top_pct: fraction for BUY signals (top tail)
    sell_pct: fraction for SELL signals (bottom tail)
    use_fixed: if True, use fixed 0.5 buy threshold and 0.5 sell threshold (standard)
    Returns: (buy_thr, sell_thr)
    """
    if use_fixed:
        return 0.5, 0.5
    s = pd.Series(proba)
    buy_thr = float(s.quantile(1.0 - top_pct))
    sell_thr = float(s.quantile(sell_pct))
    return buy_thr, sell_thr


def compute_drawdown(equity: pd.Series):
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_dd = float(drawdown.min())  # negative
    return max_dd, drawdown


def compute_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if len(returns) < 2:
        return 0.0
    std = returns.std(ddof=0)
    if std == 0 or np.isnan(std):
        return 0.0
    return float((returns.mean() / std) * np.sqrt(periods_per_year))


def analyze_temporal_bias(decisions_df: pd.DataFrame, proba: np.ndarray) -> dict:
    """
    Analyze if there's temporal bias in predictions (e.g., more sells in recent years).
    """
    if 'Time' not in decisions_df.columns:
        return {}
    
    # Convert Time to datetime if it's not already
    decisions_df = decisions_df.copy()
    decisions_df['Time'] = pd.to_datetime(decisions_df['Time'])
    decisions_df['Year'] = decisions_df['Time'].dt.year
    
    # Analyze by year
    yearly_stats = []
    for year in sorted(decisions_df['Year'].unique()):
        year_data = decisions_df[decisions_df['Year'] == year]
        year_proba = proba[decisions_df['Year'] == year]
        
        buy_count = len(year_data[year_data['Action'] == 'BUY'])
        sell_count = len(year_data[year_data['Action'] == 'SELL'])
        hold_count = len(year_data[year_data['Action'] == 'HOLD'])
        total_count = len(year_data)
        
        avg_proba = np.mean(year_proba) if len(year_proba) > 0 else 0.0
        
        yearly_stats.append({
            'year': int(year),
            'buy_count': int(buy_count),
            'sell_count': int(sell_count),
            'hold_count': int(hold_count),
            'total_count': int(total_count),
            'buy_rate': float(buy_count / total_count) if total_count > 0 else 0.0,
            'sell_rate': float(sell_count / total_count) if total_count > 0 else 0.0,
            'avg_proba': float(avg_proba)
        })
    
    # Check for recent bias (last 2 years vs first 2 years)
    if len(yearly_stats) >= 4:
        recent_years = yearly_stats[-2:]  # Last 2 years
        early_years = yearly_stats[:2]    # First 2 years
        
        recent_sell_rate = np.mean([y['sell_rate'] for y in recent_years])
        early_sell_rate = np.mean([y['sell_rate'] for y in early_years])
        
        recent_avg_proba = np.mean([y['avg_proba'] for y in recent_years])
        early_avg_proba = np.mean([y['avg_proba'] for y in early_years])
        
        bias_analysis = {
            'recent_sell_rate': float(recent_sell_rate),
            'early_sell_rate': float(early_sell_rate),
            'sell_rate_increase': float(recent_sell_rate - early_sell_rate),
            'recent_avg_proba': float(recent_avg_proba),
            'early_avg_proba': float(early_avg_proba),
            'proba_decrease': float(early_avg_proba - recent_avg_proba),
            'has_temporal_bias': bool(recent_sell_rate > early_sell_rate + 0.05)  # 5% threshold
        }
    else:
        bias_analysis = {}
    
    return {
        'yearly_stats': yearly_stats,
        'bias_analysis': bias_analysis
    }
    trades = decisions_df[decisions_df["Action"].isin(["BUY", "SELL"])].copy()
    n_trades = int(len(trades))

    sells = trades[trades["Action"] == "SELL"].copy()
    if len(sells) < 2:
        win_rate = 0.0
    else:
        sell_equity = sells["Equity"].astype(float).values
        wins = (sell_equity[1:] > sell_equity[:-1]).sum()
        win_rate = float(wins / (len(sell_equity) - 1))

    return {"n_trades": n_trades, "win_rate": win_rate}


def compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Average True Range — measures volatility per bar."""
    high = df["close"].values  # fallback if no high/low
    low  = df["close"].values
    close = df["close"].values

    if "high" in df.columns and "low" in df.columns:
        high = df["high"].values
        low  = df["low"].values

    tr = np.maximum(high - low,
         np.maximum(np.abs(high - np.roll(close, 1)),
                    np.abs(low  - np.roll(close, 1))))
    tr[0] = high[0] - low[0]

    atr = np.zeros(len(tr))
    atr[period - 1] = tr[:period].mean()
    for i in range(period, len(tr)):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return atr


def run_backtest(
    df: pd.DataFrame,
    proba: np.ndarray,
    buy_thr: float,
    sell_thr: float,
    start_cash: float = 10_000.0,
    trade_frac: float = 0.10,
    commission: float = 0.001,
    # ── Experimental filters ──────────────────────────────────────────────
    atr_stop_multiplier: float = 0.0,   # 0 = disabled. e.g. 2.0 = exit if price drops 2×ATR from entry
    noise_gate_min_proba: float = 0.0,  # 0 = disabled. e.g. 0.55 = only trade when |p - 0.5| > 0.05
    regime_col: str = "",               # "" = disabled. e.g. "trend_regime" = only BUY in bull regime
    confidence_sizing: bool = False,    # scale trade_frac by signal confidence
):
    # Reset index to ensure positional access works
    df = df.reset_index(drop=True)
    
    cash = float(start_cash)
    position = 0.0  # shares
    decisions = []
    entry_price = 0.0   # for ATR stop tracking

    # Pre-compute ATR if stop is enabled
    atr = compute_atr(df) if atr_stop_multiplier > 0 else np.zeros(len(df))

    # Pre-fetch regime column if enabled
    regime_vals = df[regime_col].values if regime_col and regime_col in df.columns else None

    for i in range(len(df)):
        price = float(df.iloc[i]["close"])
        timestamp = str(df.iloc[i]["timestamp"])
        p_up = float(proba[i])

        action = "HOLD"
        reason = ""

        # ── Filter 1: Noise Gate ──────────────────────────────────────────
        # Only act when model confidence is meaningfully above 0.5
        signal_strength = abs(p_up - 0.5)
        noise_blocked = noise_gate_min_proba > 0 and signal_strength < (noise_gate_min_proba - 0.5)

        # ── Filter 2: Regime Guard ────────────────────────────────────────
        # Only BUY when market is in a bull regime (regime_col == 1)
        in_bull_regime = True
        if regime_vals is not None:
            in_bull_regime = bool(regime_vals[i] == 1)

        # ── Filter 3: ATR Stop ────────────────────────────────────────────
        # Force SELL if price drops more than N×ATR below entry
        atr_stop_triggered = False
        if atr_stop_multiplier > 0 and position > 0 and entry_price > 0:
            stop_level = entry_price - atr_stop_multiplier * atr[i]
            if price < stop_level:
                atr_stop_triggered = True

        # ── Filter 4: Confidence-based position sizing ────────────────────
        if confidence_sizing:
            # Scale between 50% and 150% of base trade_frac based on confidence
            confidence_scale = 0.5 + signal_strength * 2.0  # 0.5–1.5×
            effective_frac = min(trade_frac * confidence_scale, 0.30)
        else:
            effective_frac = trade_frac

        # ── Decision logic ────────────────────────────────────────────────
        if atr_stop_triggered:
            # ATR stop — sell entire position
            proceeds = position * price * (1 - commission)
            cash += proceeds
            position = 0.0
            entry_price = 0.0
            action = "SELL"
            reason = f"ATR stop triggered (price={price:.2f} < stop={entry_price - atr_stop_multiplier * atr[i]:.2f})"

        elif p_up >= buy_thr and cash > 0 and not noise_blocked and in_bull_regime:
            spend = cash * effective_frac
            cost = spend * (1 + commission)
            if cost > cash:
                spend = cash / (1 + commission)
                cost = cash
            qty = spend / price
            cash -= cost
            if position == 0:
                entry_price = price  # record entry for ATR stop
            position += qty
            action = "BUY"
            reason = f"p_up={p_up:.3f} >= {buy_thr:.3f}"
            if confidence_sizing:
                reason += f" | size={effective_frac*100:.1f}%"
            if regime_vals is not None:
                reason += f" | regime={'bull' if in_bull_regime else 'bear'}"

        elif p_up <= sell_thr and position > 0 and not noise_blocked:
            sell_qty = position * effective_frac
            proceeds = sell_qty * price * (1 - commission)
            cash += proceeds
            position -= sell_qty
            if position < 1e-8:
                position = 0.0
                entry_price = 0.0
            action = "SELL"
            reason = f"p_up={p_up:.3f} <= {sell_thr:.3f}"

        else:
            if noise_blocked:
                reason = f"Noise gate blocked (|p-0.5|={signal_strength:.3f} < {noise_gate_min_proba-0.5:.3f})"
            elif not in_bull_regime:
                reason = f"Regime guard: bear market, no BUY"
            elif position > 0:
                reason = f"Hold (p_up={p_up:.3f})"
            else:
                reason = f"No position (p_up={p_up:.3f})"

        equity = cash + position * price

        decisions.append({
            "Time": timestamp,
            "Prediction": round(p_up, 4),
            "Action": action,
            "Price": round(price, 2),
            "Reason": reason,
            "Cash": round(cash, 2),
            "Position": round(position, 6),
            "Equity": round(equity, 2),
        })

    decisions_df = pd.DataFrame(decisions)
    equity_curve = decisions_df["Equity"].astype(float)
    return decisions_df, equity_curve


def compute_trade_stats(decisions_df: pd.DataFrame) -> dict:
    trades = decisions_df[decisions_df["Action"].isin(["BUY", "SELL"])].copy()
    n_trades = int(len(trades))

    sells = trades[trades["Action"] == "SELL"].copy()
    if len(sells) < 2:
        win_rate = 0.0
    else:
        sell_equity = sells["Equity"].astype(float).values
        wins = (sell_equity[1:] > sell_equity[:-1]).sum()
        win_rate = float(wins / (len(sell_equity) - 1))

    return {"n_trades": n_trades, "win_rate": win_rate}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--model", choices=["logreg", "rf", "lstm"], required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--top_pct", type=float, default=0.10, help="Top fraction for BUY (e.g., 0.10 = top 10%)")
    parser.add_argument("--sell_pct", type=float, default=0.10, help="Bottom fraction for SELL (e.g., 0.10 = bottom 10%)")
    parser.add_argument("--use_fixed_threshold", action="store_true", help="Use fixed 0.5 threshold instead of top_pct (recommended)")
    parser.add_argument("--commission", type=float, default=0.001, help="Transaction cost per trade as fraction (default: 0.001 = 0.1%%)")
    parser.add_argument("--start_cash", type=float, default=10_000.0)
    parser.add_argument("--trade_frac", type=float, default=0.10, help="Fraction to buy/sell each action")
    parser.add_argument("--analyze_bias", action="store_true", help="Analyze temporal bias in predictions")
    args = parser.parse_args()

    if not (0.0 < args.top_pct < 1.0):
        raise ValueError("--top_pct must be between 0 and 1 (e.g., 0.10)")
    if not (0.0 < args.sell_pct < 1.0):
        raise ValueError("--sell_pct must be between 0 and 1 (e.g., 0.10)")
    if args.top_pct + args.sell_pct >= 1.0:
        raise ValueError("top_pct + sell_pct must be < 1.0 (leave room for HOLD zone).")

    # Load features
    feat_path = DATA_PROCESSED / f"{args.ticker}_features_{args.interval}_{args.start}_to_{args.end}.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features file not found: {feat_path}")
    df = pd.read_csv(feat_path)

    X = df[FEATURE_COLS].values

    # Load trained model bundle
    model_path = RESULTS_MODELS / f"{args.ticker}_{args.model}_{args.interval}_{args.start}_to_{args.end}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    bundle = joblib.load(model_path)
    model = bundle["model"]

    # Predict probabilities
    proba = model.predict_proba(X)[:, 1]

    # Compute thresholds
    buy_thr, sell_thr = decide_thresholds(proba, args.top_pct, args.sell_pct, use_fixed=args.use_fixed_threshold)

    # Backtest
    decisions_df, equity_curve = run_backtest(
        df=df,
        proba=proba,
        buy_thr=buy_thr,
        sell_thr=sell_thr,
        start_cash=args.start_cash,
        trade_frac=args.trade_frac,
        commission=args.commission,
    )

    # Metrics
    returns = equity_curve.pct_change()
    max_dd, _ = compute_drawdown(equity_curve)
    sharpe = compute_sharpe(returns, periods_per_year=252)
    trade_stats = compute_trade_stats(decisions_df)

    start_equity = float(equity_curve.iloc[0]) if len(equity_curve) else float(args.start_cash)
    end_equity = float(equity_curve.iloc[-1]) if len(equity_curve) else float(args.start_cash)
    pnl = end_equity - start_equity
    roi = pnl / start_equity if start_equity != 0 else 0.0

    # Temporal bias analysis
    temporal_analysis = {}
    if args.analyze_bias:
        temporal_analysis = analyze_temporal_bias(decisions_df, proba)

    metrics = {
        "ticker": args.ticker,
        "model": args.model,
        "interval": args.interval,
        "start": args.start,
        "end": args.end,
        "top_pct": args.top_pct,
        "sell_pct": args.sell_pct,
        "buy_threshold_used": round(float(buy_thr), 6),
        "sell_threshold_used": round(float(sell_thr), 6),
        "start_equity": round(start_equity, 2),
        "end_equity": round(end_equity, 2),
        "pnl": round(pnl, 2),
        "roi": round(roi, 6),
        "max_drawdown": round(float(max_dd), 6),
        "sharpe": round(float(sharpe), 6),
        **trade_stats,
        "temporal_analysis": temporal_analysis
    }

    # Save outputs
    prefix = f"{args.ticker}_{args.model}_{args.interval}_{args.start}_to_{args.end}"
    decisions_path = RESULTS_BACKTESTS / f"{prefix}_decisions.csv"
    equity_path = RESULTS_BACKTESTS / f"{prefix}_equity.csv"
    metrics_path = RESULTS_BACKTESTS / f"{prefix}_metrics.json"

    decisions_df.to_csv(decisions_path, index=False)
    equity_curve.to_csv(equity_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Backtest completed for {args.ticker} ({args.model})")
    print(f"BUY threshold (top_pct={args.top_pct}):  {buy_thr:.4f}")
    print(f"SELL threshold (sell_pct={args.sell_pct}): {sell_thr:.4f}")
    
    # Display temporal bias analysis if requested
    if args.analyze_bias and temporal_analysis:
        print(f"\n📊 Temporal Bias Analysis:")
        if 'bias_analysis' in temporal_analysis and temporal_analysis['bias_analysis']:
            bias = temporal_analysis['bias_analysis']
            print(f"Recent sell rate: {bias['recent_sell_rate']:.3f}")
            print(f"Early sell rate: {bias['early_sell_rate']:.3f}")
            print(f"Sell rate increase: {bias['sell_rate_increase']:.3f}")
            print(f"Recent avg probability: {bias['recent_avg_proba']:.3f}")
            print(f"Early avg probability: {bias['early_avg_proba']:.3f}")
            
            if bias['has_temporal_bias']:
                print("⚠️  WARNING: Temporal bias detected! Model shows more sell signals in recent years.")
            else:
                print("✅ No significant temporal bias detected.")
        
        if 'yearly_stats' in temporal_analysis:
            print(f"\nYearly breakdown:")
            for year_stat in temporal_analysis['yearly_stats']:
                print(f"  {year_stat['year']}: Buy={year_stat['buy_rate']:.3f}, Sell={year_stat['sell_rate']:.3f}, AvgProba={year_stat['avg_proba']:.3f}")

    print(f"\nSaved decisions: {decisions_path}")
    print(f"Saved equity: {equity_path}")
    print(f"Saved metrics: {metrics_path}")
    print(
        f"Summary: PnL={metrics['pnl']} | ROI={metrics['roi']} | "
        f"Sharpe={metrics['sharpe']} | MaxDD={metrics['max_drawdown']} | "
        f"Trades={metrics['n_trades']} | WinRate={metrics['win_rate']}"
    )


if __name__ == "__main__":
    main()
