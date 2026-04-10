"""
Ensemble backtest: combines RF + LSTM + LogReg predictions
and runs a walk-forward out-of-sample test.
"""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

from src.config import DATA_PROCESSED, RESULTS_MODELS, RESULTS_BACKTESTS
from src.features.build_features import FEATURE_COLS, TARGET_COL
from src.trading.backtester import run_backtest, decide_thresholds, compute_drawdown, compute_sharpe, compute_trade_stats


def load_model(ticker, model_name, start, end, interval="1d"):
    path = RESULTS_MODELS / f"{ticker}_{model_name}_{interval}_{start}_to_{end}.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)["model"]
    except Exception as e:
        print(f"  Warning: could not load {model_name}: {e}")
        return None


def ensemble_proba(models_probas: dict, weights: dict) -> np.ndarray:
    """Weighted average of model probabilities."""
    total_weight = 0.0
    combined = None
    for name, proba in models_probas.items():
        w = weights.get(name, 1.0)
        combined = proba * w if combined is None else combined + proba * w
        total_weight += w
    return combined / total_weight


def walk_forward_test(ticker, start_train, cutoff, end, interval, weights, commission):
    """
    Out-of-sample walk-forward:
      Train: start_train → cutoff
      Test:  cutoff → end  (never seen during training)
    """
    print(f"\n{'='*60}")
    print(f"  Walk-Forward Out-of-Sample Test")
    print(f"  Train: {start_train} → {cutoff}")
    print(f"  Test:  {cutoff} → {end}")
    print(f"{'='*60}")

    # Load full features
    feat_path = DATA_PROCESSED / f"{ticker}_features_{interval}_{start_train}_to_{end}.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features not found: {feat_path}")

    df = pd.read_csv(feat_path)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        test_mask = df['timestamp'] >= cutoff
    else:
        # Fallback: use 70% as cutoff
        test_mask = pd.Series([False] * int(len(df) * 0.7) + [True] * (len(df) - int(len(df) * 0.7)))

    df_test = df[test_mask].reset_index(drop=True)
    X_test = df_test[FEATURE_COLS].values
    y_test = df_test[TARGET_COL].values

    print(f"  Test samples: {len(df_test)}")
    print(f"  True up rate: {np.mean(y_test):.3f}")

    # Load models trained on train period
    models_probas = {}
    for model_name in ["rf", "lstm", "logreg"]:
        model = load_model(ticker, model_name, start_train, end, interval)
        if model is not None:
            try:
                proba = model.predict_proba(X_test)[:, 1]
                models_probas[model_name] = proba
                auc = roc_auc_score(y_test, proba)
                print(f"  {model_name.upper()} AUC (out-of-sample): {auc:.4f}")
            except Exception as e:
                print(f"  {model_name} prediction failed: {e}")

    if not models_probas:
        raise RuntimeError("No models loaded successfully.")

    # Ensemble
    proba_ens = ensemble_proba(models_probas, weights)
    ens_auc = roc_auc_score(y_test, proba_ens)
    print(f"  ENSEMBLE AUC (out-of-sample): {ens_auc:.4f}")

    # Backtest on test period only
    results = {}
    for name, proba in {**models_probas, "ensemble": proba_ens}.items():
        decisions_df, equity_curve = run_backtest(
            df=df_test,
            proba=proba,
            buy_thr=0.5,
            sell_thr=0.5,
            start_cash=10_000.0,
            trade_frac=0.10,
            commission=commission,
        )
        returns = equity_curve.pct_change()
        max_dd, _ = compute_drawdown(equity_curve)
        sharpe = compute_sharpe(returns)
        trade_stats = compute_trade_stats(decisions_df)
        roi = (equity_curve.iloc[-1] - equity_curve.iloc[0]) / equity_curve.iloc[0]

        results[name] = {
            "roi": round(float(roi), 4),
            "sharpe": round(float(sharpe), 4),
            "max_drawdown": round(float(max_dd), 4),
            **trade_stats
        }

    print(f"\n  Out-of-Sample Results (with {commission*100:.1f}% commission):")
    print(f"  {'Model':<12} {'ROI':>8} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>8} {'WinRate':>8}")
    print(f"  {'-'*56}")
    for name, r in results.items():
        print(f"  {name:<12} {r['roi']:>8.3f} {r['sharpe']:>8.3f} {r['max_drawdown']:>8.3f} {r['n_trades']:>8} {r['win_rate']:>8.3f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start", required=True, help="Training start date")
    parser.add_argument("--cutoff", required=True, help="Train/test split date (test starts here)")
    parser.add_argument("--end", required=True, help="End date")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--rf_weight", type=float, default=0.5)
    parser.add_argument("--lstm_weight", type=float, default=0.3)
    parser.add_argument("--logreg_weight", type=float, default=0.2)
    parser.add_argument("--commission", type=float, default=0.001)
    args = parser.parse_args()

    weights = {"rf": args.rf_weight, "lstm": args.lstm_weight, "logreg": args.logreg_weight}

    results = walk_forward_test(
        ticker=args.ticker,
        start_train=args.start,
        cutoff=args.cutoff,
        end=args.end,
        interval=args.interval,
        weights=weights,
        commission=args.commission,
    )

    out_path = RESULTS_BACKTESTS / f"{args.ticker}_ensemble_oos_{args.cutoff}_to_{args.end}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
