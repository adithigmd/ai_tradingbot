import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from src.config import DATA_PROCESSED, RESULTS_MODELS
from src.features.build_features import FEATURE_COLS, TARGET_COL


def load_features(ticker: str, start: str, end: str, interval: str) -> pd.DataFrame:
    feat_path = DATA_PROCESSED / f"{ticker}_features_{interval}_{start}_to_{end}.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features file not found: {feat_path}")
    return pd.read_csv(feat_path)


def decide_by_top_pct(proba: np.ndarray, top_pct: float) -> tuple[np.ndarray, float]:
    """
    Predict class 1 for the top (top_pct) fraction of probabilities.
    Returns (preds, threshold_used).
    """
    top_pct = float(top_pct)
    if not (0.0 < top_pct < 1.0):
        raise ValueError("--top_pct must be between 0 and 1 (e.g., 0.10 for top 10%).")

    thr = float(pd.Series(proba).quantile(1.0 - top_pct))
    preds = (proba >= thr).astype(int)
    return preds, thr


def temporal_validation_split(df: pd.DataFrame, n_splits: int = 5) -> list:
    """
    Implement walk-forward temporal validation to avoid future bias.
    Returns list of (train_idx, val_idx) tuples for each split.
    """
    total_len = len(df)
    min_train_size = total_len // (n_splits + 1)  # Ensure enough data for training
    
    splits = []
    for i in range(n_splits):
        # Expanding window: train on increasingly more data
        train_end = min_train_size + (i * min_train_size)
        val_start = train_end
        val_end = min(train_end + min_train_size, total_len)
        
        if val_end <= val_start:
            break
            
        train_idx = list(range(0, train_end))
        val_idx = list(range(val_start, val_end))
        splits.append((train_idx, val_idx))
    
    return splits


def evaluate_temporal_splits(X: np.ndarray, y: np.ndarray, splits: list, top_pct: float, rf_params: dict):
    """
    Evaluate model performance across temporal splits to detect regime changes.
    """
    results = []
    
    for i, (train_idx, val_idx) in enumerate(splits):
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Clone and fit model for this fold
        fold_model = RandomForestClassifier(**rf_params)
        fold_model.fit(X_train_fold, y_train_fold)
        
        # Predict and evaluate
        proba = fold_model.predict_proba(X_val_fold)[:, 1]
        preds, thr = decide_by_top_pct(proba, top_pct)
        
        acc = accuracy_score(y_val_fold, preds)
        f1_pos = f1_score(y_val_fold, preds, average="binary", zero_division=0)
        
        true_pos_rate = float((y_val_fold == 1).mean())
        pred_pos_rate = float((preds == 1).mean())
        
        results.append({
            'fold': i + 1,
            'train_size': len(train_idx),
            'val_size': len(val_idx),
            'accuracy': acc,
            'f1_score': f1_pos,
            'true_pos_rate': true_pos_rate,
            'pred_pos_rate': pred_pos_rate,
            'threshold': thr
        })
        
        print(f"Fold {i+1}: Acc={acc:.3f}, F1={f1_pos:.3f}, True+={true_pos_rate:.3f}, Pred+={pred_pos_rate:.3f}")
    
    return results
    print("\nProbability diagnostics (p_up):")
    print(f"min={proba.min():.4f}  mean={proba.mean():.4f}  max={proba.max():.4f}")
    for q in [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
        print(f"q{int(q*100):02d}={np.quantile(proba, q):.4f}")


def print_proba_diagnostics(proba: np.ndarray):
    print("\nProbability diagnostics (p_up):")
    print(f"min={proba.min():.4f}  mean={proba.mean():.4f}  max={proba.max():.4f}")
    for q in [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
        print(f"q{int(q*100):02d}={np.quantile(proba, q):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--top_pct", type=float, default=0.10, help="Top fraction to label as class 1 (e.g., 0.10)")
    parser.add_argument("--n_estimators", type=int, default=500)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--min_samples_leaf", type=int, default=2)
    parser.add_argument("--top_features", type=int, default=10)
    parser.add_argument("--temporal_validation", action="store_true", help="Use temporal validation splits")
    args = parser.parse_args()

    df = load_features(args.ticker, args.start, args.end, args.interval)

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    print(f"\nDataset info:")
    print(f"Total samples: {len(df)}")
    print(f"Target distribution: {np.bincount(y)} (0={np.mean(y==0):.3f}, 1={np.mean(y==1):.3f})")
    print(f"Date range: {df['timestamp'].iloc[0] if 'timestamp' in df.columns else 'N/A'} to {df['timestamp'].iloc[-1] if 'timestamp' in df.columns else 'N/A'}")

    # Random Forest parameters with better regularization
    rf_params = {
        'n_estimators': args.n_estimators,
        'max_depth': args.max_depth,
        'min_samples_leaf': args.min_samples_leaf,
        'min_samples_split': 5,  # Prevent overfitting
        'max_features': 'sqrt',  # Reduce feature correlation
        'random_state': 42,
        'n_jobs': -1,
        'class_weight': 'balanced_subsample',  # Handle class imbalance
        'bootstrap': True,
        'oob_score': True  # Out-of-bag scoring
    }

    # Temporal validation to detect regime changes
    if args.temporal_validation:
        print("\n==================== Temporal Validation ====================")
        splits = temporal_validation_split(df, n_splits=5)
        temporal_results = evaluate_temporal_splits(X, y, splits, args.top_pct, rf_params)
        
        # Check for performance degradation in recent periods
        recent_performance = [r['f1_score'] for r in temporal_results[-2:]]  # Last 2 folds
        early_performance = [r['f1_score'] for r in temporal_results[:2]]   # First 2 folds
        
        if len(recent_performance) > 0 and len(early_performance) > 0:
            recent_avg = np.mean(recent_performance)
            early_avg = np.mean(early_performance)
            performance_drop = early_avg - recent_avg
            
            print(f"\nPerformance Analysis:")
            print(f"Early periods F1: {early_avg:.3f}")
            print(f"Recent periods F1: {recent_avg:.3f}")
            print(f"Performance drop: {performance_drop:.3f}")
            
            if performance_drop > 0.1:
                print("⚠️  WARNING: Significant performance degradation in recent periods detected!")
                print("   This suggests market regime change or model degradation.")

    # Final model training with improved split
    # Use 70% for training, 15% for validation, 15% for final test
    train_split = int(len(df) * 0.70)
    val_split = int(len(df) * 0.85)
    
    X_train, X_val, X_test = X[:train_split], X[train_split:val_split], X[val_split:]
    y_train, y_val, y_test = y[:train_split], y[train_split:val_split], y[val_split:]

    # Train final model
    model = RandomForestClassifier(**rf_params)
    model.fit(X_train, y_train)

    # Evaluate on validation set first
    val_proba = model.predict_proba(X_val)[:, 1]
    val_preds, val_thr = decide_by_top_pct(val_proba, args.top_pct)
    val_f1 = f1_score(y_val, val_preds, average="binary", zero_division=0)
    
    # Final evaluation on test set
    test_proba = model.predict_proba(X_test)[:, 1]
    test_preds, test_thr = decide_by_top_pct(test_proba, args.top_pct)

    acc = accuracy_score(y_test, test_preds)
    f1_pos = f1_score(y_test, test_preds, average="binary", zero_division=0)
    f1_macro = f1_score(y_test, test_preds, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, test_preds, average="weighted", zero_division=0)

    pos_rate = float((test_preds == 1).mean())
    true_pos_rate = float((y_test == 1).mean())
    cm = confusion_matrix(y_test, test_preds)

    importances = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    out_path = RESULTS_MODELS / f"{args.ticker}_rf_{args.interval}_{args.start}_to_{args.end}.joblib"
    joblib.dump(
        {
            "model": model, 
            "decision_rule": "top_pct", 
            "top_pct": args.top_pct, 
            "threshold": test_thr, 
            "feature_cols": FEATURE_COLS,
            "validation_f1": val_f1,
            "test_f1": f1_pos,
            "oob_score": model.oob_score_ if hasattr(model, 'oob_score_') else None
        },
        out_path
    )

    print("\n==================== Final Random Forest Results ====================")
    print(f"Ticker: {args.ticker} | Interval: {args.interval}")
    print(f"Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")
    print(f"Decision rule: top_pct={args.top_pct:.2f} => threshold={test_thr:.4f}")
    print(f"Validation F1: {val_f1:.4f} | Test F1: {f1_pos:.4f}")
    if hasattr(model, 'oob_score_'):
        print(f"Out-of-bag score: {model.oob_score_:.4f}")
    print(f"Saved model: {out_path}")

    print_proba_diagnostics(test_proba)

    print("\nTest Set Metrics:")
    print(f"Accuracy:      {acc:.4f}")
    print(f"F1 (class 1):  {f1_pos:.4f}")
    print(f"F1 (macro):    {f1_macro:.4f}")
    print(f"F1 (weighted): {f1_weighted:.4f}")
    print(f"Predicted 1 rate: {pos_rate:.3f} | True 1 rate: {true_pos_rate:.3f}")

    print("\nConfusion Matrix [[TN FP],[FN TP]]:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, test_preds, digits=2, zero_division=0))

    print("\nTop Feature Importances:")
    print(importances.head(args.top_features).to_string(index=False))


if __name__ == "__main__":
    main()
