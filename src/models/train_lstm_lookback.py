"""
Train LSTM models with multiple lookback windows (seq_len) for comparison.
Saves each model with seq_len in the filename so the dashboard can load all.

Usage:
    python -m src.models.train_lstm_lookback --ticker AAPL --start 2018-01-01 --end 2026-03-01
"""
import argparse
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l1_l2

from src.config import DATA_PROCESSED, RESULTS_MODELS
from src.features.build_features import FEATURE_COLS, TARGET_COL
from src.models.lstm_wrapper import LSTMProbaWrapper


def make_sequences(X, y, seq_len):
    X_seq, y_seq = [], []
    for i in range(seq_len - 1, len(X)):
        X_seq.append(X[i - seq_len + 1: i + 1])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def train_one(ticker, start, end, interval, seq_len, epochs=150):
    feat_path = DATA_PROCESSED / f"{ticker}_features_{interval}_{start}_to_{end}.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features not found: {feat_path}")

    df = pd.read_csv(feat_path)
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(int)

    train_split = int(len(df) * 0.75)
    val_split   = int(len(df) * 0.875)

    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X[:train_split])
    X_val_s   = scaler.transform(X[train_split:val_split])
    X_test_s  = scaler.transform(X[val_split:])

    X_tr, y_tr = make_sequences(X_train_s, y[:train_split],       seq_len)
    X_va, y_va = make_sequences(X_val_s,   y[train_split:val_split], seq_len)
    X_te, y_te = make_sequences(X_test_s,  y[val_split:],          seq_len)

    if len(X_tr) < 50:
        print(f"  seq_len={seq_len}: not enough sequences ({len(X_tr)}), skipping")
        return None

    n_feat = X_tr.shape[-1]
    model = Sequential([
        LSTM(64, return_sequences=True,
             kernel_regularizer=l1_l2(0.0001, 0.001),
             recurrent_dropout=0.1,
             input_shape=(seq_len, n_feat)),
        LayerNormalization(), Dropout(0.3),
        LSTM(32, return_sequences=False,
             kernel_regularizer=l1_l2(0.0001, 0.001),
             recurrent_dropout=0.1),
        LayerNormalization(), Dropout(0.3),
        Dense(16, activation="relu", kernel_regularizer=l1_l2(0.0001, 0.001)),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    class_weight = {
        0: 1.0,
        1: len(y_tr[y_tr == 0]) / max(len(y_tr[y_tr == 1]), 1)
    }

    es = EarlyStopping(monitor="val_loss", patience=15,
                       restore_best_weights=True, verbose=0)
    rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                            patience=7, min_lr=1e-6, verbose=0)

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=32,
        callbacks=[es, rlr],
        class_weight=class_weight,
        verbose=1,
    )

    # Evaluate
    test_proba = model.predict(X_te, verbose=0).reshape(-1)
    test_preds = (test_proba >= 0.5).astype(int)
    auc = roc_auc_score(y_te, test_proba)
    acc = accuracy_score(y_te, test_preds)
    f1  = f1_score(y_te, test_preds, zero_division=0)

    print(f"  seq_len={seq_len:3d} | AUC={auc:.4f} | Acc={acc:.4f} | F1={f1:.4f} "
          f"| train_seq={len(X_tr)} | epochs_run={len(history.history['loss'])}")

    # Save keras model
    keras_path = RESULTS_MODELS / f"{ticker}_lstm_seq{seq_len}_{interval}_{start}_to_{end}.keras"
    model.save(keras_path)

    # Save history
    history_path = RESULTS_MODELS / f"{ticker}_lstm_seq{seq_len}_{interval}_{start}_to_{end}_history.json"
    with open(history_path, "w") as f:
        json.dump({
            "loss":         [float(x) for x in history.history["loss"]],
            "val_loss":     [float(x) for x in history.history["val_loss"]],
            "accuracy":     [float(x) for x in history.history["accuracy"]],
            "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
        }, f, indent=2)

    # Save joblib bundle
    wrapper = LSTMProbaWrapper(model_path=str(keras_path), scaler=scaler, seq_len=seq_len)
    bundle_path = RESULTS_MODELS / f"{ticker}_lstm_seq{seq_len}_{interval}_{start}_to_{end}.joblib"
    joblib.dump({
        "model":        wrapper,
        "feature_cols": FEATURE_COLS,
        "seq_len":      seq_len,
        "auc":          auc,
        "accuracy":     acc,
        "f1":           f1,
        "history_path": str(history_path),
    }, bundle_path)

    return {
        "seq_len":  seq_len,
        "auc":      auc,
        "accuracy": acc,
        "f1":       f1,
        "n_train":  len(X_tr),
        "n_test":   len(X_te),
        "epochs":   len(history.history["loss"]),
        "bundle_path": str(bundle_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker",   required=True)
    parser.add_argument("--start",    required=True)
    parser.add_argument("--end",      required=True)
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--seq_lens", nargs="+", type=int, default=[20, 40, 60],
                        help="List of lookback windows to train (default: 20 40 60)")
    parser.add_argument("--epochs",   type=int, default=150)
    args = parser.parse_args()

    print(f"\nLSTM Lookback Comparison: {args.ticker} | {args.start} to {args.end}")
    print(f"Windows to train: {args.seq_lens}\n")

    results = []
    for seq_len in args.seq_lens:
        print(f"\n{'='*50}")
        print(f"Training seq_len={seq_len}")
        print(f"{'='*50}")
        r = train_one(args.ticker, args.start, args.end, args.interval, seq_len, args.epochs)
        if r:
            results.append(r)

    print(f"\n{'='*50}")
    print("Summary:")
    print(f"{'seq_len':>8} {'AUC':>8} {'Acc':>8} {'F1':>8} {'n_train':>8} {'epochs':>8}")
    for r in results:
        print(f"{r['seq_len']:>8} {r['auc']:>8.4f} {r['accuracy']:>8.4f} "
              f"{r['f1']:>8.4f} {r['n_train']:>8} {r['epochs']:>8}")


if __name__ == "__main__":
    main()
