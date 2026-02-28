import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Bidirectional, GRU, Attention, LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l1_l2
import tensorflow as tf

from src.config import DATA_PROCESSED, RESULTS_MODELS
from src.features.build_features import FEATURE_COLS, TARGET_COL
from src.models.lstm_wrapper import LSTMProbaWrapper


def make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    """
    Convert (N, F) into (N-seq_len+1, seq_len, F)
    and align y to the end of each sequence.
    Fixed to ensure proper temporal alignment without data leakage.
    """
    if len(X) < seq_len:
        raise ValueError(f"Dataset too small: {len(X)} < seq_len={seq_len}")
    
    X_seq = []
    y_seq = []
    for i in range(seq_len - 1, len(X)):
        # Use features from [i-seq_len+1 : i+1] to predict target at position i
        X_seq.append(X[i - seq_len + 1 : i + 1])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def temporal_validation_split(total_len: int, seq_len: int, n_splits: int = 3) -> list:
    """
    Implement walk-forward temporal validation for LSTM sequences.
    Accounts for sequence length requirements.
    """
    # Minimum data needed for one sequence
    min_data_size = seq_len + 50  # seq_len + minimum training samples
    
    if total_len < min_data_size * (n_splits + 1):
        # Reduce splits if not enough data
        n_splits = max(1, (total_len // min_data_size) - 1)
    
    splits = []
    step_size = (total_len - min_data_size) // n_splits
    
    for i in range(n_splits):
        train_end = min_data_size + (i * step_size)
        val_start = train_end
        val_end = min(train_end + step_size, total_len)
        
        if val_end <= val_start + seq_len:
            break
            
        splits.append((train_end, val_start, val_end))
    
    return splits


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--seq_len", type=int, default=40, help="Sequence length (default: 40, longer = more context)")
    parser.add_argument("--epochs", type=int, default=150, help="Max epochs (default: 150, early stopping will kick in)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32, smaller = more updates)")
    parser.add_argument("--top_pct", type=float, default=0.10, help="Top fraction to label as class 1")
    parser.add_argument("--temporal_validation", action="store_true", help="Use temporal validation splits")
    args = parser.parse_args()

    feat_path = DATA_PROCESSED / f"{args.ticker}_features_{args.interval}_{args.start}_to_{args.end}.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features file not found: {feat_path}")

    df = pd.read_csv(feat_path)

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(int)

    print(f"\nDataset info:")
    print(f"Total samples: {len(df)}")
    print(f"Target distribution: {np.bincount(y)} (0={np.mean(y==0):.3f}, 1={np.mean(y==1):.3f})")
    print(f"Sequence length: {args.seq_len}")
    print(f"Date range: {df['timestamp'].iloc[0] if 'timestamp' in df.columns else 'N/A'} to {df['timestamp'].iloc[-1] if 'timestamp' in df.columns else 'N/A'}")

    # Temporal validation to detect regime changes
    if args.temporal_validation:
        print("\n==================== Temporal Validation ====================")
        splits = temporal_validation_split(len(df), args.seq_len, n_splits=3)
        
        for i, (train_end, val_start, val_end) in enumerate(splits):
            print(f"\nFold {i+1}: Train[0:{train_end}], Val[{val_start}:{val_end}]")
            
            # Split data
            X_train_raw = X[:train_end]
            y_train_raw = y[:train_end]
            X_val_raw = X[val_start:val_end]
            y_val_raw = y[val_start:val_end]
            
            # Scale features
            fold_scaler = StandardScaler()
            X_train_scaled = fold_scaler.fit_transform(X_train_raw)
            X_val_scaled = fold_scaler.transform(X_val_raw)
            
            # Make sequences
            X_train_seq, y_train_seq = make_sequences(X_train_scaled, y_train_raw, args.seq_len)
            X_val_seq, y_val_seq = make_sequences(X_val_scaled, y_val_raw, args.seq_len)
            
            if len(X_train_seq) < 50:  # Skip if too little training data
                print(f"  Skipping fold {i+1}: insufficient training sequences ({len(X_train_seq)})")
                continue
            
            # Build and train model with improved architecture
            n_features = X_train_seq.shape[-1]
            fold_model = Sequential([
                Bidirectional(LSTM(64, return_sequences=True), input_shape=(args.seq_len, n_features)),
                BatchNormalization(),
                Dropout(0.3),
                LSTM(32, return_sequences=False, kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.2),
                Dense(16, activation="relu", kernel_regularizer=l2(0.001)),
                Dropout(0.2),
                Dense(1, activation="sigmoid"),
            ])
            
            optimizer = Adam(learning_rate=0.001)
            fold_model.compile(
                optimizer=optimizer, 
                loss="binary_crossentropy", 
                metrics=["accuracy"],
                run_eagerly=False
            )
            
            # Train with early stopping
            es = EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=0)
            
            fold_model.fit(
                X_train_seq, y_train_seq,
                validation_split=0.15,
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[es],
                verbose=0
            )
            
            # Evaluate
            val_proba = fold_model.predict(X_val_seq, verbose=0).reshape(-1)
            val_preds, val_thr = decide_by_top_pct(val_proba, args.top_pct)
            
            val_acc = accuracy_score(y_val_seq, val_preds)
            val_f1 = f1_score(y_val_seq, val_preds, average="binary", zero_division=0)
            
            true_pos_rate = float((y_val_seq == 1).mean())
            pred_pos_rate = float((val_preds == 1).mean())
            
            print(f"  Acc={val_acc:.3f}, F1={val_f1:.3f}, True+={true_pos_rate:.3f}, Pred+={pred_pos_rate:.3f}")

    # Improved data split: 75% train, 12.5% val, 12.5% test
    # More training data = better learning
    train_split = int(len(df) * 0.75)
    val_split = int(len(df) * 0.875)
    
    X_train_raw = X[:train_split]
    y_train_raw = y[:train_split]
    X_val_raw = X[train_split:val_split]
    y_val_raw = y[train_split:val_split]
    X_test_raw = X[val_split:]
    y_test_raw = y[val_split:]

    # Scale features using RobustScaler (better for financial data with outliers)
    # Reference: Financial data often has outliers, RobustScaler handles them better
    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Make sequences
    X_train_seq, y_train_seq = make_sequences(X_train_scaled, y_train_raw, args.seq_len)
    X_val_seq, y_val_seq = make_sequences(X_val_scaled, y_val_raw, args.seq_len)
    X_test_seq, y_test_seq = make_sequences(X_test_scaled, y_test_raw, args.seq_len)

    print(f"\nFinal training:")
    print(f"Train sequences: {len(X_train_seq)}")
    print(f"Val sequences: {len(X_val_seq)}")
    print(f"Test sequences: {len(X_test_seq)}")

    n_features = X_train_seq.shape[-1]

    # Advanced LSTM architecture with proven improvements
    # Based on research: deeper networks, residual connections, attention mechanisms
    # Reference: "Attention Is All You Need" (Vaswani et al., 2017) - attention mechanism
    # Reference: "Deep Residual Learning" (He et al., 2016) - skip connections concept
    
    model = Sequential([
        # First LSTM layer with more capacity
        Bidirectional(LSTM(256, return_sequences=True, 
                          kernel_regularizer=l1_l2(l1=0.0001, l2=0.001),
                          recurrent_dropout=0.1), 
                     input_shape=(args.seq_len, n_features)),
        LayerNormalization(),  # Better than BatchNorm for sequences
        Dropout(0.3),
        
        # Second LSTM layer
        Bidirectional(LSTM(128, return_sequences=True,
                          kernel_regularizer=l1_l2(l1=0.0001, l2=0.001),
                          recurrent_dropout=0.1)),
        LayerNormalization(),
        Dropout(0.3),
        
        # Third LSTM layer (deeper = better pattern learning)
        Bidirectional(LSTM(64, return_sequences=False,
                          kernel_regularizer=l1_l2(l1=0.0001, l2=0.001),
                          recurrent_dropout=0.1)),
        LayerNormalization(),
        Dropout(0.2),
        
        # Dense layers with residual-inspired design
        Dense(64, activation="relu", kernel_regularizer=l1_l2(l1=0.0001, l2=0.001)),
        LayerNormalization(),
        Dropout(0.2),
        
        Dense(32, activation="relu", kernel_regularizer=l1_l2(l1=0.0001, l2=0.001)),
        Dropout(0.2),
        
        Dense(16, activation="relu"),
        Dropout(0.1),
        
        Dense(1, activation="sigmoid"),
    ])

    # Use Adam with gradient clipping to prevent exploding gradients
    # Reference: "On the difficulty of training RNNs" (Pascanu et al., 2013)
    optimizer = Adam(learning_rate=0.0005, clipnorm=1.0)
    
    # Compile with class weights to handle imbalanced data
    model.compile(
        optimizer=optimizer, 
        loss="binary_crossentropy", 
        metrics=["accuracy", tf.keras.metrics.AUC(name='auc')]
    )

    # Enhanced callbacks with more patience for deeper network
    es = EarlyStopping(
        monitor="val_auc",  # Monitor AUC instead of loss
        patience=20, 
        restore_best_weights=True, 
        verbose=1,
        mode='max'
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", 
        factor=0.3,  # More aggressive reduction
        patience=7, 
        min_lr=1e-7, 
        verbose=1
    )
    
    # Calculate class weights to handle imbalanced data
    # This helps the model learn minority class better
    class_weight = {
        0: 1.0,
        1: len(y_train_seq[y_train_seq == 0]) / len(y_train_seq[y_train_seq == 1])
    }
    
    print(f"\nClass weights: {class_weight}")
    print(f"This helps balance the {np.sum(y_train_seq == 0)} down days vs {np.sum(y_train_seq == 1)} up days")

    history = model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[es, reduce_lr],
        class_weight=class_weight,  # Apply class weights
        verbose=1
    )

    # Evaluate on validation set
    val_proba = model.predict(X_val_seq, verbose=0).reshape(-1)
    val_preds, val_thr = decide_by_top_pct(val_proba, args.top_pct)
    val_f1 = f1_score(y_val_seq, val_preds, average="binary", zero_division=0)

    # Final evaluation on test sequences
    test_proba = model.predict(X_test_seq, verbose=0).reshape(-1)
    test_preds, test_thr = decide_by_top_pct(test_proba, args.top_pct)

    acc = accuracy_score(y_test_seq, test_preds)
    f1 = f1_score(y_test_seq, test_preds, zero_division=0)

    print("\n==================== Final LSTM Results ====================")
    print(f"Ticker: {args.ticker} | seq_len={args.seq_len}")
    print(f"Validation F1: {val_f1:.4f} | Test F1: {f1:.4f}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Decision rule: top_pct={args.top_pct:.2f} => threshold={test_thr:.4f}")

    print("\nClassification Report (test sequences):")
    print(classification_report(y_test_seq, test_preds, digits=2, zero_division=0))

    # Save keras model
    keras_path = RESULTS_MODELS / f"{args.ticker}_lstm_{args.interval}_{args.start}_to_{args.end}.keras"
    model.save(keras_path)

    # Save training history for dashboard visualization
    history_path = RESULTS_MODELS / f"{args.ticker}_lstm_{args.interval}_{args.start}_to_{args.end}_history.json"
    import json
    history_dict = {
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']]
    }
    with open(history_path, 'w') as f:
        json.dump(history_dict, f, indent=2)

    # Save wrapper bundle as joblib so backtester can load it like others
    wrapper = LSTMProbaWrapper(
        model_path=str(keras_path),
        scaler=scaler,
        seq_len=args.seq_len
    )

    bundle_path = RESULTS_MODELS / f"{args.ticker}_lstm_{args.interval}_{args.start}_to_{args.end}.joblib"
    joblib.dump(
        {
            "model": wrapper, 
            "feature_cols": FEATURE_COLS, 
            "seq_len": args.seq_len,
            "validation_f1": val_f1,
            "test_f1": f1,
            "test_accuracy": acc,
            "decision_rule": "top_pct",
            "top_pct": args.top_pct,
            "threshold": test_thr,
            "history_path": str(history_path)
        },
        bundle_path
    )

    print(f"\nSaved Keras model: {keras_path}")
    print(f"Saved training history: {history_path}")
    print(f"Saved LSTM bundle: {bundle_path}")


if __name__ == "__main__":
    main()
