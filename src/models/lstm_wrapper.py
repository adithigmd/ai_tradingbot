"""
LSTM wrapper for compatibility with sklearn-style predict_proba interface.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


class LSTMProbaWrapper:
    """
    Wrapper to make a Keras LSTM behave like sklearn's predict_proba.
    This lets your existing backtester stay the same.
    """

    def __init__(self, model_path: str, scaler: StandardScaler, seq_len: int):
        self.model_path = model_path
        self.scaler = scaler
        self.seq_len = seq_len

    def _load_model(self):
        # Lazy import/load so joblib load doesn't immediately require TF graph init
        from tensorflow.keras.models import load_model
        return load_model(self.model_path)

    def predict_proba(self, X_2d: np.ndarray) -> np.ndarray:
        """
        Returns shape (N, 2) like sklearn:
          [:,1] = probability of class 1 (up)
        
        Improved handling of insufficient history:
        - For rows with insufficient history, use a simple baseline model
        - This reduces neutral bias in recent predictions
        """
        model = self._load_model()

        Xs = self.scaler.transform(X_2d)
        N = Xs.shape[0]

        # Initialize with baseline predictions instead of neutral 0.5
        # Use simple momentum: if recent return > 0, slightly favor up (0.55), else down (0.45)
        p1 = np.full(N, 0.5, dtype=float)
        
        # Simple baseline for early predictions based on recent momentum
        if N > 0:
            # Use the return_1 feature (first feature) as momentum indicator
            recent_returns = Xs[:, 0]  # Assuming return_1 is first feature
            p1 = np.where(recent_returns > 0, 0.55, 0.45)

        if N < self.seq_len:
            # Not enough data for LSTM sequences, return baseline predictions
            return np.vstack([1 - p1, p1]).T

        # Generate sequences for LSTM prediction
        X_seq = []
        for i in range(self.seq_len - 1, N):
            X_seq.append(Xs[i - self.seq_len + 1 : i + 1])
        X_seq = np.array(X_seq)  # (N-seq_len+1, seq_len, F)

        # Get LSTM predictions
        pred = model.predict(X_seq, verbose=0).reshape(-1)
        
        # Replace predictions from seq_len-1 onwards with LSTM output
        p1[self.seq_len - 1 :] = pred

        return np.vstack([1 - p1, p1]).T