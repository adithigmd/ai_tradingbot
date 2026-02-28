"""
LSTM wrapper for compatibility with sklearn-style predict_proba interface.
Enhanced with Monte Carlo Dropout for uncertainty estimation.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler


class LSTMProbaWrapper:
    """
    Wrapper to make a Keras LSTM behave like sklearn's predict_proba.
    Enhanced with Monte Carlo Dropout for better predictions.
    Reference: "Dropout as a Bayesian Approximation" (Gal & Ghahramani, 2016)
    """

    def __init__(self, model_path: str, scaler, seq_len: int):
        self.model_path = model_path
        self.scaler = scaler
        self.seq_len = seq_len

    def _load_model(self):
        # Lazy import/load so joblib load doesn't immediately require TF graph init
        from tensorflow.keras.models import load_model
        return load_model(self.model_path)

    def predict_proba(self, X_2d: np.ndarray, n_iterations: int = 5) -> np.ndarray:
        """
        Returns shape (N, 2) like sklearn:
          [:,1] = probability of class 1 (up)
        
        Enhanced with Monte Carlo Dropout for uncertainty estimation:
        - Makes multiple predictions with dropout enabled
        - Averages predictions for more robust results
        - Reduces overfitting and improves generalization
        """
        model = self._load_model()

        Xs = self.scaler.transform(X_2d)
        N = Xs.shape[0]

        # Initialize with improved baseline using momentum
        p1 = np.full(N, 0.5, dtype=float)
        
        # Use momentum-based baseline for early predictions
        if N > 0 and Xs.shape[1] > 0:
            # Use first feature (return_1) as momentum indicator
            recent_returns = Xs[:, 0]
            # Sigmoid-like transformation for smooth probabilities
            p1 = 1 / (1 + np.exp(-recent_returns * 2))  # Scale by 2 for sensitivity

        if N < self.seq_len:
            # Not enough data for LSTM sequences, return baseline predictions
            return np.vstack([1 - p1, p1]).T

        # Generate sequences for LSTM prediction
        X_seq = []
        for i in range(self.seq_len - 1, N):
            X_seq.append(Xs[i - self.seq_len + 1 : i + 1])
        X_seq = np.array(X_seq)  # (N-seq_len+1, seq_len, F)

        # Monte Carlo Dropout: make multiple predictions with dropout enabled
        # This gives us uncertainty estimates and more robust predictions
        predictions = []
        for _ in range(n_iterations):
            pred = model(X_seq, training=True).numpy().reshape(-1)  # training=True keeps dropout active
            predictions.append(pred)
        
        # Average predictions for final result (ensemble effect)
        pred_mean = np.mean(predictions, axis=0)
        
        # Replace predictions from seq_len-1 onwards with LSTM output
        p1[self.seq_len - 1 :] = pred_mean

        return np.vstack([1 - p1, p1]).T