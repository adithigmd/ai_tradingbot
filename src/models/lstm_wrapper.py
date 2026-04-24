
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler


class LSTMProbaWrapper:


    def __init__(self, model_path: str, scaler, seq_len: int):
        self.model_path = model_path
        self.scaler = scaler
        self.seq_len = seq_len

    def _load_model(self):
        from tensorflow.keras.models import load_model
        return load_model(self.model_path)

    def predict_proba(self, X_2d: np.ndarray, n_iterations: int = 5) -> np.ndarray:

        model = self._load_model()

        Xs = self.scaler.transform(X_2d)
        N = Xs.shape[0]

        p1 = np.full(N, 0.5, dtype=float)
        
        # Use momentum-based baseline for early predictions
        if N > 0 and Xs.shape[1] > 0:
            recent_returns = Xs[:, 0]
            p1 = 1 / (1 + np.exp(-recent_returns * 2))  

        if N < self.seq_len:
           
            return np.vstack([1 - p1, p1]).T

      
        X_seq = []
        for i in range(self.seq_len - 1, N):
            X_seq.append(Xs[i - self.seq_len + 1 : i + 1])
        X_seq = np.array(X_seq) 

        # Monte Carlo Dropout

        predictions = []
        for _ in range(n_iterations):
            pred = model(X_seq, training=True).numpy().reshape(-1)  # training=True keeps dropout active
            predictions.append(pred)
        
        # Average predictions 
        pred_mean = np.mean(predictions, axis=0)
        p1[self.seq_len - 1 :] = pred_mean

        return np.vstack([1 - p1, p1]).T