import argparse
import pandas as pd
from src.config import DATA_RAW, DATA_PROCESSED

FEATURE_COLS = [
    # Returns (price momentum)
    "return_1", "return_5", "return_10",
    # Volatility
    "vol_10", "vol_20", "vol_regime",
    # Trend signals (ratios, not raw prices — less correlated)
    "ma_ratio_10_50", "ma_ratio_20_50", "price_vs_ma20",
    # RSI signals
    "rsi_14", "rsi_oversold", "rsi_overbought",
    # MACD histogram (more informative than raw macd + signal separately)
    "macd_hist",
    # Bollinger Band position (where price sits within the band)
    "bb_position", "bb_width",
    # Volume signals
    "volume_ratio", "price_volume_trend",
    # Momentum
    "momentum_5", "momentum_10",
    # High-low range (intraday volatility signal)
    "hl_range",
    # Regime features
    "trend_regime", "vol_regime_annual", "realised_vol",
]
TARGET_COL = "target_up"

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    return macd, macd_signal

def compute_bollinger_bands(close: pd.Series, period: int = 20, std_dev: int = 2) -> tuple:
    ma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = ma + (std * std_dev)
    lower = ma - (std * std_dev)
    width = (upper - lower) / ma
    return upper, lower, width

def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    return df

def _pick_price_column(df: pd.DataFrame, base_name: str) -> str:
    cols = list(df.columns)
    if "close" in cols:
        return "close"
    close_like = [c for c in cols if c.startswith("close")]
    if len(close_like) == 1:
        return close_like[0]
    if len(close_like) > 1:
        ticker_key = base_name.lower().replace("-", "_")
        for c in close_like:
            if c == f"close_{ticker_key}":
                return c
        return close_like[0]
    if "adj_close" in cols:
        return "adj_close"
    adj_like = [c for c in cols if c.startswith("adj_close")]
    if len(adj_like) == 1:
        return adj_like[0]
    if len(adj_like) > 1:
        ticker_key = base_name.lower().replace("-", "_")
        for c in adj_like:
            if c == f"adj_close_{ticker_key}":
                return c
        return adj_like[0]
    raise KeyError(f"Could not find a close/adj_close column. Available: {cols}")

def _coerce_numeric_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    price_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in price_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def build_features(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    df = _standardise_columns(df)
    df = _coerce_numeric_prices(df)

    price_col = _pick_price_column(df, ticker)

    # 🔹 Force numeric and drop bad rows
    df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
    df = df.dropna(subset=[price_col]).copy()
    df["close"] = df[price_col]

    # Returns
    df["return_1"] = df["close"].pct_change(fill_method=None)
    df["return_5"] = df["close"].pct_change(5, fill_method=None)
    df["return_10"] = df["close"].pct_change(10, fill_method=None)

    # Moving averages (raw — used for ratios below)
    ma_10 = df["close"].rolling(10).mean()
    ma_20 = df["close"].rolling(20).mean()
    ma_50 = df["close"].rolling(50).mean()
    df["ma_20"] = ma_20
    df["ma_50"] = ma_50

    # MA ratios — capture trend direction without price-level bias
    df["ma_ratio_10_50"] = ma_10 / ma_50          
    df["ma_ratio_20_50"] = ma_20 / ma_50
    df["price_vs_ma20"]  = df["close"] / ma_20   

    # Volatility
    df["vol_10"] = df["return_1"].rolling(10).std()
    df["vol_20"] = df["return_1"].rolling(20).std()
    df["vol_regime"] = (df["vol_10"] > df["vol_20"]).astype(int)  

    # RSI
    df["rsi_14"]      = compute_rsi(df["close"], 14)
    df["rsi_oversold"]  = (df["rsi_14"] < 30).astype(int)
    df["rsi_overbought"] = (df["rsi_14"] > 70).astype(int)

    # MACD histogram 
    macd_line, macd_sig = compute_macd(df["close"])
    df["macd_hist"] = macd_line - macd_sig

    # Bollinger Bands
    bb_upper, bb_lower, bb_width = compute_bollinger_bands(df["close"])
    df["bb_upper"] = bb_upper
    df["bb_lower"] = bb_lower
    df["bb_width"] = bb_width
    df["bb_position"] = (df["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)  # 0=at lower, 1=at upper

    # Volume signals
    if "volume" in df.columns:
        df["volume_ratio"]       = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
        df["price_volume_trend"] = df["return_1"] * df["volume_ratio"]
    else:
        df["volume_ratio"]       = 0.0
        df["price_volume_trend"] = 0.0

    # Momentum (normalised by price to remove scale dependency)
    df["momentum_5"]  = (df["close"] - df["close"].shift(5))  / (df["close"].shift(5)  + 1e-9)
    df["momentum_10"] = (df["close"] - df["close"].shift(10)) / (df["close"].shift(10) + 1e-9)

    # High-low range as fraction of close (intraday volatility)
    if "high" in df.columns and "low" in df.columns:
        df["hl_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)
    else:
        df["hl_range"] = 0.0

    # --- Regime features ---
    # Trend regime: price above 200-day MA = bullish
    ma_200 = df["close"].rolling(200).mean()
    df["trend_regime"] = (df["close"] > ma_200).astype(int)

    # Volatility regime: current vol above its 1-year average
    vol_annual_avg = df["vol_20"].rolling(252).mean()
    df["vol_regime_annual"] = (df["vol_20"] > vol_annual_avg).astype(int)

    # Realised vol: 30-day annualised volatility
    df["realised_vol"] = df["return_1"].rolling(30).std() * (252 ** 0.5)

    # Target: next-day direction (default) or 5-day forward (smoother)
    df[TARGET_COL] = (df["close"].shift(-1) > df["close"]).astype(int)

    # Remove last row (no target)
    df = df[:-1].copy()

    # Drop NaNs
    df = df.dropna().reset_index(drop=True)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--interval", default="1d")
    args = parser.parse_args()

    raw_path = DATA_RAW / f"{args.ticker}_{args.interval}_{args.start}_to_{args.end}.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found: {raw_path}")

    df = pd.read_csv(raw_path)

    df = _standardise_columns(df)
    df = _coerce_numeric_prices(df)
    price_col = _pick_price_column(df, args.ticker)
    df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
    df = df.dropna(subset=[price_col]).reset_index(drop=True)
    df["close"] = df[price_col]

    print("After coercion, first rows:")
    print(df.head())
    print(df.dtypes)

    out = build_features(df, args.ticker)

    out_path = DATA_PROCESSED / f"{args.ticker}_features_{args.interval}_{args.start}_to_{args.end}.csv"
    out.to_csv(out_path, index=False)

    print(f"Saved features to: {out_path}")
    print(f"Rows: {len(out)}")
    print(f"Feature columns: {FEATURE_COLS}")

if __name__ == "__main__":
    main()
    