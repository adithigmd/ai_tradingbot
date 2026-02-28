import argparse
import pandas as pd

from src.config import DATA_RAW, DATA_PROCESSED

FEATURE_COLS = [
    "return_1", "return_5", "return_10",
    "ma_10", "ma_20", "ma_50", 
    "vol_10", "vol_20",
    "rsi_14", "macd", "macd_signal",
    "bb_upper", "bb_lower", "bb_width",
    "momentum_5", "momentum_10"
]
TARGET_COL = "target_up"


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
    """Compute MACD and signal line"""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    return macd, macd_signal


def compute_bollinger_bands(close: pd.Series, period: int = 20, std_dev: int = 2) -> tuple:
    """Compute Bollinger Bands"""
    ma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = ma + (std * std_dev)
    lower = ma - (std * std_dev)
    width = (upper - lower) / ma  # Normalized width
    return upper, lower, width


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]

    # yfinance reset_index usually creates "date"
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename(columns={"date": "timestamp"})

    return df


def _pick_price_column(df: pd.DataFrame, base_name: str) -> str:
    """
    Choose the correct price column.
    Handles cases like:
      - close
      - close_aapl / close_googl / close_btc-usd
      - adj_close / adj_close_aapl, etc.
    Preference order: close -> adj_close.
    """
    cols = list(df.columns)

    # Direct matches first
    if "close" in cols:
        return "close"

    # Ticker-suffixed close columns (e.g., close_aapl)
    close_like = [c for c in cols if c.startswith("close")]
    if len(close_like) == 1:
        return close_like[0]
    if len(close_like) > 1:
        # prefer close_<ticker> if present
        ticker_key = base_name.lower().replace("-", "_")
        for c in close_like:
            if c == f"close_{ticker_key}":
                return c
        # otherwise just take the first
        return close_like[0]

    # Fallback to adjusted close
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

    raise KeyError(
        "Could not find a close/adj_close column. "
        f"Available columns: {cols}"
    )


def build_features(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    df = _standardise_columns(df)

    price_col = _pick_price_column(df, ticker)

    # Make a consistent 'close' column for downstream code
    df["close"] = df[price_col]

    # Returns at multiple timeframes
    df["return_1"] = df["close"].pct_change()
    df["return_5"] = df["close"].pct_change(5)
    df["return_10"] = df["close"].pct_change(10)
    
    # Moving averages
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_20"] = df["close"].rolling(20).mean()
    df["ma_50"] = df["close"].rolling(50).mean()
    
    # Volatility at multiple timeframes
    df["vol_10"] = df["return_1"].rolling(10).std()
    df["vol_20"] = df["return_1"].rolling(20).std()
    
    # RSI
    df["rsi_14"] = compute_rsi(df["close"], 14)
    
    # MACD
    df["macd"], df["macd_signal"] = compute_macd(df["close"])
    
    # Bollinger Bands
    df["bb_upper"], df["bb_lower"], df["bb_width"] = compute_bollinger_bands(df["close"])
    
    # Momentum indicators
    df["momentum_5"] = df["close"] - df["close"].shift(5)
    df["momentum_10"] = df["close"] - df["close"].shift(10)

    # Fix critical forward-looking data leakage: use shift(1) to predict next day based on current features
    # Target: will tomorrow's close be higher than today's close?
    df[TARGET_COL] = (df["close"].shift(-1) > df["close"]).astype(int)
    
    # Remove the last row which has NaN target due to shift(-1)
    df = df[:-1].copy()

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
    out = build_features(df, args.ticker)

    out_path = DATA_PROCESSED / f"{args.ticker}_features_{args.interval}_{args.start}_to_{args.end}.csv"
    out.to_csv(out_path, index=False)

    print(f"Saved features to: {out_path}")
    print(f"Rows: {len(out)}")
    print(f"Feature columns: {FEATURE_COLS}")


if __name__ == "__main__":
    main()
