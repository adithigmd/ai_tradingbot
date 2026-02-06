import argparse
import yfinance as yf
import pandas as pd
from src.config import DATA_RAW


def fetch_to_csv(ticker: str, start: str, end: str, interval: str = "1d") -> str:
    df = yf.download(
        ticker,
        start=start,
        end=end,              # end is usually exclusive
        interval=interval,
        auto_adjust=False,
        progress=False
    )

    if df.empty:
        raise ValueError(
            f"No data returned for {ticker}. "
            f"Check ticker/date range or internet access."
        )

    # Reset index so Date becomes a column
    df = df.reset_index()

    # 🔧 FIX: Flatten MultiIndex columns from yfinance if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join([str(x) for x in col if x]).strip()
            for col in df.columns
        ]
    else:
        df.columns = [str(c) for c in df.columns]

    # Standardise column names
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    out_path = DATA_RAW / f"{ticker}_{interval}_{start}_to_{end}.csv"
    df.to_csv(out_path, index=False)
    return str(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start", required=True)     # YYYY-MM-DD
    parser.add_argument("--end", required=True)       # YYYY-MM-DD (exclusive)
    parser.add_argument("--interval", default="1d")
    args = parser.parse_args()

    path = fetch_to_csv(args.ticker, args.start, args.end, args.interval)
    print(f"Saved CSV to: {path}")


if __name__ == "__main__":
    main()
