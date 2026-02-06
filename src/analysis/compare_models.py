import argparse
import json
from pathlib import Path

import pandas as pd

BACKTEST_DIR = Path("data/results/backtests")


def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--interval", default="1d")
    p.add_argument("--models", nargs="+", default=["logreg", "rf", "lstm"])
    args = p.parse_args()

    rows = []
    for m in args.models:
        prefix = f"{args.ticker}_{m}_{args.interval}_{args.start}_to_{args.end}"
        metrics_path = BACKTEST_DIR / f"{prefix}_metrics.json"
        if not metrics_path.exists():
            print(f"Missing: {metrics_path}")
            continue

        metrics = load_metrics(metrics_path)
        rows.append(metrics)

    if not rows:
        raise SystemExit("No metrics found. Run backtests first.")

    df = pd.DataFrame(rows)

    # Cleaner ordering
    cols = [
        "ticker", "model", "top_pct", "sell_pct",
        "pnl", "roi", "sharpe", "max_drawdown",
        "n_trades", "win_rate",
        "buy_threshold_used", "sell_threshold_used",
    ]
    df = df[[c for c in cols if c in df.columns]]

    df = df.sort_values(["model"]).reset_index(drop=True)
    out_path = BACKTEST_DIR / f"{args.ticker}_{args.interval}_{args.start}_to_{args.end}_MODEL_COMPARISON.csv"
    df.to_csv(out_path, index=False)

    print("\nModel Comparison Table:")
    print(df.to_string(index=False))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
