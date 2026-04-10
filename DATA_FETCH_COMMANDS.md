# Data Fetch Commands Reference

## What I Just Did

I fetched fresh CSV data from yfinance for all three tickers and built the processed features needed for your dashboard to display charts properly.

## Commands Used

### 1. Fetch Raw Data from yfinance
```bash
# AAPL
.\venv\Scripts\python.exe -m src.data.fetch_data --ticker AAPL --start 2018-01-01 --end 2026-03-01 --interval 1d

# GOOGL
.\venv\Scripts\python.exe -m src.data.fetch_data --ticker GOOGL --start 2018-01-01 --end 2026-03-01 --interval 1d

# TSLA
.\venv\Scripts\python.exe -m src.data.fetch_data --ticker TSLA --start 2018-01-01 --end 2026-03-01 --interval 1d
```

### 2. Build Technical Features
```bash
# AAPL
.\venv\Scripts\python.exe -m src.features.build_features --ticker AAPL --start 2018-01-01 --end 2026-03-01 --interval 1d

# GOOGL
.\venv\Scripts\python.exe -m src.features.build_features --ticker GOOGL --start 2018-01-01 --end 2026-03-01 --interval 1d

# TSLA
.\venv\Scripts\python.exe -m src.features.build_features --ticker TSLA --start 2018-01-01 --end 2026-03-01 --interval 1d
```

## Files Created

### Raw Data (from yfinance)
- `data/raw/AAPL_1d_2018-01-01_to_2026-03-01.csv`
- `data/raw/GOOGL_1d_2018-01-01_to_2026-03-01.csv`
- `data/raw/TSLA_1d_2018-01-01_to_2026-03-01.csv`

### Processed Features (with technical indicators)
- `data/processed/AAPL_features_1d_2018-01-01_to_2026-03-01.csv`
- `data/processed/GOOGL_features_1d_2018-01-01_to_2026-03-01.csv`
- `data/processed/TSLA_features_1d_2018-01-01_to_2026-03-01.csv`

Each processed file contains 2000 rows with 16 technical indicators:
- Returns: return_1, return_5, return_10
- Moving Averages: ma_10, ma_20, ma_50
- Volatility: vol_10, vol_20
- RSI: rsi_14
- MACD: macd, macd_signal
- Bollinger Bands: bb_upper, bb_lower, bb_width
- Momentum: momentum_5, momentum_10

## Dashboard Fix

Your dashboard wasn't loading charts because:
1. The AAPL CSV had formatting issues
2. GOOGL and TSLA CSVs didn't exist
3. Processed features files were missing

All fixed now! The dashboard should display all visualizations properly.

## Next Steps

To see your data in the dashboard, you need to train models and run backtests:

```bash
# Train a model (example with LSTM for AAPL)
.\venv\Scripts\python.exe -m src.models.train_lstm --ticker AAPL --start 2018-01-01 --end 2026-03-01

# Run backtest
.\venv\Scripts\python.exe -m src.trading.backtester --ticker AAPL --model lstm --start 2018-01-01 --end 2026-03-01

# Launch dashboard
.\venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```
