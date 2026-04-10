# Quick Start: Train Models and Run Dashboard

## Current Status
✅ Raw data fetched for AAPL, GOOGL, TSLA
✅ Features built with technical indicators
✅ Dashboard fixed to display candlestick charts
⏳ Need to train models and run backtests

## Step 1: Train a Model (Pick One)

### Option A: LSTM (Deep Learning - Best Performance)
```bash
.\venv\Scripts\python.exe -m src.models.train_lstm --ticker AAPL --start 2018-01-01 --end 2026-03-01
```

### Option B: Random Forest (Fast & Interpretable)
```bash
.\venv\Scripts\python.exe -m src.models.train_rf --ticker AAPL --start 2018-01-01 --end 2026-03-01
```

### Option C: Logistic Regression (Baseline)
```bash
.\venv\Scripts\python.exe -m src.models.train_logreg --ticker AAPL --start 2018-01-01 --end 2026-03-01
```

## Step 2: Run Backtest

After training, run the backtester to generate trading signals and performance metrics:

```bash
# For LSTM
.\venv\Scripts\python.exe -m src.trading.backtester --ticker AAPL --model lstm --start 2018-01-01 --end 2026-03-01

# For Random Forest
.\venv\Scripts\python.exe -m src.trading.backtester --ticker AAPL --model rf --start 2018-01-01 --end 2026-03-01

# For Logistic Regression
.\venv\Scripts\python.exe -m src.trading.backtester --ticker AAPL --model logreg --start 2018-01-01 --end 2026-03-01
```

## Step 3: Launch Dashboard

```bash
.\venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

The dashboard will open in your browser at http://localhost:8501

## What Each Chart Shows

### Tab 0: Market Data (Works Now!)
- **Candlestick Chart**: OHLC price data with volume
- **Moving Averages**: MA(20) and MA(50) trend lines
- **Bollinger Bands**: Volatility indicators
- **Technical Indicators**: RSI, volatility metrics

### Tab 1: Trading Signals (After Backtest)
- Price chart with BUY/SELL markers
- Recent trading signals table

### Tab 2: Performance Analysis (After Backtest)
- Strategy vs Buy & Hold comparison
- Monthly returns heatmap
- Drawdown analysis

### Tab 3: Model Insights (After Backtest)
- Prediction confidence gauge
- Confidence distribution histogram
- LSTM training history (for LSTM model)
- Feature importance (for Random Forest)

### Tab 4: Trade History (After Backtest)
- Detailed trade log with filters
- Download option for CSV export

### Tab 5: System Debug
- File status checker
- Configuration display
- Performance recommendations

## Train All Three Tickers (Optional)

If you want to compare performance across different stocks:

```bash
# GOOGL
.\venv\Scripts\python.exe -m src.models.train_lstm --ticker GOOGL --start 2018-01-01 --end 2026-03-01
.\venv\Scripts\python.exe -m src.trading.backtester --ticker GOOGL --model lstm --start 2018-01-01 --end 2026-03-01

# TSLA
.\venv\Scripts\python.exe -m src.models.train_lstm --ticker TSLA --start 2018-01-01 --end 2026-03-01
.\venv\Scripts\python.exe -m src.trading.backtester --ticker TSLA --model lstm --start 2018-01-01 --end 2026-03-01
```

## Compare All Models (Optional)

After training all three models for a ticker:

```bash
.\venv\Scripts\python.exe -m src.analysis.compare_models --ticker AAPL --start 2018-01-01 --end 2026-03-01
```

This creates a comparison table showing which model performs best.

## Troubleshooting

If dashboard still shows errors:
1. Make sure you completed Step 1 (train model)
2. Make sure you completed Step 2 (run backtest)
3. Check that files exist in `data/results/backtests/` and `data/results/models/`
4. Refresh the dashboard browser page

## Expected Training Times

- Logistic Regression: ~10 seconds
- Random Forest: ~30 seconds
- LSTM: ~2-5 minutes (depends on GPU availability)
