# 🚀 Quick Start Guide

## Install Dependencies
```bash
pip install plotly
```

## Step-by-Step Training Process

### 1. Rebuild Features (with new indicators)
```bash
python -m src.features.build_features --ticker AAPL --start 2018-01-01 --end 2026-01-18
```

### 2. Train Models Separately

#### Train Improved LSTM (30-day sequences, 100 epochs)
```bash
python -m src.models.train_lstm --ticker AAPL --start 2018-01-01 --end 2026-01-18 --seq_len 30 --epochs 100
```

#### Train Random Forest
```bash
python -m src.models.train_rf --ticker AAPL --start 2018-01-01 --end 2026-01-18
```

#### Train Logistic Regression
```bash
python -m src.models.train_logreg --ticker AAPL --start 2018-01-01 --end 2026-01-18
```

### 3. Run Backtests for Each Model
```bash
python -m src.trading.backtester --ticker AAPL --model lstm --start 2018-01-01 --end 2026-01-18
python -m src.trading.backtester --ticker AAPL --model rf --start 2018-01-01 --end 2026-01-18
python -m src.trading.backtester --ticker AAPL --model logreg --start 2018-01-01 --end 2026-01-18
```

### 4. Generate Model Comparison
```bash
python -m src.analysis.compare_models --ticker AAPL --start 2018-01-01 --end 2026-01-18
```

### 5. Launch Dashboard
```bash
# IMPORTANT: Run from project root directory!
cd /path/to/your/ai_trading_bot

# Then run:
streamlit run src/dashboard/app.py

# Or use the helper script (automatically handles directory):
python src/dashboard/run_dashboard.py
```

## What's New? ✨

### LSTM Model
- Bidirectional layers
- Batch normalization
- Better regularization
- 30-day sequences (was 20)
- 100 epochs (was 50)

### Features
- 16 indicators (was 5)
- MACD, Bollinger Bands
- Multiple timeframes
- Momentum indicators

### Dashboard
- Candlestick charts
- Technical indicators overlay
- LSTM training history
- Feature importance
- Confusion matrices
- Residual plots

## Dashboard Tabs

1. **📊 Market Data** - Candlestick + indicators
2. **📈 Trading Signals** - Buy/sell markers
3. **💹 Performance** - Strategy vs buy-hold
4. **🧠 Model Insights** - Predictions, training history
5. **📋 Trade History** - Detailed log
6. **🔧 Debug** - System status

## Tips

- Run from project root directory
- LSTM training takes 5-10 minutes
- Dashboard auto-refreshes on file changes
- Use sidebar to switch models/tickers
