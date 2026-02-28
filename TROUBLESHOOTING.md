# 🔧 Troubleshooting Guide

## Error: "ModuleNotFoundError: No module named 'src'"

**Problem:** Dashboard can't find the `src` module when loading pickled models.

**Solution:**
1. Make sure you're running from the project root directory:
   ```bash
   cd /path/to/ai_trading_bot
   streamlit run src/dashboard/app.py
   ```

2. Or use the helper script which handles this automatically:
   ```bash
   python src/dashboard/run_dashboard.py
   ```

3. If still having issues, the dashboard will now gracefully skip loading model bundles and still show backtest results.

---

## Error: "InconsistentVersionWarning: sklearn version mismatch"

**Problem:** Models were trained with a different sklearn version.

**Solution:**
This is just a warning and usually works fine. If you want to fix it:
```bash
pip install --upgrade scikit-learn
```

Then retrain your models:
```bash
python -m src.models.train_rf --ticker AAPL --start 2018-01-01 --end 2026-01-18
python -m src.models.train_logreg --ticker AAPL --start 2018-01-01 --end 2026-01-18
```

---

## Error: "No backtest data found"

**Problem:** Dashboard can't find backtest results.

**Solution:**
Run backtests for your selected ticker and model:
```bash
python -m src.trading.backtester --ticker AAPL --model lstm --start 2018-01-01 --end 2026-01-18
```

---

## Error: "Unable to create candlestick chart"

**Problem:** Raw data or features data not found.

**Solution:**
1. Make sure you have raw data:
   ```bash
   python -m src.data.fetch_data --ticker AAPL --start 2018-01-01 --end 2026-01-18
   ```

2. Rebuild features:
   ```bash
   python -m src.features.build_features --ticker AAPL --start 2018-01-01 --end 2026-01-18
   ```

---

## Error: "Feature importance not available"

**Problem:** Model bundle couldn't be loaded or model doesn't support feature importance.

**Solution:**
- Feature importance only works for Random Forest
- Make sure Random Forest model is trained
- The dashboard will show backtest results even if model bundle fails to load

---

## LSTM Training Takes Too Long

**Problem:** LSTM training with 100 epochs is slow.

**Solution:**
Reduce epochs for faster training (may reduce accuracy):
```bash
python -m src.models.train_lstm --ticker AAPL --start 2018-01-01 --end 2026-01-18 --seq_len 30 --epochs 50
```

---

## Dashboard Shows Old Data

**Problem:** Dashboard not reflecting recent changes.

**Solution:**
1. Refresh the browser (Ctrl+R or Cmd+R)
2. Click "Rerun" in the Streamlit interface
3. Restart the dashboard:
   - Press Ctrl+C to stop
   - Run `streamlit run src/dashboard/app.py` again

---

## Error: "plotly not found"

**Problem:** Plotly library not installed.

**Solution:**
```bash
pip install plotly
```

---

## LSTM Accuracy Still Low After Improvements

**Problem:** Model not learning well.

**Possible Solutions:**
1. Try longer sequences:
   ```bash
   python -m src.models.train_lstm --ticker AAPL --start 2018-01-01 --end 2026-01-18 --seq_len 60 --epochs 100
   ```

2. More training data - use longer date range

3. Different ticker - some stocks are more predictable than others

4. Check if features were rebuilt with new indicators:
   ```bash
   python -m src.features.build_features --ticker AAPL --start 2018-01-01 --end 2026-01-18
   ```

---

## General Tips

1. **Always run commands from project root directory**
2. **Check file paths** - make sure data/results folders exist
3. **Retrain models** after rebuilding features
4. **Run backtests** after training models
5. **Use consistent dates** across all commands

---

## Still Having Issues?

Check these files exist:
```bash
# Raw data
ls data/raw/AAPL_1d_2018-01-01_to_2026-01-18.csv

# Processed features
ls data/processed/AAPL_features_1d_2018-01-01_to_2026-01-18.csv

# Trained models
ls data/results/models/AAPL_*_1d_2018-01-01_to_2026-01-18.*

# Backtest results
ls data/results/backtests/AAPL_*_1d_2018-01-01_to_2026-01-18_*
```

If files are missing, follow the steps in QUICK_START.md to regenerate them.
