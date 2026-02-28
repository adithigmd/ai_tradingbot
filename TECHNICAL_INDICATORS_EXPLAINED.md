# 📊 Technical Indicators - Complete Reference

## The 16 Technical Indicators

**Location:** `src/features/build_features.py` (Lines 6-15)

### 1. Returns (Price Changes) - 3 indicators

**1. return_1** - 1-day return
- Formula: `(today's price - yesterday's price) / yesterday's price`
- Example: 2% means price went up 2% in one day
- Why: Captures immediate momentum

**2. return_5** - 5-day return
- Formula: `(today's price - price 5 days ago) / price 5 days ago`
- Why: Captures short-term trends

**3. return_10** - 10-day return
- Formula: `(today's price - price 10 days ago) / price 10 days ago`
- Why: Captures medium-term trends

### 2. Moving Averages (Trend Indicators) - 3 indicators

**4. ma_10** - 10-day Moving Average
- Formula: Average of last 10 closing prices
- Why: Shows very short-term trend
- Trading signal: Price above MA = uptrend

**5. ma_20** - 20-day Moving Average
- Formula: Average of last 20 closing prices
- Why: Shows short-term trend (about 1 month)
- Industry standard for short-term analysis

**6. ma_50** - 50-day Moving Average
- Formula: Average of last 50 closing prices
- Why: Shows medium-term trend (about 2.5 months)
- Industry standard for medium-term analysis
- Golden Cross: When MA(20) crosses above MA(50) = bullish signal

### 3. Volatility (Risk Indicators) - 2 indicators

**7. vol_10** - 10-day Volatility
- Formula: Standard deviation of returns over 10 days
- Why: Measures short-term price stability
- Higher = more risky/unpredictable

**8. vol_20** - 20-day Volatility
- Formula: Standard deviation of returns over 20 days
- Why: Measures medium-term price stability
- Used for risk management

### 4. RSI (Momentum Indicator) - 1 indicator

**9. rsi_14** - 14-day Relative Strength Index
- Formula: `100 - (100 / (1 + RS))` where RS = Average Gain / Average Loss
- Range: 0 to 100
- Interpretation:
  - Above 70 = Overbought (might go down)
  - Below 30 = Oversold (might go up)
  - 40-60 = Neutral
- Why: Industry-standard momentum indicator
- Used by professional traders worldwide

### 5. MACD (Trend & Momentum) - 2 indicators

**10. macd** - Moving Average Convergence Divergence
- Formula: `EMA(12) - EMA(26)`
- Why: Shows relationship between two moving averages
- Positive = bullish, Negative = bearish

**11. macd_signal** - MACD Signal Line
- Formula: 9-day EMA of MACD
- Why: Smoothed version of MACD
- Trading signal: When MACD crosses above signal = buy signal

### 6. Bollinger Bands (Volatility) - 3 indicators

**12. bb_upper** - Upper Bollinger Band
- Formula: `MA(20) + 2 × StdDev(20)`
- Why: Shows upper boundary of "normal" price range
- Price touching upper band = potentially overbought

**13. bb_lower** - Lower Bollinger Band
- Formula: `MA(20) - 2 × StdDev(20)`
- Why: Shows lower boundary of "normal" price range
- Price touching lower band = potentially oversold

**14. bb_width** - Bollinger Band Width
- Formula: `(bb_upper - bb_lower) / MA(20)`
- Why: Measures volatility
- Wide bands = high volatility
- Narrow bands = low volatility (often precedes big moves)

### 7. Momentum (Rate of Change) - 2 indicators

**15. momentum_5** - 5-day Momentum
- Formula: `today's price - price 5 days ago`
- Why: Absolute price change (not percentage)
- Shows strength of recent movement

**16. momentum_10** - 10-day Momentum
- Formula: `today's price - price 10 days ago`
- Why: Absolute price change over longer period
- Confirms trend strength

---

## Why These 16 Indicators?

### Academic Justification:

1. **Industry Standard**: RSI, MACD, Bollinger Bands are used by professional traders
2. **Multiple Timeframes**: Captures short (1-10 days) and medium-term (20-50 days) patterns
3. **Different Categories**: 
   - Trend (Moving Averages, MACD)
   - Momentum (RSI, Momentum)
   - Volatility (Bollinger Bands, Vol)
   - Returns (Price changes)
4. **Proven in Literature**: These indicators appear in academic finance papers
5. **Complementary**: Each captures different aspects of price behavior

### What They Tell Your Models:

- **Is the price trending up or down?** (Moving Averages, MACD)
- **Is the trend strong or weak?** (Momentum, Returns)
- **Is the price stable or volatile?** (Volatility, Bollinger Bands)
- **Is the price overbought or oversold?** (RSI, Bollinger Bands)
- **Are we in a reversal zone?** (RSI, Bollinger Bands)

---

## Where They're Calculated

**File:** `src/features/build_features.py`

**Function:** `build_features()`

**Lines 120-140:**
```python
# Returns at multiple timeframes
df["return_1"] = df["close"].pct_change()
df["return_5"] = df["close"].pct_change(5)
df["return_10"] = df["close"].pct_change(10)

# Moving averages
df["ma_10"] = df["close"].rolling(10).mean()
df["ma_20"] = df["close"].rolling(20).mean()
df["ma_50"] = df["close"].rolling(50).mean()

# Volatility
df["vol_10"] = df["return_1"].rolling(10).std()
df["vol_20"] = df["return_1"].rolling(20).std()

# RSI
df["rsi_14"] = compute_rsi(df["close"], 14)

# MACD
df["macd"], df["macd_signal"] = compute_macd(df["close"])

# Bollinger Bands
df["bb_upper"], df["bb_lower"], df["bb_width"] = compute_bollinger_bands(df["close"])

# Momentum
df["momentum_5"] = df["close"] - df["close"].shift(5)
df["momentum_10"] = df["close"] - df["close"].shift(10)
```

---

## How to Explain in Your Report

### Simple Version:
> "I engineered 16 technical indicators across four categories: trend indicators (moving averages, MACD), momentum indicators (RSI, momentum), volatility indicators (Bollinger Bands, standard deviation), and multi-timeframe returns. These are industry-standard indicators used by professional quantitative traders."

### Technical Version:
> "Feature engineering involved calculating 16 technical indicators: three multi-timeframe returns (1, 5, 10 days), three moving averages (10, 20, 50 days), two volatility measures (10, 20-day standard deviation), RSI(14), MACD with signal line, three Bollinger Band components (upper, lower, width), and two momentum indicators (5, 10 days). This comprehensive feature set captures trend, momentum, and volatility characteristics across multiple timeframes."

### For Presentation:
> "I used 16 technical indicators that professional traders rely on:
> - Moving Averages to identify trends
> - RSI to detect overbought/oversold conditions
> - MACD for momentum analysis
> - Bollinger Bands for volatility
> - Multiple timeframes to capture both short and medium-term patterns"

---

## Comparison to Basic Approaches

**Basic approach (5 indicators):**
- return_1, ma_10, ma_30, vol_10, rsi_14

**Your approach (16 indicators):**
- ✅ Multiple timeframes (1, 5, 10 days)
- ✅ Multiple moving averages (10, 20, 50)
- ✅ MACD (professional standard)
- ✅ Bollinger Bands (volatility analysis)
- ✅ Momentum indicators
- ✅ Multiple volatility windows

**Result:** More comprehensive, more professional, better for ML models to learn from!

---

## For Your Viva/Defense

**Q: "Why these specific indicators?"**
A: "These are industry-standard indicators used in quantitative finance. I chose them because they're proven in academic literature, capture different aspects of price behavior (trend, momentum, volatility), and provide multiple timeframes for the models to learn from."

**Q: "Why 16 and not more?"**
A: "I balanced comprehensiveness with avoiding redundancy. More indicators can lead to overfitting. These 16 provide diverse information without excessive correlation."

**Q: "Did you test other indicators?"**
A: "These are the core set. Future work could explore additional indicators like Stochastic Oscillator or ADX, but these 16 cover the fundamental categories."
