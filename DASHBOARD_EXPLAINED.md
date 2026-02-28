# 📊 Dashboard Components Explained

## Tab 0: Market Data Panel

### Candlestick Chart
**What it shows:** Each "candle" represents one trading day
- **Green candle**: Price closed higher than it opened (bullish day)
- **Red candle**: Price closed lower than it opened (bearish day)
- **Wick (thin line)**: Shows the high and low prices for that day
- **Body (thick part)**: Shows open and close prices

**Why it matters:** This is the industry-standard way to visualize stock prices. Shows more information than a simple line chart.

### Moving Averages (MA)
- **MA(20)** - Blue line: Average price over last 20 days (short-term trend)
- **MA(50)** - Orange line: Average price over last 50 days (long-term trend)

**Why it matters:** 
- When MA(20) crosses above MA(50) = bullish signal
- When MA(20) crosses below MA(50) = bearish signal
- These are features your models use for predictions

### Bollinger Bands
**What it shows:** Gray dashed lines above and below price
- **Upper band**: Price + 2 standard deviations
- **Lower band**: Price - 2 standard deviations
- **Width**: How far apart the bands are

**Why it matters:**
- Wide bands = high volatility (price moving a lot)
- Narrow bands = low volatility (price stable)
- Price touching upper band = potentially overbought
- Price touching lower band = potentially oversold

### Volume Chart
**What it shows:** Number of shares traded each day
- **Green bars**: Days when price went up
- **Red bars**: Days when price went down

**Why it matters:**
- High volume = strong conviction in price movement
- Low volume = weak/uncertain movement
- Volume confirms price trends (high volume + price up = strong uptrend)

### Technical Indicators Summary

**RSI (Relative Strength Index)**
- Range: 0-100
- Above 70 = Overbought (might go down soon)
- Below 30 = Oversold (might go up soon)
- 40-60 = Neutral

**Bollinger Band Width**
- Measures volatility
- Higher number = more volatile market
- Lower number = calmer market

**10-Day Volatility**
- Standard deviation of returns
- Higher = riskier/more unpredictable
- Lower = more stable

---

## Tab 1: Trading Signals

### Price Chart with Buy/Sell Markers
- **Green triangles (▲)**: Where your bot decided to BUY
- **Red triangles (▼)**: Where your bot decided to SELL

**Why it matters:** Shows if your bot is buying low and selling high (good) or the opposite (bad).

---

## Tab 2: Performance Analysis

### Strategy vs Buy & Hold
- **Green line**: Your AI strategy's portfolio value
- **Orange dashed line**: Simple buy-and-hold strategy

**Why it matters:** 
- If green line ends higher = your bot beat the market
- If orange line ends higher = simple buy-and-hold was better
- This is your key benchmark comparison

### Monthly Returns Heatmap
- **Green cells**: Positive returns that month
- **Red cells**: Negative returns that month
- **Numbers**: Percentage return

**Why it matters:** Shows which months/years your strategy performed well or poorly.

### Drawdown Chart
**What it shows:** How much your portfolio dropped from its peak
- Always negative or zero
- Deeper = worse losses

**Why it matters:** 
- Shows risk (how much you could lose)
- Maximum drawdown is a key risk metric
- Investors care about this as much as returns

---

## Tab 3: Model Insights

### Prediction Confidence Distribution
**What it shows:** Histogram of your model's prediction probabilities
- X-axis: Prediction confidence (0-1)
- Y-axis: How often that confidence occurred

**Why it matters:**
- Clustered around 0.5 = model is uncertain
- Spread out = model is confident in its predictions
- Shows if model is actually learning patterns

### LSTM Training History (LSTM only)
**What it shows:** How the model learned during training
- **Loss**: Lower is better (model's error)
- **Accuracy**: Higher is better (% correct predictions)
- **Train vs Val**: Should be close together

**Why it matters:**
- Shows if model is learning (loss decreasing)
- Shows if model is overfitting (train good, val bad)
- Academic proof your model trained properly

### Feature Importance (Random Forest only)
**What it shows:** Which technical indicators matter most
- Longer bars = more important features

**Why it matters:**
- Shows what your model learned
- Validates that meaningful features are being used
- Great for academic discussion

---

## Tab 4: Trade History

### Trade Log Table
**What it shows:** Every decision your bot made
- **Time**: When decision was made
- **Action**: BUY, SELL, or HOLD
- **Price**: Stock price at that moment
- **Prediction**: Model's confidence
- **Reason**: Why that action was taken

**Why it matters:**
- Full transparency of bot's decisions
- Can audit individual trades
- Shows bot's decision-making logic

---

## Tab 5: System Debug

### File Status
Shows which data files exist and are loaded

### Performance Recommendations
Automated suggestions based on your metrics

---

## Key Metrics Explained

### ROI (Return on Investment)
- Formula: (Final Value - Initial Value) / Initial Value × 100%
- Example: 50% ROI means you made 50% profit

### Sharpe Ratio
- Measures risk-adjusted returns
- Above 1.0 = good
- Above 2.0 = very good
- Above 3.0 = excellent
- Formula: (Return - Risk-Free Rate) / Standard Deviation

### Maximum Drawdown
- Largest peak-to-trough decline
- Example: -20% means portfolio lost 20% from its peak
- Lower (closer to 0) is better

### Win Rate
- Percentage of profitable trades
- 50%+ is generally good
- But high win rate doesn't always mean high profits

---

## For Your Report/Presentation

### What to Highlight:

1. **Candlestick Chart**: "Industry-standard financial visualization showing OHLC data"

2. **Technical Indicators**: "Implemented MA, Bollinger Bands, RSI - standard quantitative finance indicators"

3. **Benchmark Comparison**: "Evaluated against buy-and-hold strategy to measure alpha generation"

4. **Risk Metrics**: "Calculated Sharpe ratio and maximum drawdown for risk-adjusted performance"

5. **Model Transparency**: "Feature importance and training history provide interpretability"

6. **Interactive Dashboard**: "Real-time filtering and visualization using Streamlit and Plotly"

### Academic Value:
- Shows understanding of financial markets
- Demonstrates data visualization skills
- Proves model evaluation rigor
- Provides transparency and interpretability
- Benchmarks against realistic baseline
