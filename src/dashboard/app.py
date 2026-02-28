import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

# Paths (relative to project root when you run streamlit from root)
BACKTEST_DIR = Path("data/results/backtests")
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")
MODELS_DIR = Path("data/results/models")


def load_processed_features(ticker: str, start: str, end: str, interval: str):
    """Load processed features data for technical indicator visualization"""
    path = PROCESSED_DATA_DIR / f"{ticker}_features_{interval}_{start}_to_{end}.csv"
    if path.exists():
        df = pd.read_csv(path)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    return None


def load_model_bundle(ticker: str, model: str, start: str, end: str, interval: str):
    """Load model bundle for accessing model-specific data"""
    import joblib
    import sys
    from pathlib import Path
    
    # Add project root to Python path for pickle imports
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    path = MODELS_DIR / f"{ticker}_{model}_{interval}_{start}_to_{end}.joblib"
    if path.exists():
        try:
            return joblib.load(path)
        except (ModuleNotFoundError, ImportError) as e:
            # If model loading fails due to import issues, return None gracefully
            print(f"Warning: Could not load {model} bundle: {e}")
            return None
    return None


def load_raw_price_data(ticker: str, start: str, end: str, interval: str):
    """Load raw price data for charting"""
    path = RAW_DATA_DIR / f"{ticker}_{interval}_{start}_to_{end}.csv"
    if path.exists():
        df = pd.read_csv(path)
        df['date'] = pd.to_datetime(df['date'])
        return df
    return None


def create_price_chart_with_signals(ticker: str, decisions_df: pd.DataFrame, raw_data: pd.DataFrame):
    """Create interactive price chart with buy/sell signals"""
    if raw_data is None or decisions_df is None:
        return None
    
    # Prepare data
    decisions_df['Time'] = pd.to_datetime(decisions_df['Time'])
    
    # Get price column name (adjust based on your data structure)
    price_col = f'adj_close_{ticker.lower().replace("-", "_")}'
    if price_col not in raw_data.columns:
        price_col = f'close_{ticker.lower().replace("-", "_")}'
    
    # Create figure
    fig = go.Figure()
    
    # Add price line
    fig.add_trace(go.Scatter(
        x=raw_data['date'],
        y=raw_data[price_col],
        mode='lines',
        name=f'{ticker} Price',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Add buy signals
    buy_signals = decisions_df[decisions_df['Action'] == 'BUY']
    if not buy_signals.empty:
        fig.add_trace(go.Scatter(
            x=buy_signals['Time'],
            y=buy_signals['Price'],
            mode='markers',
            name='BUY Signal',
            marker=dict(
                symbol='triangle-up',
                size=12,
                color='green',
                line=dict(width=2, color='darkgreen')
            )
        ))
    
    # Add sell signals
    sell_signals = decisions_df[decisions_df['Action'] == 'SELL']
    if not sell_signals.empty:
        fig.add_trace(go.Scatter(
            x=sell_signals['Time'],
            y=sell_signals['Price'],
            mode='markers',
            name='SELL Signal',
            marker=dict(
                symbol='triangle-down',
                size=12,
                color='red',
                line=dict(width=2, color='darkred')
            )
        ))
    
    fig.update_layout(
        title=f'{ticker} Price Chart with Trading Signals',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        hovermode='x unified',
        height=500,
        showlegend=True
    )
    
    return fig


def create_strategy_vs_buyhold_chart(equity_df: pd.DataFrame, raw_data: pd.DataFrame, ticker: str, initial_capital=10000):
    """Create strategy performance vs buy & hold comparison"""
    if equity_df is None or raw_data is None:
        return None
    
    # Get strategy equity
    col = equity_df.columns[-1]
    strategy_equity = equity_df[col].astype(float).values
    
    # Calculate buy & hold performance
    price_col = f'adj_close_{ticker.lower().replace("-", "_")}'
    if price_col not in raw_data.columns:
        price_col = f'close_{ticker.lower().replace("-", "_")}'
    
    initial_price = raw_data[price_col].iloc[0]
    shares_bought = initial_capital / initial_price
    buyhold_equity = raw_data[price_col] * shares_bought
    
    # Align lengths (strategy might be shorter due to training period)
    min_len = min(len(strategy_equity), len(buyhold_equity))
    strategy_equity = strategy_equity[:min_len]
    buyhold_equity = buyhold_equity.iloc[-min_len:].values
    
    # Create figure
    fig = go.Figure()
    
    # Add strategy line
    fig.add_trace(go.Scatter(
        x=list(range(len(strategy_equity))),
        y=strategy_equity,
        mode='lines',
        name='AI Trading Strategy',
        line=dict(color='green', width=3)
    ))
    
    # Add buy & hold line
    fig.add_trace(go.Scatter(
        x=list(range(len(buyhold_equity))),
        y=buyhold_equity,
        mode='lines',
        name='Buy & Hold',
        line=dict(color='orange', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='Strategy Performance vs Buy & Hold',
        xaxis_title='Time Steps',
        yaxis_title='Portfolio Value ($)',
        hovermode='x unified',
        height=400,
        showlegend=True
    )
    
    return fig


def create_prediction_confidence_chart(decisions_df: pd.DataFrame):
    """Create histogram of prediction confidence distribution"""
    if decisions_df is None:
        return None
    
    predictions = decisions_df['Prediction'].astype(float)
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=predictions,
        nbinsx=30,
        name='Prediction Distribution',
        marker_color='skyblue',
        opacity=0.7
    ))
    
    # Add vertical lines for decision thresholds (assuming 0.4 and 0.6)
    fig.add_vline(x=0.4, line_dash="dash", line_color="red", 
                  annotation_text="SELL Threshold")
    fig.add_vline(x=0.6, line_dash="dash", line_color="green", 
                  annotation_text="BUY Threshold")
    
    fig.update_layout(
        title='Model Prediction Confidence Distribution',
        xaxis_title='Prediction Probability',
        yaxis_title='Frequency',
        height=400,
        showlegend=False
    )
    
    return fig


def create_monthly_returns_heatmap(equity_df: pd.DataFrame, decisions_df: pd.DataFrame):
    """Create monthly returns heatmap"""
    if equity_df is None or decisions_df is None:
        return None
    
    # Prepare data
    decisions_df['Time'] = pd.to_datetime(decisions_df['Time'])
    col = equity_df.columns[-1]
    equity_values = equity_df[col].astype(float)
    
    # Create a dataframe with dates and equity
    equity_with_dates = pd.DataFrame({
        'date': decisions_df['Time'].iloc[:len(equity_values)],
        'equity': equity_values
    })
    
    equity_with_dates['year'] = equity_with_dates['date'].dt.year
    equity_with_dates['month'] = equity_with_dates['date'].dt.month
    
    # Calculate monthly returns
    monthly_equity = equity_with_dates.groupby(['year', 'month'])['equity'].last().reset_index()
    monthly_equity['returns'] = monthly_equity['equity'].pct_change() * 100
    
    # Pivot for heatmap
    heatmap_data = monthly_equity.pivot(index='year', columns='month', values='returns')
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
           'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
        y=heatmap_data.index,
        colorscale='RdYlGn',
        zmid=0,
        text=np.round(heatmap_data.values, 2),
        texttemplate="%{text}%",
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title='Monthly Returns Heatmap (%)',
        height=400
    )
    
    return fig


def create_drawdown_chart(equity_df: pd.DataFrame):
    """Create drawdown chart"""
    if equity_df is None:
        return None
    
    col = equity_df.columns[-1]
    equity = equity_df[col].astype(float)
    
    # Calculate running maximum and drawdown
    running_max = equity.expanding().max()
    drawdown = (equity - running_max) / running_max * 100
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(drawdown))),
        y=drawdown,
        mode='lines',
        fill='tonexty',
        name='Drawdown',
        line=dict(color='red'),
        fillcolor='rgba(255, 0, 0, 0.3)'
    ))
    
    fig.update_layout(
        title='Portfolio Drawdown Over Time',
        xaxis_title='Time Steps',
        yaxis_title='Drawdown (%)',
        height=300,
        showlegend=False
    )
    
    return fig


def load_backtest_files(prefix: str):
    decisions_path = BACKTEST_DIR / f"{prefix}_decisions.csv"
    equity_path = BACKTEST_DIR / f"{prefix}_equity.csv"
    metrics_path = BACKTEST_DIR / f"{prefix}_metrics.json"

    decisions = pd.read_csv(decisions_path) if decisions_path.exists() else None
    equity = pd.read_csv(equity_path) if equity_path.exists() else None
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None

    return decisions, equity, metrics, decisions_path, equity_path, metrics_path


def plot_equity(equity_df: pd.DataFrame):
    # equity_df is a single-column csv written by pandas Series.to_csv
    col = equity_df.columns[-1]
    y = equity_df[col].astype(float).values

    fig = plt.figure()
    plt.plot(y)
    plt.title("Equity Curve")
    plt.xlabel("Time step")
    plt.ylabel("Equity ($)")
    st.pyplot(fig)


def load_comparison_table(ticker: str, start: str, end: str, interval: str):
    path = BACKTEST_DIR / f"{ticker}_{interval}_{start}_to_{end}_MODEL_COMPARISON.csv"
    if path.exists():
        return pd.read_csv(path), path
    return None, path


def load_equity_series(prefix: str):
    equity_path = BACKTEST_DIR / f"{prefix}_equity.csv"
    if not equity_path.exists():
        return None

    eq = pd.read_csv(equity_path)
    col = eq.columns[-1]
    return eq[col].astype(float).reset_index(drop=True)


def plot_equity_comparison(ticker: str, interval: str, start: str, end: str, models=("logreg", "rf", "lstm")):
    fig = plt.figure()
    any_found = False

    for m in models:
        prefix = f"{ticker}_{m}_{interval}_{start}_to_{end}"
        s = load_equity_series(prefix)
        if s is None:
            continue
        any_found = True
        plt.plot(s.values, label=m)

    if not any_found:
        st.info("No equity curves found for comparison. Run backtests for all models first.")
        return

    plt.title("Equity Curve Comparison")
    plt.xlabel("Time step")
    plt.ylabel("Equity ($)")
    plt.legend()
    st.pyplot(fig)


def create_candlestick_chart(ticker: str, raw_data: pd.DataFrame, features_data: pd.DataFrame = None):
    """Create candlestick chart with essential technical indicators"""
    if raw_data is None:
        return None
    
    # Get column names
    ticker_suffix = ticker.lower().replace("-", "_")
    open_col = f'open_{ticker_suffix}'
    high_col = f'high_{ticker_suffix}'
    low_col = f'low_{ticker_suffix}'
    close_col = f'adj_close_{ticker_suffix}'
    volume_col = f'volume_{ticker_suffix}'
    
    # Fallback if columns don't exist
    if open_col not in raw_data.columns:
        open_col = 'open'
    if high_col not in raw_data.columns:
        high_col = 'high'
    if low_col not in raw_data.columns:
        low_col = 'low'
    if close_col not in raw_data.columns:
        close_col = 'close'
    if volume_col not in raw_data.columns:
        volume_col = 'volume'
    
    # Create subplots: candlestick + volume
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f'{ticker} Price Chart', 'Trading Volume')
    )
    
    # Add candlestick
    fig.add_trace(go.Candlestick(
        x=raw_data['date'],
        open=raw_data[open_col],
        high=raw_data[high_col],
        low=raw_data[low_col],
        close=raw_data[close_col],
        name='Price',
        increasing_line_color='green',
        decreasing_line_color='red'
    ), row=1, col=1)
    
    # Add only essential technical indicators if features data is available
    if features_data is not None and 'timestamp' in features_data.columns:
        # 20-day Moving Average (short-term trend)
        if 'ma_20' in features_data.columns:
            fig.add_trace(go.Scatter(
                x=features_data['timestamp'],
                y=features_data['ma_20'],
                mode='lines',
                name='MA(20)',
                line=dict(color='blue', width=1.5)
            ), row=1, col=1)
        
        # 50-day Moving Average (long-term trend)
        if 'ma_50' in features_data.columns:
            fig.add_trace(go.Scatter(
                x=features_data['timestamp'],
                y=features_data['ma_50'],
                mode='lines',
                name='MA(50)',
                line=dict(color='orange', width=1.5)
            ), row=1, col=1)
        
        # Bollinger Bands (volatility indicator)
        if 'bb_upper' in features_data.columns and 'bb_lower' in features_data.columns:
            fig.add_trace(go.Scatter(
                x=features_data['timestamp'],
                y=features_data['bb_upper'],
                mode='lines',
                name='BB Upper',
                line=dict(color='gray', width=1, dash='dash'),
                showlegend=True
            ), row=1, col=1)
            
            fig.add_trace(go.Scatter(
                x=features_data['timestamp'],
                y=features_data['bb_lower'],
                mode='lines',
                name='BB Lower',
                line=dict(color='gray', width=1, dash='dash'),
                fill='tonexty',
                fillcolor='rgba(128, 128, 128, 0.1)'
            ), row=1, col=1)
    
    # Add volume bars (color-coded: green=up day, red=down day)
    colors = ['green' if raw_data[close_col].iloc[i] >= raw_data[open_col].iloc[i] 
              else 'red' for i in range(len(raw_data))]
    
    fig.add_trace(go.Bar(
        x=raw_data['date'],
        y=raw_data[volume_col],
        name='Volume',
        marker_color=colors,
        showlegend=False
    ), row=2, col=1)
    
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=700,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume (shares)", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    
    return fig


def create_lstm_prediction_chart(decisions_df: pd.DataFrame, raw_data: pd.DataFrame, ticker: str):
    """Create actual vs predicted price chart for LSTM"""
    if decisions_df is None or raw_data is None:
        return None
    
    # Prepare data
    decisions_df['Time'] = pd.to_datetime(decisions_df['Time'])
    
    # Get actual prices from decisions
    actual_prices = decisions_df['Price'].values
    
    # For LSTM, we can use the prediction confidence to estimate predicted direction
    # This is a simplified visualization - in reality you'd need the actual LSTM price predictions
    predictions = decisions_df['Prediction'].astype(float).values
    
    fig = go.Figure()
    
    # Add actual prices
    fig.add_trace(go.Scatter(
        x=decisions_df['Time'],
        y=actual_prices,
        mode='lines',
        name='Actual Price',
        line=dict(color='blue', width=2)
    ))
    
    # Add prediction confidence as a separate trace
    fig.add_trace(go.Scatter(
        x=decisions_df['Time'],
        y=predictions * actual_prices.max(),  # Scale for visibility
        mode='lines',
        name='Prediction Confidence (scaled)',
        line=dict(color='orange', width=1, dash='dash'),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title='LSTM Model: Actual Prices vs Prediction Confidence',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        yaxis2=dict(
            title='Prediction Confidence',
            overlaying='y',
            side='right'
        ),
        hovermode='x unified',
        height=400
    )
    
    return fig


def create_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str):
    """Create confusion matrix heatmap"""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Create labels
    labels = ['Down/Hold', 'Up']
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16},
        colorscale='Blues',
        showscale=True
    ))
    
    fig.update_layout(
        title=f'{model_name} Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400,
        width=400
    )
    
    return fig


def create_feature_importance_chart(model_bundle: dict, feature_cols: list):
    """Create feature importance bar chart for Random Forest"""
    if model_bundle is None or 'model' not in model_bundle:
        return None
    
    model = model_bundle['model']
    
    # Check if model has feature_importances_ attribute (Random Forest)
    if not hasattr(model, 'feature_importances_'):
        return None
    
    importances = model.feature_importances_
    
    # Create dataframe for sorting
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': importances
    }).sort_values('importance', ascending=True)
    
    fig = go.Figure(go.Bar(
        x=importance_df['importance'],
        y=importance_df['feature'],
        orientation='h',
        marker_color='skyblue'
    ))
    
    fig.update_layout(
        title='Random Forest Feature Importance',
        xaxis_title='Importance Score',
        yaxis_title='Feature',
        height=500,
        showlegend=False
    )
    
    return fig


def create_residual_plot(decisions_df: pd.DataFrame):
    """Create residual plot for LSTM predictions"""
    if decisions_df is None:
        return None
    
    # Calculate residuals (simplified - actual implementation would need true LSTM predictions)
    predictions = decisions_df['Prediction'].astype(float).values
    
    # Residuals: difference between prediction and 0.5 (neutral)
    residuals = predictions - 0.5
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(range(len(residuals))),
        y=residuals,
        mode='markers',
        name='Residuals',
        marker=dict(
            color=residuals,
            colorscale='RdYlGn',
            size=4,
            showscale=True,
            colorbar=dict(title="Residual")
        )
    ))
    
    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="black", annotation_text="Zero Line")
    
    fig.update_layout(
        title='LSTM Prediction Residuals Over Time',
        xaxis_title='Time Step',
        yaxis_title='Residual (Prediction - 0.5)',
        height=400,
        showlegend=False
    )
    
    return fig


def create_model_confidence_gauges(decisions_df: pd.DataFrame, model_bundles: dict):
    """Create confidence gauges for all three models"""
    if decisions_df is None or decisions_df.empty:
        return None
    
    # Get latest prediction
    latest_pred = decisions_df['Prediction'].iloc[-1]
    latest_action = decisions_df['Action'].iloc[-1]
    
    # Create gauge chart
    fig = go.Figure()
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=latest_pred * 100,
        title={'text': f"Current Signal: {latest_action}"},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 40], 'color': "lightcoral"},
                {'range': [40, 60], 'color': "lightyellow"},
                {'range': [60, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def create_lstm_training_history(ticker: str, start: str, end: str, interval: str):
    """Load and visualize LSTM training history"""
    history_path = MODELS_DIR / f"{ticker}_lstm_{interval}_{start}_to_{end}_history.json"
    
    if not history_path.exists():
        return None
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Model Loss', 'Model Accuracy')
    )
    
    epochs = list(range(1, len(history['loss']) + 1))
    
    # Loss plot
    fig.add_trace(go.Scatter(
        x=epochs, y=history['loss'],
        mode='lines', name='Train Loss',
        line=dict(color='blue')
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_loss'],
        mode='lines', name='Val Loss',
        line=dict(color='red')
    ), row=1, col=1)
    
    # Accuracy plot
    fig.add_trace(go.Scatter(
        x=epochs, y=history['accuracy'],
        mode='lines', name='Train Acc',
        line=dict(color='blue'),
        showlegend=False
    ), row=1, col=2)
    
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_accuracy'],
        mode='lines', name='Val Acc',
        line=dict(color='red'),
        showlegend=False
    ), row=1, col=2)
    
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy", row=1, col=2)
    
    fig.update_layout(
        title='LSTM Training History',
        height=400,
        showlegend=True
    )
    
    return fig


# ===== STREAMLIT APP =====
st.set_page_config(page_title="AI Trading System Dashboard", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1f77b4 0%, #ff7f0e 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 8px;
    }
    .status-active { background-color: #28a745; }
    .status-inactive { background-color: #dc3545; }
</style>
""", unsafe_allow_html=True)

# ===== Enhanced Header =====
st.markdown("""
<div class="main-header">
    <h1>🤖 AI-Powered Trading System Dashboard</h1>
    <p><strong>Final Year Computer Science Project</strong> | Advanced Machine Learning for Financial Markets</p>
</div>
""", unsafe_allow_html=True)

# ===== Sidebar Controls =====
with st.sidebar:
    st.header("🎛️ Control Panel")
    
    # Market Selection
    ticker = st.selectbox("📈 Market", ["AAPL", "GOOGL", "TSLA", "BTC-USD"], index=0)
    
    # Model Selection
    model_label = st.selectbox("🧠 AI Model", ["Random Forest", "Logistic Regression", "LSTM"], index=0)
    model_key = {"Random Forest": "rf", "Logistic Regression": "logreg", "LSTM": "lstm"}[model_label]
    
    # Time Settings
    st.subheader("⏰ Time Configuration")
    interval = st.selectbox("Interval", ["1d"], index=0)
    start = st.date_input("Start Date", value=pd.to_datetime("2018-01-01")).strftime("%Y-%m-%d")
    end = st.date_input("End Date", value=pd.to_datetime("2026-01-18")).strftime("%Y-%m-%d")
    
    # Trading Parameters
    st.subheader("⚙️ Trading Parameters")
    top_pct = st.slider("BUY Signal Threshold (top %)", min_value=1, max_value=30, value=10) / 100.0
    sell_pct = st.slider("SELL Signal Threshold (bottom %)", min_value=1, max_value=30, value=10) / 100.0
    
    if top_pct + sell_pct >= 1.0:
        st.error("⚠️ Thresholds must sum to < 100% (need HOLD zone)")
    
    # System Status
    st.subheader("🔄 System Status")
    st.markdown(f"""
    <div style="padding: 1rem; background: #e8f5e8; border-radius: 8px;">
        <span class="status-indicator status-active"></span><strong>Status:</strong> Active<br>
        <span class="status-indicator status-active"></span><strong>Mode:</strong> Backtesting<br>
        <strong>Market:</strong> {ticker}<br>
        <strong>Model:</strong> {model_label}
    </div>
    """, unsafe_allow_html=True)

# Load data
prefix = f"{ticker}_{model_key}_{interval}_{start}_to_{end}"
decisions, equity, metrics, decisions_path, equity_path, metrics_path = load_backtest_files(prefix)
raw_data = load_raw_price_data(ticker, start, end, interval)
features_data = load_processed_features(ticker, start, end, interval)

# Load model bundles for all three models (gracefully handle failures)
model_bundles = {}
for m in ['rf', 'logreg', 'lstm']:
    try:
        bundle = load_model_bundle(ticker, m, start, end, interval)
        if bundle is not None:
            model_bundles[m] = bundle
    except Exception as e:
        print(f"Could not load {m} bundle: {e}")
        model_bundles[m] = None

# ===== Main Dashboard =====
if metrics is None:
    st.error("⚠️ No backtest data found. Please run the backtester first.")
    st.code(f"python -m src.trading.backtester --ticker {ticker} --model {model_key}")
    st.stop()

# Key Performance Metrics
st.header("📊 Key Performance Metrics")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    pnl_color = "normal" if metrics['pnl'] >= 0 else "inverse"
    st.metric("💰 Total P&L", f"${metrics['pnl']:,.0f}", 
              delta=f"{metrics['roi']*100:.1f}% ROI", delta_color=pnl_color)

with col2:
    sharpe_color = "normal" if metrics['sharpe'] >= 1 else "inverse"
    st.metric("📈 Sharpe Ratio", f"{metrics['sharpe']:.2f}", 
              delta="Risk-Adj Return", delta_color=sharpe_color)

with col3:
    dd_color = "inverse" if metrics['max_drawdown'] > 0.1 else "normal"
    st.metric("📉 Max Drawdown", f"{metrics['max_drawdown']*100:.1f}%", 
              delta="Peak to Trough", delta_color=dd_color)

with col4:
    st.metric("🔄 Total Trades", f"{metrics['n_trades']}", 
              delta="Executed")

with col5:
    win_rate = metrics.get('win_rate', 0) * 100 if 'win_rate' in metrics else 0
    st.metric("🎯 Win Rate", f"{win_rate:.1f}%", 
              delta="Success Rate")

st.divider()

# ===== Enhanced Tabs =====
tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Market Data",
    "📈 Trading Signals", 
    "💹 Performance Analysis", 
    "🧠 Model Insights", 
    "📋 Trade History", 
    "🔧 System Debug"
])

# Tab 0: Market Data Panel (Candlestick with essential indicators)
with tab0:
    st.header("📊 Market Data Panel")
    
    st.markdown("""
    This panel shows the raw market data your models were trained on:
    - **Candlestick Chart**: Each candle shows Open, High, Low, Close (OHLC) for that day
    - **Moving Averages**: MA(20) and MA(50) show short and long-term price trends
    - **Bollinger Bands**: Gray bands show price volatility (wider = more volatile)
    - **Volume**: Number of shares traded (green = price up, red = price down)
    """)
    
    # Candlestick chart with technical indicators
    candlestick_chart = create_candlestick_chart(ticker, raw_data, features_data)
    if candlestick_chart:
        st.plotly_chart(candlestick_chart, use_container_width=True)
    else:
        st.warning("Unable to create candlestick chart. Check data availability.")
    
    # Key technical indicators summary (simplified)
    if features_data is not None:
        st.subheader("📈 Key Technical Indicators (Latest Values)")
        
        col1, col2, col3 = st.columns(3)
        
        latest = features_data.iloc[-1]
        
        with col1:
            if 'rsi_14' in features_data.columns:
                rsi_val = latest['rsi_14']
                rsi_signal = "🔴 Overbought" if rsi_val > 70 else "🟢 Oversold" if rsi_val < 30 else "🟡 Neutral"
                st.metric("RSI (14-day)", f"{rsi_val:.1f}", delta=rsi_signal)
                st.caption("Relative Strength Index: measures momentum")
        
        with col2:
            if 'bb_width' in features_data.columns:
                bb_width = latest['bb_width']
                volatility_level = "High" if bb_width > 0.1 else "Low"
                st.metric("Bollinger Band Width", f"{bb_width:.3f}", delta=f"{volatility_level} volatility")
                st.caption("Measures market volatility")
        
        with col3:
            if 'vol_10' in features_data.columns:
                vol = latest['vol_10']
                st.metric("10-Day Volatility", f"{vol:.4f}")
                st.caption("Standard deviation of returns")

# Tab 1: Trading Signals (Enhanced with candlestick overlay)
with tab1:
    st.header("📈 Price Chart with Trading Signals")
    
    price_chart = create_price_chart_with_signals(ticker, decisions, raw_data)
    if price_chart:
        st.plotly_chart(price_chart, use_container_width=True)
    else:
        st.warning("Unable to create price chart. Check data availability.")
    
    # Recent signals summary
    if decisions is not None:
        st.subheader("🎯 Recent Trading Signals")
        recent_signals = decisions[decisions['Action'].isin(['BUY', 'SELL'])].tail(10)
        if not recent_signals.empty:
            st.dataframe(recent_signals[['Time', 'Action', 'Price', 'Prediction', 'Reason']], 
                        use_container_width=True)
        else:
            st.info("No recent BUY/SELL signals found.")

# Tab 2: Performance Analysis
with tab2:
    st.header("💹 Strategy Performance Analysis")
    
    # Strategy vs Buy & Hold (Your requested comparison)
    col1, col2 = st.columns([2, 1])
    
    with col1:
        strategy_chart = create_strategy_vs_buyhold_chart(equity, raw_data, ticker)
        if strategy_chart:
            st.plotly_chart(strategy_chart, use_container_width=True)
    
    with col2:
        if raw_data is not None and equity is not None:
            # Calculate buy & hold metrics for comparison
            price_col = f'adj_close_{ticker.lower().replace("-", "_")}'
            if price_col not in raw_data.columns:
                price_col = f'close_{ticker.lower().replace("-", "_")}'
            
            initial_price = raw_data[price_col].iloc[0]
            final_price = raw_data[price_col].iloc[-1]
            buyhold_return = (final_price - initial_price) / initial_price * 100
            
            st.subheader("📊 Performance Comparison")
            st.metric("AI Strategy ROI", f"{metrics['roi']*100:.1f}%")
            st.metric("Buy & Hold ROI", f"{buyhold_return:.1f}%")
            
            outperformance = metrics['roi']*100 - buyhold_return
            st.metric("Outperformance", f"{outperformance:.1f}%", 
                     delta_color="normal" if outperformance > 0 else "inverse")
    
    # Monthly Returns Heatmap
    st.subheader("🗓️ Monthly Returns Heatmap")
    heatmap_chart = create_monthly_returns_heatmap(equity, decisions)
    if heatmap_chart:
        st.plotly_chart(heatmap_chart, use_container_width=True)
    
    # Drawdown Analysis
    st.subheader("📉 Drawdown Analysis")
    drawdown_chart = create_drawdown_chart(equity)
    if drawdown_chart:
        st.plotly_chart(drawdown_chart, use_container_width=True)

# Tab 3: Model Insights (Enhanced with confusion matrices, feature importance, residuals)
with tab3:
    st.header("🧠 Model Insights & Predictions")
    
    # Current model confidence gauge
    st.subheader("🎯 Current Model Confidence")
    confidence_gauge = create_model_confidence_gauges(decisions, model_bundles)
    if confidence_gauge:
        st.plotly_chart(confidence_gauge, use_container_width=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Prediction Confidence Distribution (Your requested histogram)
        confidence_chart = create_prediction_confidence_chart(decisions)
        if confidence_chart:
            st.plotly_chart(confidence_chart, use_container_width=True)
    
    with col2:
        if decisions is not None:
            predictions = decisions['Prediction'].astype(float)
            
            st.subheader("📈 Prediction Statistics")
            st.metric("Mean Confidence", f"{predictions.mean():.3f}")
            st.metric("Std Deviation", f"{predictions.std():.3f}")
            st.metric("Min Prediction", f"{predictions.min():.3f}")
            st.metric("Max Prediction", f"{predictions.max():.3f}")
            
            # Action distribution
            action_counts = decisions['Action'].value_counts()
            st.subheader("🎯 Action Distribution")
            for action, count in action_counts.items():
                percentage = count / len(decisions) * 100
                st.write(f"**{action}:** {count} ({percentage:.1f}%)")
    
    # LSTM-specific visualizations
    if model_key == 'lstm':
        st.subheader("🔮 LSTM Model Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # LSTM prediction chart
            lstm_pred_chart = create_lstm_prediction_chart(decisions, raw_data, ticker)
            if lstm_pred_chart:
                st.plotly_chart(lstm_pred_chart, use_container_width=True)
        
        with col2:
            # Residual plot
            residual_chart = create_residual_plot(decisions)
            if residual_chart:
                st.plotly_chart(residual_chart, use_container_width=True)
        
        # Training history
        st.subheader("📚 LSTM Training History")
        training_history = create_lstm_training_history(ticker, start, end, interval)
        if training_history:
            st.plotly_chart(training_history, use_container_width=True)
        else:
            st.info("Training history not available. Retrain the model to generate history.")
    
    # Confusion Matrix (for classification models)
    if model_key in ['rf', 'logreg']:
        st.subheader("🎯 Confusion Matrix")
        
        # We need to reconstruct predictions from decisions
        if decisions is not None and 'Prediction' in decisions.columns:
            # Get actual outcomes (simplified - comparing action to next price movement)
            # This is approximate since we don't have ground truth in decisions
            st.info("Note: Confusion matrix requires ground truth labels. Run model evaluation to generate detailed metrics.")
    
    # Feature Importance (Random Forest only)
    if model_key == 'rf':
        st.subheader("📊 Feature Importance Analysis")
        
        rf_bundle = model_bundles.get('rf')
        if rf_bundle and rf_bundle is not None and 'feature_cols' in rf_bundle:
            feature_importance_chart = create_feature_importance_chart(rf_bundle, rf_bundle['feature_cols'])
            if feature_importance_chart:
                st.plotly_chart(feature_importance_chart, use_container_width=True)
            else:
                st.info("Feature importance not available for this model.")
        else:
            st.info("Random Forest model bundle not loaded. Feature importance requires the trained model.")
    
    # Model comparison if available
    st.subheader("🔬 Model Comparison Table")
    comp_df, comp_path = load_comparison_table(ticker, start, end, interval)
    if comp_df is not None:
        st.dataframe(comp_df, use_container_width=True)
        
        # Equity curve comparison
        st.subheader("📊 Multi-Model Equity Comparison")
        plot_equity_comparison(ticker, interval, start, end, models=("logreg", "rf", "lstm"))
    else:
        st.info("Run model comparison to see multi-model analysis")
        st.code(f"python -m src.analysis.compare_models --ticker {ticker} --start {start} --end {end}")

# Tab 4: Trade History
with tab4:
    st.header("📋 Detailed Trade History")
    
    if decisions is not None:
        # Filter controls
        col1, col2, col3 = st.columns(3)
        with col1:
            action_filter = st.selectbox("Filter by Action", ["All", "BUY", "SELL", "HOLD"])
        with col2:
            show_rows = st.selectbox("Show Rows", [50, 100, 200, 500, "All"], index=1)
        with col3:
            sort_order = st.selectbox("Sort Order", ["Newest First", "Oldest First"])
        
        # Apply filters
        filtered_decisions = decisions.copy()
        if action_filter != "All":
            filtered_decisions = filtered_decisions[filtered_decisions['Action'] == action_filter]
        
        if sort_order == "Newest First":
            filtered_decisions = filtered_decisions.sort_values('Time', ascending=False)
        
        if show_rows != "All":
            filtered_decisions = filtered_decisions.head(show_rows)
        
        # Display table
        display_cols = ['Time', 'Action', 'Price', 'Prediction', 'Reason', 'Cash', 'Position', 'Equity']
        available_cols = [col for col in display_cols if col in filtered_decisions.columns]
        
        st.dataframe(filtered_decisions[available_cols], use_container_width=True, height=400)
        
        # Download option
        csv = filtered_decisions.to_csv(index=False)
        st.download_button(
            label="📥 Download Trade History",
            data=csv,
            file_name=f"{ticker}_{model_key}_trade_history.csv",
            mime="text/csv"
        )
    else:
        st.warning("No trade history available.")

# Tab 5: System Debug
with tab5:
    st.header("🔧 System Debug & Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📁 File Status")
        files_status = [
            ("Decisions", decisions_path, decisions is not None),
            ("Equity", equity_path, equity is not None),
            ("Metrics", metrics_path, metrics is not None),
            ("Raw Data", RAW_DATA_DIR / f"{ticker}_{interval}_{start}_to_{end}.csv", raw_data is not None)
        ]
        
        for name, path, exists in files_status:
            status_icon = "✅" if exists else "❌"
            st.write(f"{status_icon} **{name}:** `{path}`")
    
    with col2:
        st.subheader("⚙️ Current Configuration")
        config_data = {
            "Ticker": ticker,
            "Model": model_label,
            "Interval": interval,
            "Start Date": start,
            "End Date": end,
            "Buy Threshold": f"{top_pct*100:.0f}%",
            "Sell Threshold": f"{sell_pct*100:.0f}%"
        }
        
        for key, value in config_data.items():
            st.write(f"**{key}:** {value}")
    
    # Raw metrics display
    if metrics is not None:
        st.subheader("📊 Raw Metrics Data")
        st.json(metrics)
    
    # System recommendations
    st.subheader("💡 System Recommendations")
    recommendations = []
    
    if metrics and metrics['sharpe'] < 1:
        recommendations.append("📈 Consider adjusting trading thresholds to improve Sharpe ratio")
    
    if metrics and metrics['max_drawdown'] > 0.2:
        recommendations.append("⚠️ High drawdown detected - consider risk management improvements")
    
    if decisions is not None:
        action_counts = decisions['Action'].value_counts()
        hold_pct = action_counts.get('HOLD', 0) / len(decisions)
        if hold_pct > 0.9:
            recommendations.append("🎯 Model is very conservative - consider adjusting thresholds")
    
    if not recommendations:
        recommendations.append("✅ System performance looks good!")
    
    for rec in recommendations:
        st.info(rec)