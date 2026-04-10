import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Paths 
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
    
    
    pattern = f"{ticker}_features_{interval}_*.csv"
    matching_files = list(PROCESSED_DATA_DIR.glob(pattern))
    
    if matching_files:
        # Load the first matching file 
        df = pd.read_csv(matching_files[0])
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            # Filter by date range
            df = df[(df['timestamp'] >= start) & (df['timestamp'] <= end)]
            df = df.reset_index(drop=True)
            
            # Add charting columns if missing 
            if 'close' in df.columns:
                # Moving averages
                if 'ma_20' not in df.columns:
                    df['ma_20'] = df['close'].rolling(20).mean()
                    print(f"Added ma_20 column to features data")
                if 'ma_50' not in df.columns:
                    df['ma_50'] = df['close'].rolling(50).mean()
                    print(f"Added ma_50 column to features data")
                
                # Bollinger bands
                if 'bb_upper' not in df.columns or 'bb_lower' not in df.columns:
                    ma_20 = df['close'].rolling(20).mean()
                    std_20 = df['close'].rolling(20).std()
                    df['bb_upper'] = ma_20 + (std_20 * 2)
                    df['bb_lower'] = ma_20 - (std_20 * 2)
                    print(f"Added bb_upper and bb_lower columns to features data")
            
            return df if not df.empty else None
    
    return None


def load_model_bundle(ticker: str, model: str, start: str, end: str, interval: str):
    """Load model bundle for accessing model-specific data"""
    import joblib
    import sys
    from pathlib import Path
    
    
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    
    pattern = f"{ticker}_{model}_{interval}_*.joblib"
    matching_files = list(MODELS_DIR.glob(pattern))
    
    if not matching_files:
        return None
    
    # Sort by modification time
    matching_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    
    for path in matching_files:
        try:
            return joblib.load(path)
        except (ModuleNotFoundError, ImportError) as e:
            print(f"Warning: Could not load {model} bundle from {path.name}: {e}")
            continue
    
    return None


def load_raw_price_data(ticker: str, start: str, end: str, interval: str):
    """Load raw price data for charting"""
   
    path = RAW_DATA_DIR / f"{ticker}_{interval}_{start}_to_{end}.csv"
    if path.exists():
        df = pd.read_csv(path)
        df['date'] = pd.to_datetime(df['date'])
        return df
    
    
    pattern = f"{ticker}_{interval}_*.csv"
    matching_files = list(RAW_DATA_DIR.glob(pattern))
    
    if matching_files:
    
        df = pd.read_csv(matching_files[0])
        df['date'] = pd.to_datetime(df['date'])
        # Filter by date range
        df = df[(df['date'] >= start) & (df['date'] <= end)]
        return df if not df.empty else None
    
    return None


def create_price_chart_with_signals(ticker: str, decisions_df: pd.DataFrame, raw_data: pd.DataFrame):
    """Create interactive price chart with buy/sell signals"""
    if raw_data is None or decisions_df is None:
        return None
    
    
    decisions_df['Time'] = pd.to_datetime(decisions_df['Time'])
    
   
    ticker_suffix = ticker.lower().replace("-", "_")
    price_col = f'close_{ticker_suffix}' if f'close_{ticker_suffix}' in raw_data.columns else 'close'
    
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
    ticker_suffix = ticker.lower().replace("-", "_")
    price_col = f'close_{ticker_suffix}' if f'close_{ticker_suffix}' in raw_data.columns else 'close'
    
    initial_price = raw_data[price_col].iloc[0]
    shares_bought = initial_capital / initial_price
    buyhold_equity = raw_data[price_col] * shares_bought
    
    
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
    
    # Add vertical lines for decision thresholds 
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
    
    
    decisions_df['Time'] = pd.to_datetime(decisions_df['Time'])
    col = equity_df.columns[-1]
    equity_values = equity_df[col].astype(float)
    
    
    equity_with_dates = pd.DataFrame({
        'date': decisions_df['Time'].iloc[:len(equity_values)],
        'equity': equity_values
    })
    
    equity_with_dates['year'] = equity_with_dates['date'].dt.year
    equity_with_dates['month'] = equity_with_dates['date'].dt.month
    
    # Calculate monthly returns
    monthly_equity = equity_with_dates.groupby(['year', 'month'])['equity'].last().reset_index()
    monthly_equity['returns'] = monthly_equity['equity'].pct_change() * 100
    
    #heatmap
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
    """Load backtest files — exact match only. No fuzzy fallback."""
    decisions_path = BACKTEST_DIR / f"{prefix}_decisions.csv"
    equity_path    = BACKTEST_DIR / f"{prefix}_equity.csv"
    metrics_path   = BACKTEST_DIR / f"{prefix}_metrics.json"

    decisions = pd.read_csv(decisions_path) if decisions_path.exists() else None
    equity    = pd.read_csv(equity_path)    if equity_path.exists()    else None
    metrics   = json.loads(metrics_path.read_text()) if metrics_path.exists() else None

    return decisions, equity, metrics, decisions_path, equity_path, metrics_path


def create_candlestick_chart(ticker: str, raw_data: pd.DataFrame, features_data: pd.DataFrame = None):
    """Create candlestick chart with essential technical indicators"""
    if raw_data is None:
        return None
    
    
    ticker_suffix = ticker.lower().replace("-", "_")
    
    # Find the actual columns that exist
    open_col = f'open_{ticker_suffix}' if f'open_{ticker_suffix}' in raw_data.columns else 'open'
    high_col = f'high_{ticker_suffix}' if f'high_{ticker_suffix}' in raw_data.columns else 'high'
    low_col = f'low_{ticker_suffix}' if f'low_{ticker_suffix}' in raw_data.columns else 'low'
    close_col = f'close_{ticker_suffix}' if f'close_{ticker_suffix}' in raw_data.columns else 'close'
    volume_col = f'volume_{ticker_suffix}' if f'volume_{ticker_suffix}' in raw_data.columns else 'volume'
    
    # Verify all required columns exist
    required_cols = [open_col, high_col, low_col, close_col, volume_col]
    missing_cols = [col for col in required_cols if col not in raw_data.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        print(f"Available columns: {list(raw_data.columns)}")
        return None
    
    # Determine x-axis column 
    if 'date' in raw_data.columns:
        x_col = 'date'
    elif 'timestamp' in raw_data.columns:
        x_col = 'timestamp'
    else:
        x_col = raw_data.columns[0]  # Use first column as fallback
    
    
    raw_data[x_col] = pd.to_datetime(raw_data[x_col])
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f'{ticker} Price Chart', 'Trading Volume')
    )
    
    # Add candlestick
    fig.add_trace(go.Candlestick(
        x=raw_data[x_col],
        open=raw_data[open_col],
        high=raw_data[high_col],
        low=raw_data[low_col],
        close=raw_data[close_col],
        name='Price',
        increasing_line_color='green',
        decreasing_line_color='red'
    ), row=1, col=1)
    

    # Compute MA and BB from close price 
    if features_data is not None and 'timestamp' in features_data.columns and 'close' in features_data.columns:
        fd = features_data.copy()
        fd['timestamp'] = pd.to_datetime(fd['timestamp'])
        c = fd['close']
        ma20          = c.rolling(20).mean()
        ma50          = c.rolling(50).mean()
        bb_mid        = c.rolling(20).mean()
        bb_std        = c.rolling(20).std()
        bb_upper_vals = bb_mid + 2 * bb_std
        bb_lower_vals = bb_mid - 2 * bb_std

        fig.add_trace(go.Scatter(
            x=fd['timestamp'], y=ma20, mode='lines', name='MA(20)',
            line=dict(color='blue', width=1.5)
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=fd['timestamp'], y=ma50, mode='lines', name='MA(50)',
            line=dict(color='orange', width=1.5)
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=fd['timestamp'], y=bb_upper_vals, mode='lines', name='BB Upper',
            line=dict(color='gray', width=1, dash='dash'), showlegend=True
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=fd['timestamp'], y=bb_lower_vals, mode='lines', name='BB Lower',
            line=dict(color='gray', width=1, dash='dash'),
            fill='tonexty', fillcolor='rgba(128,128,128,0.1)'
        ), row=1, col=1)
    
    # Add volume bars 
    colors = ['green' if raw_data[close_col].iloc[i] >= raw_data[open_col].iloc[i] else 'red'
              for i in range(len(raw_data))]
    
    fig.add_trace(go.Bar(
        x=raw_data[x_col],
        y=raw_data[volume_col],
        name='Volume',
        marker_color=colors,
        showlegend=False
    ), row=2, col=1)
    
    # Layout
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
    
    
    decisions_df['Time'] = pd.to_datetime(decisions_df['Time'])
    
    
    actual_prices = decisions_df['Price'].values
    
   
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
        y=predictions * actual_prices.max(),  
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
    
    # Calculate residuals 
    predictions = decisions_df['Prediction'].astype(float).values
    
    # Residuals: difference between prediction and neutral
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


# STREAMLIT 
st.set_page_config(page_title="AI Trading System Dashboard", layout="wide", initial_sidebar_state="expanded")

# Reusable pipeline runner
def run_pipeline(ticker, model_key, interval, start, end, extra_steps=None):
    """
    Runs: fetch → features → train model → backtest.
    extra_steps: list of (label, cmd_list) appended after backtest.
    Shows progress bar + log inline. Returns True on success.
    """
    import subprocess, sys, time
    python = sys.executable

    steps = [
        ("📥 Fetching market data",
         [python, "-m", "src.data.fetch_data",
          "--ticker", ticker, "--start", start, "--end", end, "--interval", interval]),
        ("🔧 Building features",
         [python, "-m", "src.features.build_features",
          "--ticker", ticker, "--start", start, "--end", end, "--interval", interval]),
        (f"🧠 Training {model_key.upper()} (This may take a few minutes)",
         [python, "-m", f"src.models.train_{model_key}",
          "--ticker", ticker, "--start", start, "--end", end, "--interval", interval]),
        ("📊 Running backtest",
         [python, "-m", "src.trading.backtester",
          "--ticker", ticker, "--model", model_key,
          "--start", start, "--end", end, "--interval", interval,
          "--use_fixed_threshold"]),
    ]
    if extra_steps:
        steps.extend(extra_steps)

    progress_bar = st.progress(0)
    status_box   = st.empty()
    log_box      = st.empty()

    for i, (label, cmd) in enumerate(steps):
        progress_bar.progress(i / len(steps), text=f"Step {i+1}/{len(steps)}: {label}...")
        status_box.info(f"⏳ {label}...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            progress_bar.progress((i + 1) / len(steps), text="❌ Failed")
            status_box.error(f"❌ Failed at: {label}")
            log_box.code(result.stderr[-3000:] or result.stdout[-3000:])
            return False
        log_box.code(result.stdout[-800:] if result.stdout.strip() else "(no output)")

    progress_bar.progress(1.0, text="✅ Done!")
    status_box.success("✅ Pipeline complete — reloading...")
    time.sleep(1)
    progress_bar.empty(); status_box.empty(); log_box.empty()
    return True


st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1f77b4 0%, #ff4da6 100%);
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


st.markdown("""
<div class="main-header">
    <h1>🤖 AI-Powered Trading System Dashboard</h1>
  
</div>
""", unsafe_allow_html=True)

# Sidebar Controls
with st.sidebar:
    st.header("🎛️ Control Panel")

    # Market Selection
    ticker = st.selectbox("📈 Market", ["AAPL", "GOOGL", "TSLA"], index=0)

    # Model Selection
    model_label = st.selectbox("🧠 AI Model", ["Random Forest", "Logistic Regression", "LSTM"], index=0)
    model_key = {"Random Forest": "rf", "Logistic Regression": "logreg", "LSTM": "lstm"}[model_label]

    # Time Settings
    st.subheader("⏰ Time Configuration")
    interval = st.selectbox("Interval", ["1d", "5d"], index=0,
                            help="1d = daily bars | 5d = weekly bars")
    start = st.date_input("Start Date", value=pd.to_datetime("2018-01-01")).strftime("%Y-%m-%d")
    end   = st.date_input("End Date",   value=pd.to_datetime("2026-03-01")).strftime("%Y-%m-%d")

    

    st.divider()

    # Run button logic 
    
    _current_cfg = f"{ticker}|{model_key}|{interval}|{start}|{end}"

    if "applied_cfg" not in st.session_state:
        st.session_state.applied_cfg = _current_cfg   
    if "pipeline_needed" not in st.session_state:
        st.session_state.pipeline_needed = False

    _cfg_changed = (_current_cfg != st.session_state.applied_cfg)

    if _cfg_changed:
        st.warning("⚠️ Settings changed — click Run to apply.")

    run_clicked = st.button(
        "▶ Run",
        type="primary",
        disabled=not _cfg_changed,
        use_container_width=True,
        help="Apply the current settings and refresh all metrics",
    )

    if run_clicked:
        st.session_state.applied_cfg = _current_cfg
        st.session_state.pipeline_needed = True
        st.rerun()

    # Always use the applied config for data loading
    _applied = st.session_state.applied_cfg.split("|")
    ticker_a, model_key_a, interval_a, start_a, end_a = _applied[0], _applied[1], _applied[2], _applied[3], _applied[4]

    # System Status
    st.subheader("🔄 System Status")
    st.markdown(f"""
    <div style="padding: 1rem; background: #e8f5e8; border-radius: 8px;">
        <span class="status-indicator status-active"></span><strong>Status:</strong> Active<br>
        <span class="status-indicator status-active"></span><strong>Mode:</strong> Backtesting<br>
        <strong>Market:</strong> {ticker_a}<br>
        <strong>Model:</strong> {model_key_a.upper()}<br>
        <strong>Interval:</strong> {interval_a}<br>
        <strong>Period:</strong> {start_a} → {end_a}
    </div>
    """, unsafe_allow_html=True)

# Use applied values everywhere below
ticker    = ticker_a
model_key = model_key_a
interval  = interval_a
start     = start_a
end       = end_a

# Run pipeline if triggered by Run button
if st.session_state.get("pipeline_needed"):
    st.session_state.pipeline_needed = False
    st.info(f"🚀 Running pipeline for **{ticker} / {model_key.upper()} / {interval}** ({start} → {end})")
    ok = run_pipeline(ticker, model_key, interval, start, end)
    if ok:
        st.rerun()
    else:
        st.stop()

# Load data 
prefix = f"{ticker}_{model_key}_{interval}_{start}_to_{end}"
decisions, equity, metrics, decisions_path, equity_path, metrics_path = load_backtest_files(prefix)
raw_data      = load_raw_price_data(ticker, start, end, interval)
features_data = load_processed_features(ticker, start, end, interval)

# Filter decisions by date range
if decisions is not None and 'Time' in decisions.columns:
    decisions['Time'] = pd.to_datetime(decisions['Time'])
    decisions = decisions[(decisions['Time'] >= start) & (decisions['Time'] <= end)]
    if decisions.empty:
        decisions = None

# Load model bundles
model_bundles = {}
for m in ['rf', 'logreg', 'lstm']:
    try:
        bundle = load_model_bundle(ticker, m, start, end, interval)
        if bundle is not None:
            model_bundles[m] = bundle
    except Exception:
        model_bundles[m] = None


# Main Dashboard 
if metrics is None:
    st.warning(f"⚠️ No backtest data for **{ticker} / {model_key.upper()} / {interval}** ({start} → {end})")
    st.info("Change settings in the sidebar and click **▶ Run** to fetch data, train the model and run the backtest automatically.")
    st.stop()

# metrics row helper
def _show_metrics_row(label, config_html, m_roi, m_sharpe, m_dd, m_trades, m_winrate,
                      b_roi=None, b_sharpe=None, b_dd=None, b_trades=None, b_winrate=None,
                      color="#1f77b4", bg="#f0f4ff"):
    """Render a config banner + 5 metric cards. Optional baseline for delta comparison."""
    st.markdown(
        f'<div style="background:{bg};border-left:4px solid {color};padding:0.5rem 1rem;'
        f'border-radius:6px;margin-bottom:0.6rem;font-size:0.88rem;">{config_html}</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    def _delta(val, base, fmt):
        if base is None: return None
        d = val - base
        return f"{'+' if d>=0 else ''}{fmt(d)}"

    with c1:
        d = _delta(m_roi, b_roi, lambda v: f"{v*100:.1f}%")
        st.metric("💰 ROI", f"{m_roi*100:.1f}%", delta=d,
                  delta_color="normal" if (b_roi is None or m_roi>=b_roi) else "inverse")
    with c2:
        d = _delta(m_sharpe, b_sharpe, lambda v: f"{v:.2f}")
        st.metric("📈 Sharpe", f"{m_sharpe:.2f}", delta=d,
                  delta_color="normal" if (b_sharpe is None or m_sharpe>=b_sharpe) else "inverse")
    with c3:
        d = _delta(m_dd, b_dd, lambda v: f"{v*100:.1f}%")
        st.metric("📉 Max DD", f"{m_dd*100:.1f}%", delta=d,
                  delta_color="normal" if (b_dd is None or m_dd>=b_dd) else "inverse")
    with c4:
        d = _delta(m_trades, b_trades, lambda v: str(int(v))) if b_trades else None
        st.metric("🔄 Trades", str(m_trades), delta=d, delta_color="off")
    with c5:
        d = _delta(m_winrate, b_winrate, lambda v: f"{v*100:.1f}%")
        st.metric("🎯 Win Rate", f"{m_winrate*100:.1f}%", delta=d,
                  delta_color="normal" if (b_winrate is None or m_winrate>=b_winrate) else "inverse")
    st.divider()

# Key Performance Metrics
_model_display = {"rf": "Random Forest", "logreg": "Logistic Regression", "lstm": "LSTM"}.get(model_key, model_key)
_show_metrics_row(
    label="main",
    config_html=(
        f'📌 <strong>{ticker}</strong> &nbsp;|&nbsp; <strong>{_model_display}</strong>'
        f' &nbsp;|&nbsp; Interval: <strong>{interval}</strong>'
        f' &nbsp;|&nbsp; Period: <strong>{start}</strong> → <strong>{end}</strong>'
    ),
    m_roi=metrics.get("roi", 0),
    m_sharpe=metrics.get("sharpe", 0),
    m_dd=metrics.get("max_drawdown", 0),
    m_trades=metrics.get("n_trades", 0),
    m_winrate=metrics.get("win_rate", 0),
)

# Enhanced Tabs
tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📊 Market Data",
    "📈 Trading Signals",
    "💹 Performance Analysis",
    "🧠 Model Insights",
    "📋 Trade History",
    "🤝 Ensemble Analysis",
    "🧪 Experimental Lab",
    "🔭 LSTM Lookback",
    "🔧 System Debug",
])

# Tab 0: Market Data Panel 
with tab0:
    st.header("📊 Market Data Panel")
    
    st.markdown("""
    This panel visualizes the raw price action and technical overlays.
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
    
    # Key technical indicators summary
    if features_data is not None:
        st.subheader("📈 Key Technical Indicators")
        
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

# Tab 1: Trading Signals 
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
    
    # Strategy vs Buy & Hold
    col1, col2 = st.columns([2, 1])
    
    with col1:
        strategy_chart = create_strategy_vs_buyhold_chart(equity, raw_data, ticker)
        if strategy_chart:
            st.plotly_chart(strategy_chart, use_container_width=True)
    
    with col2:
        if raw_data is not None and equity is not None:
            # Calculate buy & hold metrics for comparison 
            ticker_suffix = ticker.lower().replace("-", "_")
            price_col = f'close_{ticker_suffix}' if f'close_{ticker_suffix}' in raw_data.columns else 'close'
            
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

# Tab 3: Model Insights
with tab3:
    st.header("🧠 Model Insights & Predictions")
    
    
    st.subheader("🎯 Current Model Confidence")
    confidence_gauge = create_model_confidence_gauges(decisions, model_bundles)
    if confidence_gauge:
        st.plotly_chart(confidence_gauge, use_container_width=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Prediction Confidence Distribution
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
    
    # Confusion Matrix
    if model_key in ['rf', 'logreg', 'lstm']:
        st.subheader("🎯 Confusion Matrix")
        bundle = model_bundles.get(model_key)
        if bundle is not None and features_data is not None:
            try:
                from src.features.build_features import TARGET_COL
                model_obj    = bundle.get("model") if isinstance(bundle, dict) else bundle
                trained_cols = bundle.get("feature_cols", []) if isinstance(bundle, dict) else []
                if trained_cols and all(c in features_data.columns for c in trained_cols) and TARGET_COL in features_data.columns:
                    X_all  = features_data[trained_cols].values
                    y_true = features_data[TARGET_COL].values
                    proba_all = model_obj.predict_proba(X_all)[:, 1]
                    y_pred    = (proba_all >= 0.5).astype(int)
                    cm_fig = create_confusion_matrix(y_true, y_pred, model_key.upper())
                    if cm_fig:
                        st.plotly_chart(cm_fig, use_container_width=True)
                    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
                    acc = accuracy_score(y_true, y_pred)
                    f1  = f1_score(y_true, y_pred, zero_division=0)
                    auc = roc_auc_score(y_true, proba_all)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Accuracy", f"{acc*100:.1f}%")
                    c2.metric("F1 Score", f"{f1:.3f}")
                    c3.metric("ROC-AUC",  f"{auc:.3f}")
                else:
                    st.info("Feature columns not available — rebuild features and retrain.")
            except Exception as ex:
                st.warning(f"Could not generate confusion matrix: {ex}")
        else:
            st.info("Load a model and feature data first.")
    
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


# Tab 5: Ensemble Analysis
with tab5:
   
    _ens_metrics_placeholder = st.empty()
    st.header("🤝 Ensemble Model Analysis")
    st.markdown("""
    This tab combines all three models (RF, LSTM, LogReg) into a weighted ensemble.
    Results here are **independent of the sidebar model selector** — changing RF/LSTM/LogReg
    in the sidebar will not affect this tab.
    """)

    from src.trading.backtester import run_backtest, compute_drawdown, compute_sharpe, compute_trade_stats

    # Ensemble-only controls
    ec_col1, ec_col2, ec_col3 = st.columns(3)
    with ec_col1:
        ens_ticker = st.selectbox(
            "📈 Ticker",
            ["AAPL", "GOOGL", "TSLA"],
            index=0,
            key="ens_ticker",
        )
    with ec_col2:
        ens_interval = st.selectbox("Interval", ["1d", "5d"], index=0, key="ens_interval")
    with ec_col3:
        pass  

    ec_col4, ec_col5 = st.columns(2)
    with ec_col4:
        ens_start = st.date_input("Start Date", value=pd.to_datetime("2018-01-01"), key="ens_start").strftime("%Y-%m-%d")
    with ec_col5:
        ens_end = st.date_input("End Date", value=pd.to_datetime("2026-03-01"), key="ens_end").strftime("%Y-%m-%d")

    with st.expander("⚙️ Ensemble Settings", expanded=False):
        col_w1, col_w2, col_w3 = st.columns(3)
        with col_w1:
            rf_w = st.slider("RF weight", 0.0, 1.0, 0.5, 0.05, key="ens_rf_w")
        with col_w2:
            lstm_w = st.slider("LSTM weight", 0.0, 1.0, 0.3, 0.05, key="ens_lstm_w")
        with col_w3:
            logreg_w = st.slider("LogReg weight", 0.0, 1.0, 0.2, 0.05, key="ens_logreg_w")
        ens_commission = st.slider("Commission (%)", 0.0, 0.5, 0.1, 0.05, key="ens_comm") / 100.0

        st.markdown("---")
        st.markdown("**🧪 Experimental Filters** *(same as Experimental Lab)*")
        ec1, ec2 = st.columns(2)
        with ec1:
            ens_buy_thr    = st.slider("BUY threshold",  0.40, 0.80, 0.50, 0.01, key="ens_buy_thr")
            ens_sell_thr   = st.slider("SELL threshold", 0.20, 0.60, 0.50, 0.01, key="ens_sell_thr")
            ens_trade_frac = st.slider("Trade size (%)", 1, 30, 10, 1, key="ens_trade_frac") / 100.0
        with ec2:
            ens_atr        = st.slider("ATR stop multiplier", 0.0, 5.0, 0.0, 0.5, key="ens_atr")
            ens_noise      = st.slider("Noise gate threshold", 0.50, 0.70, 0.50, 0.01, key="ens_noise")
            ens_regime     = st.toggle("Regime Guard", value=False, key="ens_regime")
            ens_conf_size  = st.toggle("Confidence Sizing", value=False, key="ens_conf_size")


    # Run button 
    _ens_cfg = f"{ens_ticker}|{ens_interval}|{ens_start}|{ens_end}|{rf_w}|{lstm_w}|{logreg_w}|{ens_commission}|{ens_buy_thr}|{ens_sell_thr}|{ens_trade_frac}|{ens_atr}|{ens_noise}|{ens_regime}|{ens_conf_size}"

    # only reruns when ensemble inputs change
    @st.cache_data(show_spinner=False)
    def run_ensemble(ens_ticker, ens_interval, ens_start, ens_end,
                     rf_w, lstm_w, logreg_w, ens_commission,
                     buy_thr, sell_thr, trade_frac,
                     atr_mult, noise_gate, use_regime, confidence_sizing, _run_count=0):
        import joblib
        from src.features.build_features import FEATURE_COLS
        from src.trading.backtester import run_backtest, compute_drawdown, compute_sharpe, compute_trade_stats

        feat_df = load_processed_features(ens_ticker, ens_start, ens_end, ens_interval)
        if feat_df is None or feat_df.empty:
            
            feat_df = load_processed_features(ens_ticker, "2018-01-01", "2026-03-01", "1d")
        if feat_df is None or feat_df.empty:
            return None, "No feature data found. Run build_features first."

        def _get_proba(model_name):
            bundle = load_model_bundle(ens_ticker, model_name, "", "", "1d")
            if bundle is None:
                return None
            try:
                model = bundle.get("model") if isinstance(bundle, dict) else bundle
                trained_cols = bundle.get("feature_cols", FEATURE_COLS) if isinstance(bundle, dict) else FEATURE_COLS
                if not all(c in feat_df.columns for c in trained_cols):
                    return None
                return model.predict_proba(feat_df[trained_cols].values)[:, 1]
            except Exception as e:
                print(f"  ensemble proba error {model_name}: {e}")
                return None

        probas = {}
        for m in ["rf", "lstm", "logreg"]:
            p = _get_proba(m)
            if p is not None:
                probas[m] = p

        if not probas:
            return None, f"No models loaded for {ens_ticker}. Train models first."

        weights = {"rf": rf_w, "lstm": lstm_w, "logreg": logreg_w}
        combined = sum(probas[m] * weights[m] for m in probas)
        combined /= sum(weights[m] for m in probas)
        probas["ensemble"] = combined

        regime_col = "trend_regime" if use_regime and "trend_regime" in feat_df.columns else ""

        def _bt(proba):
            d, e = run_backtest(
                df=feat_df, proba=proba,
                buy_thr=buy_thr, sell_thr=sell_thr,
                start_cash=10_000.0, trade_frac=trade_frac,
                commission=ens_commission,
                atr_stop_multiplier=atr_mult,
                noise_gate_min_proba=noise_gate,
                regime_col=regime_col,
                confidence_sizing=confidence_sizing,
            )
            ret = e.pct_change()
            mdd, _ = compute_drawdown(e)
            sh = compute_sharpe(ret)
            st = compute_trade_stats(d)
            roi = (e.iloc[-1] - e.iloc[0]) / e.iloc[0]
            return {"roi": float(roi), "sharpe": float(sh), "max_drawdown": float(mdd),
                    "n_trades": st["n_trades"], "win_rate": st["win_rate"]}, d, e

        results, decisions_dfs, equity_curves = {}, {}, {}
        for name, proba in probas.items():
            r, d, e = _bt(proba)
            results[name] = r
            decisions_dfs[name] = d
            equity_curves[name] = e

        return (results, decisions_dfs, equity_curves), None

    # Run button 
    _ens_cfg = f"{ens_ticker}|{ens_interval}|{ens_start}|{ens_end}|{rf_w}|{lstm_w}|{logreg_w}|{ens_commission}|{ens_buy_thr}|{ens_sell_thr}|{ens_trade_frac}|{ens_atr}|{ens_noise}|{ens_regime}|{ens_conf_size}"
    if "ens_applied_cfg" not in st.session_state: st.session_state.ens_applied_cfg = _ens_cfg
    if "ens_run_count" not in st.session_state: st.session_state.ens_run_count = 0
    _ens_changed = (_ens_cfg != st.session_state.ens_applied_cfg)
    if _ens_changed: st.warning("⚠️ Parameters changed — click Run to refresh.")
    if st.button("▶ Run Ensemble", type="primary", disabled=not _ens_changed, key="ens_run_btn"):
        st.session_state.ens_applied_cfg = _ens_cfg
        st.session_state.ens_run_count += 1
        st.rerun()

    with st.spinner("Computing ensemble..."):
        cache_result, err = run_ensemble(
            ens_ticker, ens_interval, ens_start, ens_end,
            rf_w, lstm_w, logreg_w, ens_commission,
            ens_buy_thr, ens_sell_thr, ens_trade_frac,
            ens_atr, ens_noise, ens_regime, ens_conf_size,
            st.session_state.get("ens_run_count", 0),
        )

    if err:
        st.error(err)
        st.warning(f"No data found for **{ens_ticker} / {ens_interval}** ({ens_start} → {ens_end}). Run the pipeline to generate it.")
        if st.button("🚀 Run Pipeline (all 3 models)", type="primary", key="ens_pipeline_btn"):
            import sys
            python = sys.executable
            ok = True
            for m in ["rf", "logreg", "lstm"]:
                st.write(f"Training {m.upper()}...")
                ok = run_pipeline(ens_ticker, m, ens_interval, ens_start, ens_end)
                if not ok:
                    break
            if ok:
                st.rerun()
        st.stop()

    results, decisions_dfs, equity_curves = cache_result

    
    ens_r  = results.get("ensemble", {})
    best_individual = max(
        {k: v for k, v in results.items() if k != "ensemble"},
        key=lambda k: results[k].get("sharpe", 0), default=None
    )
    best_r = results.get(best_individual, {}) if best_individual else {}
    _ens_metrics_placeholder.container().markdown("")  # clear placeholder
    with _ens_metrics_placeholder.container():
        _show_metrics_row(
            label="ensemble",
            config_html=(
                f'🤝 <strong>Ensemble</strong> &nbsp;|&nbsp; {ens_ticker}'
                f' &nbsp;|&nbsp; Weights: RF {rf_w:.0%} / LSTM {lstm_w:.0%} / LogReg {logreg_w:.0%}'
                f' &nbsp;|&nbsp; Commission: {ens_commission*100:.1f}%'
                f' &nbsp;|&nbsp; <em>Δ vs best individual ({best_individual or "—"})</em>'
            ),
            m_roi=ens_r.get("roi", 0),
            m_sharpe=ens_r.get("sharpe", 0),
            m_dd=ens_r.get("max_drawdown", 0),
            m_trades=ens_r.get("n_trades", 0),
            m_winrate=ens_r.get("win_rate", 0),
            b_roi=best_r.get("roi"),
            b_sharpe=best_r.get("sharpe"),
            b_dd=best_r.get("max_drawdown"),
            b_trades=best_r.get("n_trades"),
            b_winrate=best_r.get("win_rate"),
            color="#FF9800", bg="#fff8e1",
        )

    display_names = {
        "rf": "Random Forest", "lstm": "LSTM",
        "logreg": "Logistic Regression", "ensemble": "Ensemble",
    }
    colors = {"rf": "#2196F3", "lstm": "#FF9800", "logreg": "#4CAF50", "ensemble": "#E91E63"}
    line_styles = {"rf": "solid", "lstm": "dot", "logreg": "dash", "ensemble": "solid"}
    widths = {"rf": 1.5, "lstm": 1.5, "logreg": 1.5, "ensemble": 3}

    # ── Metrics cards ─────────────────────────────────────────────────────────
    st.subheader("📊 Individual vs Ensemble Performance")
    cols = st.columns(len(results))
    for col, (name, r) in zip(cols, results.items()):
        with col:
            border = "border: 2px solid #1f77b4;" if name == "ensemble" else ""
            st.markdown(f'<div style="background:#f0f4ff;padding:0.8rem;border-radius:8px;{border}">', unsafe_allow_html=True)
            st.markdown(f"**{display_names[name]}**")
            roi_color = "green" if r["roi"] > 0 else "red"
            st.markdown(f"ROI: <span style='color:{roi_color};font-weight:bold'>{r['roi']*100:.1f}%</span>", unsafe_allow_html=True)
            st.markdown(f"Sharpe: **{r['sharpe']:.2f}**")
            st.markdown(f"Max DD: **{r['max_drawdown']*100:.1f}%**")
            st.markdown(f"Trades: **{r['n_trades']}**")
            st.markdown(f"Win Rate: **{r['win_rate']*100:.1f}%**")
            st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # Equity curves 
    st.subheader("📈 Equity Curves — All Models vs Ensemble")
    fig_eq = go.Figure()
    for name, eq in equity_curves.items():
        fig_eq.add_trace(go.Scatter(
            y=eq.values, mode="lines", name=display_names[name],
            line=dict(color=colors[name], dash=line_styles[name], width=widths[name]),
        ))
    fig_eq.update_layout(xaxis_title="Time Steps", yaxis_title="Portfolio Value ($)",
                         hovermode="x unified", height=400,
                         legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig_eq, use_container_width=True)

    # Deep dive charts
    st.subheader("🤝 Ensemble Deep Dive")
    col1, col2 = st.columns(2)

    with col1:
        ens_preds = decisions_dfs["ensemble"]["Prediction"].astype(float)
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(x=ens_preds, nbinsx=30, marker_color="#E91E63", opacity=0.7))
        fig_hist.add_vline(x=0.5, line_dash="dash", line_color="black", annotation_text="Threshold")
        fig_hist.update_layout(title="Ensemble Prediction Distribution",
                               xaxis_title="Probability (p_up)", yaxis_title="Frequency", height=350)
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        fig_dd = go.Figure()
        for name, eq in equity_curves.items():
            dd = (eq - eq.expanding().max()) / eq.expanding().max() * 100
            fig_dd.add_trace(go.Scatter(y=dd.values, mode="lines", name=display_names[name],
                                        line=dict(color=colors[name], dash=line_styles[name], width=widths[name])))
        fig_dd.update_layout(title="Drawdown Comparison (%)", xaxis_title="Time Steps",
                             yaxis_title="Drawdown (%)", hovermode="x unified", height=350)
        st.plotly_chart(fig_dd, use_container_width=True)

    # Signals summary
    st.subheader("🎯 Ensemble Trading Signals")
    ens_decisions = decisions_dfs["ensemble"]
    ac = ens_decisions["Action"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("BUY signals", int(ac.get("BUY", 0)))
    c2.metric("SELL signals", int(ac.get("SELL", 0)))
    c3.metric("HOLD signals", int(ac.get("HOLD", 0)))

    recent = ens_decisions[ens_decisions["Action"].isin(["BUY", "SELL"])].tail(10)
    if not recent.empty:
        st.dataframe(recent[["Time", "Action", "Price", "Prediction", "Cash", "Equity"]], use_container_width=True)

    # Summary table
    st.subheader("📋 Full Comparison Table")
    summary_df = pd.DataFrame([{
        "Model": display_names[n],
        "ROI (%)": f"{r['roi']*100:.2f}",
        "Sharpe": f"{r['sharpe']:.3f}",
        "Max Drawdown (%)": f"{r['max_drawdown']*100:.2f}",
        "Trades": r["n_trades"],
        "Win Rate (%)": f"{r['win_rate']*100:.1f}",
    } for n, r in results.items()])
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="📥 Download Ensemble Trade History",
        data=ens_decisions.to_csv(index=False),
        file_name=f"{ens_ticker}_ensemble_decisions.csv",
        mime="text/csv",
    )

    # ML Classification Metrics
    st.subheader("🎯 ML Classification Metrics")
    st.caption("Accuracy, Precision, Recall, F1 and ROC-AUC for each model vs ground truth labels.")
    try:
        import joblib as _jl
        from pathlib import Path as _P
        from sklearn.metrics import accuracy_score as _acc, precision_score as _prec, recall_score as _rec, f1_score as _f1, roc_auc_score as _auc
        from src.features.build_features import TARGET_COL as _TC, FEATURE_COLS as _FC
        _mdir = _P("data/results/models")
        _feat2 = load_processed_features(ens_ticker, "2018-01-01", "2026-03-01", "1d")
        if _feat2 is not None and _TC in _feat2.columns:
            _yt = _feat2[_TC].values
            _ml_rows = []
            _dnames = {"rf": "Random Forest", "lstm": "LSTM", "logreg": "Logistic Regression", "ensemble": "Ensemble"}
            for _m in ["rf", "lstm", "logreg"]:
                _files = sorted(_mdir.glob(f"{ens_ticker}_{_m}_1d_*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
                if not _files: continue
                _bun = _jl.load(_files[0])
                _mod = _bun.get("model") if isinstance(_bun, dict) else _bun
                _cols = _bun.get("feature_cols", _FC) if isinstance(_bun, dict) else _FC
                if not all(c in _feat2.columns for c in _cols): continue
                _pr = _mod.predict_proba(_feat2[_cols].values)[:, 1]
                _pd = (_pr >= 0.5).astype(int)
                _ml_rows.append({"Model": _dnames[_m], "Accuracy (%)": f"{_acc(_yt,_pd)*100:.2f}", "Precision (%)": f"{_prec(_yt,_pd,zero_division=0)*100:.2f}", "Recall (%)": f"{_rec(_yt,_pd,zero_division=0)*100:.2f}", "F1 (%)": f"{_f1(_yt,_pd,zero_division=0)*100:.2f}", "ROC-AUC": f"{_auc(_yt,_pr):.4f}"})
            # Ensemble row from decisions
            if "ensemble" in decisions_dfs:
                _ep = decisions_dfs["ensemble"]["Prediction"].values
                _epd = (_ep >= 0.5).astype(int)
                _n = min(len(_yt), len(_ep))
                _ml_rows.append({"Model": _dnames["ensemble"], "Accuracy (%)": f"{_acc(_yt[:_n],_epd[:_n])*100:.2f}", "Precision (%)": f"{_prec(_yt[:_n],_epd[:_n],zero_division=0)*100:.2f}", "Recall (%)": f"{_rec(_yt[:_n],_epd[:_n],zero_division=0)*100:.2f}", "F1 (%)": f"{_f1(_yt[:_n],_epd[:_n],zero_division=0)*100:.2f}", "ROC-AUC": f"{_auc(_yt[:_n],_ep[:_n]):.4f}"})
            if _ml_rows:
                st.dataframe(pd.DataFrame(_ml_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No ML metrics — ensure models are trained for this ticker.")
        else:
            st.info("Feature data not found.")
    except Exception as _e:
        st.warning(f"ML metrics error: {_e}")

# Tab 6: Experimental Lab
with tab6:
    st.header("🧪 Experimental Trading Lab")
    _exp_metrics_placeholder = st.empty()
    st.markdown("""
    Adjust experimental filters and instantly see their impact on win rate, ROI, and Sharpe.
    All filters stack — enable any combination to find the optimal configuration.
    """)

    from src.trading.backtester import (
        run_backtest, compute_drawdown, compute_sharpe,
        compute_trade_stats,
    )
    from src.features.build_features import FEATURE_COLS

    @st.cache_data(show_spinner=False)
    def run_experiment(
        exp_ticker, exp_model, exp_interval, exp_start, exp_end,
        buy_thr, sell_thr, trade_frac, commission,
        atr_mult, noise_gate, use_regime, confidence_sizing,
    ):
        """Cached experiment runner — only reruns when inputs change."""
        import joblib

        feat_df = load_processed_features(exp_ticker, exp_start, exp_end, exp_interval)
        if feat_df is None or feat_df.empty:
            feat_df = load_processed_features(exp_ticker, "2018-01-01", "2026-03-01", "1d")
        if feat_df is None or feat_df.empty:
            return None, "No feature data found."

        bundle = load_model_bundle(exp_ticker, exp_model, "", "", exp_interval)
        if bundle is None:
            bundle = load_model_bundle(exp_ticker, exp_model, "", "", "1d")
        if bundle is None:
            return None, f"No {exp_model} model found for {exp_ticker}."

        try:
            model = bundle.get("model") if isinstance(bundle, dict) else bundle
            trained_cols = bundle.get("feature_cols", FEATURE_COLS) if isinstance(bundle, dict) else FEATURE_COLS
            if not all(c in feat_df.columns for c in trained_cols):
                return None, "Feature mismatch — rebuild features."
            proba = model.predict_proba(feat_df[trained_cols].values)[:, 1]
        except Exception as e:
            return None, f"Prediction error: {e}"

        regime_col = "trend_regime" if use_regime and "trend_regime" in feat_df.columns else ""

        decisions_df, equity_curve = run_backtest(
            df=feat_df, proba=proba,
            buy_thr=buy_thr, sell_thr=sell_thr,
            start_cash=10_000.0, trade_frac=trade_frac,
            commission=commission,
            atr_stop_multiplier=atr_mult,
            noise_gate_min_proba=noise_gate,
            regime_col=regime_col,
            confidence_sizing=confidence_sizing,
        )

        returns = equity_curve.pct_change()
        max_dd, _ = compute_drawdown(equity_curve)
        sharpe = compute_sharpe(returns)
        stats = compute_trade_stats(decisions_df)
        roi = (equity_curve.iloc[-1] - equity_curve.iloc[0]) / equity_curve.iloc[0]

        return {
            "roi": float(roi),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_dd),
            "n_trades": stats["n_trades"],
            "win_rate": stats["win_rate"],
            "decisions": decisions_df,
            "equity": equity_curve,
            "proba": proba,
        }, None

    # Controls
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("⚙️ Configuration")

        exp_ticker   = st.selectbox("Ticker", ["AAPL", "GOOGL", "TSLA"], key="exp_ticker")
        exp_model    = st.selectbox("Base Model", ["rf", "lstm", "logreg"],
                                    format_func=lambda x: {"rf":"Random Forest","lstm":"LSTM","logreg":"Logistic Regression"}[x],
                                    key="exp_model")
        exp_interval = st.selectbox("Interval", ["1d", "5d"], index=0, key="exp_interval")
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            exp_start = st.date_input("Start", value=pd.to_datetime("2018-01-01"), key="exp_start").strftime("%Y-%m-%d")
        with exp_col2:
            exp_end   = st.date_input("End",   value=pd.to_datetime("2026-03-01"), key="exp_end").strftime("%Y-%m-%d")

        st.markdown("---")
        st.markdown("**1. Trading Thresholds**")
        exp_buy_thr  = st.slider("BUY threshold",  0.40, 0.80, 0.50, 0.01, key="exp_buy")
        exp_sell_thr = st.slider("SELL threshold", 0.20, 0.60, 0.50, 0.01, key="exp_sell")
        exp_trade_frac = st.slider("Trade size (% of cash)", 1, 30, 10, 1, key="exp_frac") / 100.0
        exp_commission = st.slider("Commission (%)", 0.0, 0.5, 0.1, 0.05, key="exp_comm") / 100.0

        st.markdown("---")
        st.markdown("**2. Volatility-Adjusted Exit (ATR Stop)**")
        st.caption("Automatically exits if price drops N × ATR below entry. 0 = disabled.")
        exp_atr = st.slider("ATR multiplier", 0.0, 5.0, 0.0, 0.5, key="exp_atr")

        st.markdown("---")
        st.markdown("**3. Noise Gate (Efficiency Filter)**")
        st.caption("Only trade when model confidence > threshold. Filters weak signals.")
        exp_noise = st.slider("Min confidence threshold", 0.50, 0.70, 0.50, 0.01, key="exp_noise")

        st.markdown("---")
        st.markdown("**4. Regime Guard (Trend Filter)**")
        st.caption("Only BUY when price is above its 200-day MA (bull regime).")
        exp_regime = st.toggle("Enable Regime Guard", value=False, key="exp_regime")

        st.markdown("---")
        st.markdown("**5. Confidence-Based Position Sizing**")
        st.caption("Bet more when model is highly confident, less when uncertain.")
        exp_conf_size = st.toggle("Enable Confidence Sizing", value=False, key="exp_conf_size")


    # Run baseline + experiment
    _exp_cfg = f"{exp_ticker}|{exp_model}|{exp_interval}|{exp_start}|{exp_end}|{exp_buy_thr}|{exp_sell_thr}|{exp_trade_frac}|{exp_commission}|{exp_atr}|{exp_noise}|{exp_regime}|{exp_conf_size}"
    if "exp_applied_cfg" not in st.session_state:
        st.session_state.exp_applied_cfg = _exp_cfg
    _exp_changed = (_exp_cfg != st.session_state.exp_applied_cfg)
    if _exp_changed:
        st.warning("⚠️ Parameters changed — click Run to refresh.")
    if st.button("▶ Run Experiment", type="primary", disabled=not _exp_changed, key="exp_run_btn"):
        run_experiment.clear()
        st.session_state.exp_applied_cfg = _exp_cfg
        st.rerun()

    with col_right:
        # Baseline (no filters)
        baseline, err_b = run_experiment(
            exp_ticker, exp_model, exp_interval, exp_start, exp_end,
            0.50, 0.50, 0.10, exp_commission,
            0.0, 0.50, False, False,
        )
        # Experiment (with filters)
        experiment, err_e = run_experiment(
            exp_ticker, exp_model, exp_interval, exp_start, exp_end,
            exp_buy_thr, exp_sell_thr, exp_trade_frac, exp_commission,
            exp_atr, exp_noise, exp_regime, exp_conf_size,
        )

        if err_b or err_e:
            st.error(err_b or err_e)
            st.warning(f"No data for **{exp_ticker} / {exp_model.upper()} / {exp_interval}** ({exp_start} → {exp_end}).")
            if st.button("🚀 Run Pipeline", type="primary", key="exp_pipeline_btn"):
                ok = run_pipeline(exp_ticker, exp_model, exp_interval, exp_start, exp_end)
                if ok:
                    st.rerun()
            st.stop()

        # Fill tab metrics row 
        with _exp_metrics_placeholder.container():
            _show_metrics_row(
                label="experiment",
                config_html=(
                    f'🧪 <strong>Experiment</strong> &nbsp;|&nbsp; {exp_ticker} / {exp_model.upper()}'
                    f' &nbsp;|&nbsp; BUY≥{exp_buy_thr:.2f} SELL≤{exp_sell_thr:.2f}'
                    f' &nbsp;|&nbsp; Size {exp_trade_frac*100:.0f}%'
                    + (f' &nbsp;|&nbsp; ATR×{exp_atr}' if exp_atr > 0 else '')
                    + (f' &nbsp;|&nbsp; Noise gate {exp_noise:.2f}' if exp_noise > 0.50 else '')
                    + (' &nbsp;|&nbsp; Regime guard' if exp_regime else '')
                    + (' &nbsp;|&nbsp; Conf sizing' if exp_conf_size else '')
                    + f' &nbsp;|&nbsp; <em>Δ vs baseline</em>'
                ),
                m_roi=experiment["roi"],
                m_sharpe=experiment["sharpe"],
                m_dd=experiment["max_drawdown"],
                m_trades=experiment["n_trades"],
                m_winrate=experiment["win_rate"],
                b_roi=baseline["roi"],
                b_sharpe=baseline["sharpe"],
                b_dd=baseline["max_drawdown"],
                b_trades=baseline["n_trades"],
                b_winrate=baseline["win_rate"],
                color="#E91E63", bg="#fce4ec",
            )

       
        st.subheader("📊 Baseline vs Experiment")
        st.caption("Baseline = 0.5 threshold, no filters. Experiment = your settings above.")

        metrics_cols = st.columns(5)
        metric_defs = [
            ("ROI", "roi", lambda v: f"{v*100:.1f}%"),
            ("Sharpe", "sharpe", lambda v: f"{v:.3f}"),
            ("Max DD", "max_drawdown", lambda v: f"{v*100:.1f}%"),
            ("Trades", "n_trades", lambda v: str(v)),
            ("Win Rate", "win_rate", lambda v: f"{v*100:.1f}%"),
        ]
        for col, (label, key, fmt) in zip(metrics_cols, metric_defs):
            base_val = baseline[key]
            exp_val  = experiment[key]
            delta_val = exp_val - base_val
            # For drawdown, negative delta is good
            if key == "max_drawdown":
                delta_color = "normal" if delta_val > 0 else "inverse"
            else:
                delta_color = "normal" if delta_val >= 0 else "inverse"
            col.metric(
                label=f"{label}",
                value=fmt(exp_val),
                delta=f"{'+' if delta_val >= 0 else ''}{fmt(delta_val)} vs baseline",
                delta_color=delta_color,
            )

        st.divider()

        # Equity curve comparison
        st.subheader("📈 Equity Curve: Baseline vs Experiment")
        fig_exp = go.Figure()
        fig_exp.add_trace(go.Scatter(
            y=baseline["equity"].values, mode="lines",
            name="Baseline", line=dict(color="#9E9E9E", width=2, dash="dash"),
        ))
        fig_exp.add_trace(go.Scatter(
            y=experiment["equity"].values, mode="lines",
            name="Experiment", line=dict(color="#E91E63", width=2.5),
        ))
        fig_exp.update_layout(
            xaxis_title="Time Steps", yaxis_title="Portfolio Value ($)",
            hovermode="x unified", height=350,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_exp, use_container_width=True)

        # Drawdown comparison
        col_dd, col_dist = st.columns(2)

        with col_dd:
            fig_dd = go.Figure()
            for label, eq, color, fill in [
                ("Baseline",   baseline["equity"],   "#9E9E9E", "rgba(158,158,158,0.15)"),
                ("Experiment", experiment["equity"], "#E91E63", "rgba(233,30,99,0.15)"),
            ]:
                dd = (eq - eq.expanding().max()) / eq.expanding().max() * 100
                fig_dd.add_trace(go.Scatter(
                    y=dd.values, mode="lines", name=label,
                    line=dict(color=color, width=1.5),
                    fill="tozeroy", fillcolor=fill,
                ))
            fig_dd.update_layout(title="Drawdown (%)", height=300,
                                 xaxis_title="Steps", yaxis_title="DD %")
            st.plotly_chart(fig_dd, use_container_width=True)

        with col_dist:
            # Prediction distribution with threshold lines
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=experiment["proba"], nbinsx=40,
                marker_color="#E91E63", opacity=0.6, name="Predictions",
            ))
            fig_dist.add_vline(x=exp_buy_thr,  line_dash="dash", line_color="green",
                               annotation_text=f"BUY {exp_buy_thr:.2f}")
            fig_dist.add_vline(x=exp_sell_thr, line_dash="dash", line_color="red",
                               annotation_text=f"SELL {exp_sell_thr:.2f}")
            if exp_noise > 0.50:
                fig_dist.add_vline(x=exp_noise, line_dash="dot", line_color="orange",
                                   annotation_text=f"Noise gate {exp_noise:.2f}")
            fig_dist.update_layout(title="Prediction Distribution", height=300,
                                   xaxis_title="p_up", yaxis_title="Count")
            st.plotly_chart(fig_dist, use_container_width=True)

        # Action breakdown
        st.subheader("🎯 Trade Action Breakdown")
        col_b, col_e = st.columns(2)
        for col, label, data in [(col_b, "Baseline", baseline), (col_e, "Experiment", experiment)]:
            with col:
                ac = data["decisions"]["Action"].value_counts()
                st.markdown(f"**{label}**")
                c1, c2, c3 = st.columns(3)
                c1.metric("BUY",  int(ac.get("BUY",  0)))
                c2.metric("SELL", int(ac.get("SELL", 0)))
                c3.metric("HOLD", int(ac.get("HOLD", 0)))

        # Filter explanation
        st.divider()
        st.subheader("📖 What Each Filter Does")
        with st.expander("Click to expand explanations", expanded=False):
            st.markdown("""
**1. Trading Thresholds**
- BUY threshold: model must predict p_up ≥ this value to trigger a buy. Higher = more selective, fewer trades, higher precision.
- SELL threshold: model must predict p_up ≤ this value to trigger a sell. Lower = more selective exits.
- Widening the gap between BUY and SELL creates a larger HOLD zone — the model only acts on strong signals.

**2. Volatility-Adjusted Exit (ATR Stop)**
- ATR (Average True Range) measures how much the price typically moves per day.
- If price drops more than N × ATR below your entry price, the position is automatically closed.
- Higher multiplier = wider stop = fewer premature exits but larger potential losses.
- Example: ATR=2.0 on AAPL with ATR=$3 → stop at $6 below entry.

**3. Noise Gate (Efficiency Filter)**
- The model outputs probabilities between 0 and 1. Values near 0.5 mean "I'm not sure."
- The noise gate ignores signals where |p - 0.5| is too small — only acts on confident predictions.
- Example: gate=0.55 means only trade when p_up > 0.55 (BUY) or p_up < 0.45 (SELL).
- Effect: fewer trades, higher win rate, but may miss some profitable moves.

**4. Regime Guard (Trend Filter)**
- Uses the 200-day moving average as a bull/bear regime indicator.
- When price is below the 200-day MA (bear regime), BUY signals are suppressed.
- Prevents buying into downtrends — one of the most effective risk filters in practice.
- Effect: significantly reduces drawdown during bear markets at the cost of some bull market gains.

**5. Confidence-Based Position Sizing**
- Instead of always trading 10% of cash, scales the trade size by signal strength.
- Strong signal (p=0.70) → larger position. Weak signal (p=0.52) → smaller position.
- Range: 50% to 150% of base trade size.
- Effect: improves risk-adjusted returns by concentrating capital on high-conviction trades.
            """)

# Tab 7: LSTM Lookback Comparison
with tab7:
    st.header("🔭 LSTM Lookback Window Comparison")
    _lb_metrics_placeholder = st.empty()
    st.markdown("""
    Compare LSTM models trained with different lookback windows (seq_len).
    Each model sees a different amount of historical context before making a prediction.
    - **20 days** — ~1 month, captures short-term momentum
    - **40 days** — ~2 months, balances recency and context
    - **60 days** — ~3 months, captures medium-term trends

    Train these models first:
    ```
    python -m src.models.train_lstm_lookback --ticker AAPL --start 2018-01-01 --end 2026-03-01
    ```
    """)

    from src.trading.backtester import run_backtest, compute_drawdown, compute_sharpe, compute_trade_stats

    @st.cache_data(show_spinner=False)
    def run_lookback_comparison(lb_ticker, lb_interval, lb_start, lb_end, seq_lens, commission):
        import joblib
        from pathlib import Path
        from src.features.build_features import FEATURE_COLS

        feat_df = load_processed_features(lb_ticker, lb_start, lb_end, lb_interval)
        if feat_df is None or feat_df.empty:
            feat_df = load_processed_features(lb_ticker, "2018-01-01", "2026-03-01", "1d")
        if feat_df is None or feat_df.empty:
            return None, "No feature data found."

        models_dir = Path("data/results/models")
        results = {}

        for seq_len in seq_lens:
            pattern = f"{lb_ticker}_lstm_seq{seq_len}_{lb_interval}_*.joblib"
            files = sorted(models_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if not files:
                # fallback to 1d
                pattern = f"{lb_ticker}_lstm_seq{seq_len}_1d_*.joblib"
                files = sorted(models_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if not files:
                results[seq_len] = None
                continue

            try:
                bundle = joblib.load(files[0])
                model = bundle.get("model") if isinstance(bundle, dict) else bundle
                trained_cols = bundle.get("feature_cols", FEATURE_COLS) if isinstance(bundle, dict) else FEATURE_COLS
                if not all(c in feat_df.columns for c in trained_cols):
                    results[seq_len] = None
                    continue

                proba = model.predict_proba(feat_df[trained_cols].values)[:, 1]

                d, e = run_backtest(
                    df=feat_df, proba=proba,
                    buy_thr=0.5, sell_thr=0.5,
                    start_cash=10_000.0, trade_frac=0.10,
                    commission=commission,
                )
                ret = e.pct_change()
                mdd, _ = compute_drawdown(e)
                sh = compute_sharpe(ret)
                st_stats = compute_trade_stats(d)
                roi = (e.iloc[-1] - e.iloc[0]) / e.iloc[0]

                # Load stored metrics from bundle
                stored_auc = bundle.get("auc", None) if isinstance(bundle, dict) else None
                stored_acc = bundle.get("accuracy", None) if isinstance(bundle, dict) else None
                stored_f1  = bundle.get("f1", None) if isinstance(bundle, dict) else None

                results[seq_len] = {
                    "roi": float(roi), "sharpe": float(sh),
                    "max_drawdown": float(mdd),
                    "n_trades": st_stats["n_trades"],
                    "win_rate": st_stats["win_rate"],
                    "auc": stored_auc, "accuracy": stored_acc, "f1": stored_f1,
                    "equity": e, "decisions": d, "proba": proba,
                }
            except Exception as ex:
                print(f"  lookback seq{seq_len} error: {ex}")
                results[seq_len] = None

        return results, None

    # Controls
    lb_col1, lb_col2, lb_col3 = st.columns(3)
    with lb_col1:
        lb_ticker   = st.selectbox("Ticker", ["AAPL", "GOOGL", "TSLA"], key="lb_ticker")
    with lb_col2:
        lb_interval = st.selectbox("Interval", ["1d", "5d"], index=0, key="lb_interval")
    with lb_col3:
        lb_commission = st.slider("Commission (%)", 0.0, 0.5, 0.1, 0.05, key="lb_comm") / 100.0

    lb_col4, lb_col5 = st.columns(2)
    with lb_col4:
        lb_start = st.date_input("Start Date", value=pd.to_datetime("2018-01-01"), key="lb_start").strftime("%Y-%m-%d")
    with lb_col5:
        lb_end   = st.date_input("End Date",   value=pd.to_datetime("2026-03-01"), key="lb_end").strftime("%Y-%m-%d")


    seq_lens = [20, 40, 60]

    # Run button for LSTM Lookback 
    _lb_cfg = f"{lb_ticker}|{lb_interval}|{lb_start}|{lb_end}|{lb_commission}"
    if "lb_applied_cfg" not in st.session_state:
        st.session_state.lb_applied_cfg = _lb_cfg
    _lb_changed = (_lb_cfg != st.session_state.lb_applied_cfg)
    if _lb_changed:
        st.warning("⚠️ Parameters changed — click Run to refresh.")
    if st.button("▶ Run Lookback", type="primary", disabled=not _lb_changed, key="lb_run_btn"):
        run_lookback_comparison.clear()
        st.session_state.lb_applied_cfg = _lb_cfg
        st.rerun()

    with st.spinner("Loading lookback models..."):
        lb_results, lb_err = run_lookback_comparison(lb_ticker, lb_interval, lb_start, lb_end, seq_lens, lb_commission)

    if lb_err:
        st.error(lb_err)
        st.warning(f"No feature data for **{lb_ticker} / {lb_interval}** ({lb_start} → {lb_end}).")
        if st.button("🚀 Run Pipeline + Train Lookback Models", type="primary", key="lb_pipeline_btn"):
            import sys
            python = sys.executable
            
            ok = run_pipeline(lb_ticker, "lstm", lb_interval, lb_start, lb_end)
            if ok:
                
                ok = run_pipeline(
                    lb_ticker, "lstm", lb_interval, lb_start, lb_end,
                    extra_steps=[(
                        f"🔭 Training LSTM lookback windows (20/40/60)",
                        [python, "-m", "src.models.train_lstm_lookback",
                         "--ticker", lb_ticker, "--start", lb_start, "--end", lb_end,
                         "--interval", lb_interval, "--seq_lens", "20", "40", "60"],
                    )]
                )
            if ok:
                st.rerun()
        st.stop()

    available = {k: v for k, v in lb_results.items() if v is not None}
    if not available:
        st.warning(f"No lookback models found for {lb_ticker}. Run the pipeline above to train them.")
        if st.button("🚀 Train Lookback Models", type="primary", key="lb_train_btn"):
            import sys
            python = sys.executable
            ok = run_pipeline(
                lb_ticker, "lstm", lb_interval, lb_start, lb_end,
                extra_steps=[(
                    "🔭 Training LSTM lookback windows (20/40/60)",
                    [python, "-m", "src.models.train_lstm_lookback",
                     "--ticker", lb_ticker, "--start", lb_start, "--end", lb_end,
                     "--interval", lb_interval, "--seq_lens", "20", "40", "60"],
                )]
            )
            if ok:
                st.rerun()
        st.stop()

    # Fill tab metrics row 
    if available:
        best_seq  = max(available, key=lambda k: available[k]["sharpe"])
        best_r  = available[best_seq]
        base_r  = available[min(available)]  # shortest window as baseline
        with _lb_metrics_placeholder.container():
            _show_metrics_row(
                label="lookback",
                config_html=(
                    f'🔭 <strong>LSTM Lookback</strong> &nbsp;|&nbsp; {lb_ticker}'
                    f' &nbsp;|&nbsp; Windows tested: {", ".join(str(k)+"d" for k in sorted(available))}'
                    f' &nbsp;|&nbsp; Best: <strong>{best_seq}-day</strong>'
                    f' &nbsp;|&nbsp; <em>Δ vs {min(available)}-day baseline</em>'
                ),
                m_roi=best_r["roi"],
                m_sharpe=best_r["sharpe"],
                m_dd=best_r["max_drawdown"],
                m_trades=best_r["n_trades"],
                m_winrate=best_r["win_rate"],
                b_roi=base_r["roi"],
                b_sharpe=base_r["sharpe"],
                b_dd=base_r["max_drawdown"],
                b_trades=base_r["n_trades"],
                b_winrate=base_r["win_rate"],
                color="#4CAF50", bg="#e8f5e9",
            )

    colors_lb = {20: "#2196F3", 40: "#FF9800", 60: "#4CAF50"}

    # ── Model quality metrics ─────────────────────────────────────────────────
    st.subheader("🎯 Model Quality (Test Set)")
    q_cols = st.columns(len(available))
    for col, (seq_len, r) in zip(q_cols, available.items()):
        with col:
            st.markdown(f"**seq_len = {seq_len} days**")
            if r["auc"] is not None:
                st.metric("AUC",      f"{r['auc']:.4f}")
                st.metric("Accuracy", f"{r['accuracy']*100:.1f}%")
                st.metric("F1",       f"{r['f1']:.4f}")
            else:
                st.info("Metrics not stored in bundle")

    st.divider()

    # Trading performance metrics
    st.subheader("💹 Trading Performance")
    t_cols = st.columns(len(available))
    for col, (seq_len, r) in zip(t_cols, available.items()):
        with col:
            st.markdown(f"**{seq_len}-day window**")
            roi_color = "green" if r["roi"] > 0 else "red"
            st.markdown(f"ROI: <span style='color:{roi_color};font-weight:bold'>{r['roi']*100:.1f}%</span>", unsafe_allow_html=True)
            st.markdown(f"Sharpe: **{r['sharpe']:.3f}**")
            st.markdown(f"Max DD: **{r['max_drawdown']*100:.1f}%**")
            st.markdown(f"Win Rate: **{r['win_rate']*100:.1f}%**")
            st.markdown(f"Trades: **{r['n_trades']}**")

    st.divider()

    # Equity curves
    st.subheader("📈 Equity Curves by Lookback Window")
    fig_lb_eq = go.Figure()
    for seq_len, r in available.items():
        fig_lb_eq.add_trace(go.Scatter(
            y=r["equity"].values, mode="lines",
            name=f"{seq_len}-day window",
            line=dict(color=colors_lb[seq_len], width=2),
        ))
    fig_lb_eq.update_layout(
        xaxis_title="Time Steps", yaxis_title="Portfolio Value ($)",
        hovermode="x unified", height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_lb_eq, use_container_width=True)

    # Prediction distributions 
    st.subheader("📊 Prediction Confidence Distribution")
    fig_lb_dist = go.Figure()
    for seq_len, r in available.items():
        fig_lb_dist.add_trace(go.Histogram(
            x=r["proba"], nbinsx=40, name=f"{seq_len}-day",
            marker_color=colors_lb[seq_len], opacity=0.5,
        ))
    fig_lb_dist.add_vline(x=0.5, line_dash="dash", line_color="black", annotation_text="0.5 threshold")
    fig_lb_dist.update_layout(
        barmode="overlay",
        title="Wider distribution = more confident predictions",
        xaxis_title="p_up", yaxis_title="Count", height=350,
    )
    st.plotly_chart(fig_lb_dist, use_container_width=True)

    # Drawdown comparison 
    st.subheader("📉 Drawdown Comparison")
    fig_lb_dd = go.Figure()
    for seq_len, r in available.items():
        eq = r["equity"]
        dd = (eq - eq.expanding().max()) / eq.expanding().max() * 100
        fig_lb_dd.add_trace(go.Scatter(
            y=dd.values, mode="lines", name=f"{seq_len}-day",
            line=dict(color=colors_lb[seq_len], width=1.5),
        ))
    fig_lb_dd.update_layout(
        xaxis_title="Time Steps", yaxis_title="Drawdown (%)",
        hovermode="x unified", height=300,
    )
    st.plotly_chart(fig_lb_dd, use_container_width=True)

    # Summary table 
    st.subheader("📋 Full Comparison Table")
    lb_rows = []
    for seq_len, r in available.items():
        lb_rows.append({
            "Lookback (days)": seq_len,
            "AUC": f"{r['auc']:.4f}" if r["auc"] else "N/A",
            "Accuracy (%)": f"{r['accuracy']*100:.1f}" if r["accuracy"] else "N/A",
            "F1": f"{r['f1']:.4f}" if r["f1"] else "N/A",
            "ROI (%)": f"{r['roi']*100:.2f}",
            "Sharpe": f"{r['sharpe']:.3f}",
            "Max DD (%)": f"{r['max_drawdown']*100:.2f}",
            "Win Rate (%)": f"{r['win_rate']*100:.1f}",
            "Trades": r["n_trades"],
        })
    st.dataframe(pd.DataFrame(lb_rows), use_container_width=True, hide_index=True)

    # Insight box 
    st.divider()
    st.subheader("💡 What to Look For")
    st.markdown("""
    | Observation | Interpretation |
    |-------------|---------------|
    | Short window (20) has higher AUC | Model benefits from recent signals, market is momentum-driven |
    | Long window (60) has higher AUC | Model benefits from trend context, market is trend-driven |
    | Short window has higher win rate | Short-term patterns are more predictable for this ticker |
    | Long window has lower drawdown | More context = more conservative, smoother equity curve |
    """)

with tab8:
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
