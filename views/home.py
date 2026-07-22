"""
Streamlit App - Trading Signal Prediction (Buy / Sell / Hold)

How to run:
    pip install streamlit yfinance lightgbm joblib plotly pandas numpy scikit-learn
    streamlit run streamlit_app.py

Folder layout expected:
    trading_app/
    ├── streamlit_app.py        (entrypoint / navigation router)
    ├── views/
    │   ├── home.py              (this file)
    │   └── indicator_guide.py
    └── model_artifacts/
        ├── lgbm_model.txt
        ├── classes.json
        ├── scaler.pkl
        ├── feature_cols.json
        └── config.json
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import lightgbm as lgb
import plotly.graph_objects as go

# ------------------------------------------------------------------
POPULAR_TICKERS = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "TLKM.JK", "ASII.JK", "GOTO.JK"]

# Columns that are absolute price/volume levels — kept for charting (e.g. the
# candlestick overlay), but must NOT be fed to the model: this is a pooled
# multi-ticker model, and absolute price levels aren't comparable across stocks
# with very different price scales (e.g. BBCA ~9,000 vs GOTO ~50).
RAW_LEVEL_COLS = [
    'sma_5', 'sma_10', 'sma_20', 'sma_50',
    'ema_5', 'ema_10', 'ema_20', 'ema_50',
    'bb_upper', 'bb_lower', 'macd', 'macd_signal', 'volume_sma_10',
]


# ------------------------------------------------------------------
# Load model & artifacts
#
# We load the native LightGBM Booster (saved via booster_.save_model()) instead
# of unpickling the sklearn LGBMClassifier wrapper, to avoid version-mismatch
# errors between the training environment (Colab) and the deployment environment.
# ------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    booster = lgb.Booster(model_file="model_artifacts/lgbm_model.txt")
    scaler = joblib.load("model_artifacts/scaler.pkl")
    with open("model_artifacts/feature_cols.json") as f:
        feature_cols = json.load(f)
    with open("model_artifacts/classes.json") as f:
        classes = json.load(f)
    with open("model_artifacts/config.json") as f:
        config = json.load(f)
    return booster, scaler, feature_cols, classes, config


# ------------------------------------------------------------------
# Feature engineering - MUST be identical to the one used in training (notebook
# section 5). This is a pooled, multi-ticker model, so every indicator that would
# otherwise be an absolute price level (SMA, EMA, MACD) is expressed as a
# relative/percentage value instead — that's what makes one model sensible across
# tickers with very different price scales. Raw levels are still computed (used
# for the candlestick chart) but are excluded from the feature set via
# RAW_LEVEL_COLS / feature_cols.json.
# ------------------------------------------------------------------
def add_technical_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()

    for w in [5, 10, 20, 50]:
        sma = d['close'].rolling(w).mean()
        ema = d['close'].ewm(span=w, adjust=False).mean()
        d[f'sma_{w}'] = sma
        d[f'ema_{w}'] = ema
        d[f'price_vs_sma_{w}'] = (d['close'] - sma) / (sma + 1e-9)
        d[f'price_vs_ema_{w}'] = (d['close'] - ema) / (ema + 1e-9)

    delta = d['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    d['rsi_14'] = 100 - (100 / (1 + rs))

    ema12 = d['close'].ewm(span=12, adjust=False).mean()
    ema26 = d['close'].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    d['macd'] = macd
    d['macd_signal'] = macd_signal
    d['macd_pct'] = macd / (d['close'] + 1e-9)
    d['macd_signal_pct'] = macd_signal / (d['close'] + 1e-9)
    d['macd_hist_pct'] = d['macd_pct'] - d['macd_signal_pct']

    sma20 = d['close'].rolling(20).mean()
    std20 = d['close'].rolling(20).std()
    d['bb_upper'] = sma20 + 2 * std20
    d['bb_lower'] = sma20 - 2 * std20
    d['bb_width'] = (d['bb_upper'] - d['bb_lower']) / (sma20 + 1e-9)
    d['bb_pct'] = (d['close'] - d['bb_lower']) / (d['bb_upper'] - d['bb_lower'] + 1e-9)

    d['volatility_10'] = d['close'].pct_change().rolling(10).std()

    d['volume_change'] = d['volume'].pct_change()
    d['volume_sma_10'] = d['volume'].rolling(10).mean()
    d['volume_ratio'] = d['volume'] / (d['volume_sma_10'] + 1e-9)

    for lag in [1, 2, 3, 5]:
        d[f'return_lag_{lag}'] = d['close'].pct_change(lag)

    # Safety cleanup: division-by-zero edge cases (e.g. a day with volume=0) can
    # produce inf/-inf, which dropna() does NOT catch on its own.
    d = d.replace([np.inf, -np.inf], np.nan)

    return d


@st.cache_data(ttl=3600)
def fetch_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    df = df.reset_index()
    df.columns = [c if isinstance(c, str) else c[0] for c in df.columns]
    date_col = "Date" if "Date" in df.columns else "Datetime"
    df = df.rename(columns={date_col: "date", "Open": "open", "High": "high",
                             "Low": "low", "Close": "close", "Volume": "volume"})
    return df[["date", "open", "high", "low", "close", "volume"]].dropna().reset_index(drop=True)


# ------------------------------------------------------------------
# Session state defaults
# ------------------------------------------------------------------
if "ticker" not in st.session_state:
    st.session_state.ticker = "BBCA.JK"
if "auto_run" not in st.session_state:
    st.session_state.auto_run = False


def _select_ticker(t):
    st.session_state.ticker = t
    st.session_state.auto_run = True


# ------------------------------------------------------------------
# Load model artifacts
# ------------------------------------------------------------------
try:
    model, scaler, feature_cols, classes, config = load_artifacts()
    artifacts_ok = True
except FileNotFoundError:
    artifacts_ok = False

# ------------------------------------------------------------------
# Sidebar - "How it works" explainer
# ------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ How it works")
    st.markdown("**1. Pick a ticker**")
    st.caption("Enter any Yahoo Finance ticker, or use a quick-pick button (IDX stocks use the `.JK` suffix).")
    st.markdown("**2. Model reads the chart**")
    st.caption("Recent price/volume history is converted into technical indicators (RSI, MACD, Bollinger Bands, and more).")
    st.markdown("**3. Get a signal**")
    st.caption("The model outputs Buy / Sell / Hold with a confidence score, plus supporting charts for context.")
    st.divider()
    st.caption(
        "📖 See the **Indicator Guide** page (top navigation) for what each "
        "technical indicator means."
    )
    st.divider()
    st.caption(
        "⚠️ For research/educational purposes only — not financial advice. "
        "Always do your own due diligence and manage risk before trading."
    )

# ------------------------------------------------------------------
# Main area
# ------------------------------------------------------------------
st.title("📈 Short-Term Trading Signal Prediction")
st.caption(
    "Buy / Sell / Hold classification model based on technical indicators. "
    "Built for research/educational purposes — not financial advice."
)

if not artifacts_ok:
    st.error(
        "Model artifacts not found. Make sure the 'model_artifacts/' folder "
        "(from the training notebook) is in the same directory as streamlit_app.py."
    )
    st.stop()

# --------------------------------------------------------------
# Prediction Settings (now on the Home page instead of the sidebar)
# --------------------------------------------------------------
st.markdown("### ⚙️ Prediction Settings")

col_ticker, col_period, col_button = st.columns([2, 1, 1])
with col_ticker:
    ticker = st.text_input("Stock ticker", key="ticker")
with col_period:
    period = st.selectbox("Data range", ["6mo", "1y", "2y", "5y"], index=1)
with col_button:
    st.markdown("&nbsp;")  # vertical spacer to align button with the inputs
    run_btn = st.button("Run Prediction", type="primary", use_container_width=True)

st.markdown("**Quick pick**")
qcols = st.columns(len(POPULAR_TICKERS))
for i, t in enumerate(POPULAR_TICKERS):
    qcols[i].button(t, key=f"quick_{t}", on_click=_select_ticker, args=(t,),
                     use_container_width=True)

st.caption(
    f"Model info — Pooled model trained on {len(config.get('tickers', []))} tickers · "
    f"Horizon: {config.get('horizon')} periods ahead · "
    f"Threshold: ±{config.get('threshold', 0) * 100:.1f}% · "
    f"Interval: {config.get('interval')}"
)

st.divider()

should_run = run_btn or st.session_state.auto_run
st.session_state.auto_run = False  # consume the flag so it doesn't loop

if not should_run:
    st.info(
        "Set a ticker above and click **Run Prediction** to get started. "
        "This tool is for research/educational purposes only — always do your own "
        "due diligence and manage risk before trading."
    )
    st.stop()

# --------------------------------------------------------------
# Run prediction
# --------------------------------------------------------------
with st.spinner(f"Fetching data for {ticker}..."):
    raw = fetch_data(ticker, period=period, interval=config.get("interval", "1d"))

if raw.empty:
    st.error("No data found for this ticker. Please double-check the ticker symbol.")
    st.stop()

feat = add_technical_features(raw)
feat_clean = feat.dropna(subset=feature_cols).reset_index(drop=True)

if feat_clean.empty:
    st.warning("Not enough data history to compute all technical indicators.")
    st.stop()

X_latest = feat_clean[feature_cols]
probs = model.predict(X_latest)  # native Booster: returns class-probability matrix directly
pred_idx = probs.argmax(axis=1)
preds = [classes[i] for i in pred_idx]

feat_clean["signal"] = preds
for i, cls in enumerate(classes):
    feat_clean[f"prob_{cls}"] = probs[:, i]
feat_clean["daily_return"] = feat_clean["close"].pct_change()

latest = feat_clean.iloc[-1]

signal_color = {"Buy": "🟢", "Sell": "🔴", "Hold": "🟡"}
st.subheader(f"{ticker} — Latest signal: {signal_color.get(latest['signal'], '')} **{latest['signal']}**")
prob_cols = st.columns(len(classes))
for i, cls in enumerate(classes):
    prob_cols[i].metric(f"Confidence {cls}", f"{latest[f'prob_{cls}']:.1%}")

tab_signal, tab_insights = st.tabs(["📍 Signal & Price", "🔍 Market Insights"])

# ----------------------------------------------------------
# TAB 1: Signal & Price
# ----------------------------------------------------------
with tab_signal:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=feat_clean["date"], y=feat_clean["close"],
                              mode="lines", name="Close", line=dict(color="steelblue")))

    for sig, color in [("Buy", "green"), ("Sell", "red")]:
        sub = feat_clean[feat_clean["signal"] == sig]
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub["close"], mode="markers", name=sig,
            marker=dict(color=color, size=8,
                        symbol="triangle-up" if sig == "Buy" else "triangle-down"),
        ))

    fig.update_layout(title=f"Price & Signals - {ticker}", xaxis_title="Date",
                       yaxis_title="Price", height=500)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View historical data & signals (last 50 rows)"):
        display_cols = ["date", "close", "signal"] + [f"prob_{c}" for c in classes]
        st.dataframe(feat_clean[display_cols].tail(50).sort_values("date", ascending=False))

    st.caption(
        f"The model was trained with a {config.get('horizon')}-period forward horizon, "
        f"threshold return of ±{config.get('threshold', 0) * 100:.1f}%. "
        "This signal is probabilistic, not a guarantee. Always consider risk management."
    )

# ----------------------------------------------------------
# TAB 2: Market Insights
# ----------------------------------------------------------
with tab_insights:
    st.markdown(
        "These charts add context around the current signal — trend structure, "
        "risk regime, and typical seasonal/volume patterns for this ticker."
    )

    st.markdown("#### Candlestick with Moving Averages (last 180 sessions)")
    recent = feat_clean.tail(180)
    fig_candle = go.Figure()
    fig_candle.add_trace(go.Candlestick(
        x=recent["date"], open=recent["open"], high=recent["high"],
        low=recent["low"], close=recent["close"], name="Price",
    ))
    fig_candle.add_trace(go.Scatter(x=recent["date"], y=recent["sma_20"],
                                     mode="lines", name="SMA 20", line=dict(color="blue", width=1.2)))
    fig_candle.add_trace(go.Scatter(x=recent["date"], y=recent["sma_50"],
                                     mode="lines", name="SMA 50", line=dict(color="orange", width=1.2)))
    fig_candle.update_layout(height=450, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_candle, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Rolling 20-Day Annualized Volatility")
        rolling_vol = feat_clean["daily_return"].rolling(20).std() * np.sqrt(252)
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(x=feat_clean["date"], y=rolling_vol,
                                      mode="lines", line=dict(color="darkorange")))
        fig_vol.update_layout(height=350, yaxis_title="Volatility")
        st.plotly_chart(fig_vol, use_container_width=True)
        st.caption("Higher = bigger expected price swings currently. Watch for volatility clustering.")

    with c2:
        st.markdown("#### Drawdown from Running Peak")
        cum_price = (1 + feat_clean["daily_return"].fillna(0)).cumprod()
        drawdown = cum_price / cum_price.cummax() - 1
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=feat_clean["date"], y=drawdown,
                                     mode="lines", fill="tozeroy",
                                     line=dict(color="crimson")))
        fig_dd.update_layout(height=350, yaxis_title="Drawdown")
        st.plotly_chart(fig_dd, use_container_width=True)
        st.caption(f"Max drawdown in this window: {drawdown.min():.2%}")

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("#### Average Return by Day of Week")
        seasonal = feat_clean.copy()
        seasonal["day_of_week"] = seasonal["date"].dt.day_name()
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        dow_return = seasonal.groupby("day_of_week")["daily_return"].mean().reindex(dow_order)
        fig_dow = go.Figure(go.Bar(x=dow_return.index, y=dow_return.values,
                                    marker_color="steelblue"))
        fig_dow.update_layout(height=350, yaxis_title="Avg. Return")
        st.plotly_chart(fig_dow, use_container_width=True)
        st.caption("A mild sanity check, not a strong standalone signal.")

    with c4:
        st.markdown("#### Volume vs. Magnitude of Price Move")
        fig_vol_ret = go.Figure(go.Scatter(
            x=feat_clean["volume"], y=feat_clean["daily_return"].abs(),
            mode="markers", marker=dict(color="purple", size=5, opacity=0.4),
        ))
        fig_vol_ret.update_layout(height=350, xaxis_title="Volume", yaxis_title="|Daily Return|")
        st.plotly_chart(fig_vol_ret, use_container_width=True)
        corr_val = feat_clean["volume"].corr(feat_clean["daily_return"].abs())
        st.caption(f"Correlation (volume vs |return|): {corr_val:.3f}")
