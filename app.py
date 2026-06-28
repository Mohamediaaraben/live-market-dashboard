"""
Market Pulse — Live Multi-Asset AI Forecasting Dashboard
Author: Mohamed Iaaraben | Data Analyst, Columbus OH

Pulls live historical data from Yahoo Finance, trains a short-term
forecasting model (LSTM if TensorFlow is available, otherwise a Ridge
regression fallback), and forecasts the next days WITH an uncertainty
band and honest, test-set error metrics.

Educational / portfolio use only — NOT financial advice.
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    HAS_TF = True
except Exception:
    HAS_TF = False

# ============================ PAGE CONFIG ============================
st.set_page_config(page_title="Market Pulse · Mohamed Iaaraben",
                   page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
  .stApp { background:#0a0908; }
  #MainMenu, footer, header { visibility:hidden; }
  .block-container { padding-top:1.2rem; max-width:1280px; }
  h1,h2,h3 { color:#f5f1e8; font-family:'Segoe UI',sans-serif; }
  .hero { background:linear-gradient(135deg,#1a1814,#241d12);
    border:1px solid #d4af37; border-radius:16px; padding:22px 28px; margin-bottom:14px; }
  .hero h1 { font-size:32px; margin:0;
    background:linear-gradient(90deg,#d4af37,#f0d878);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
  .hero p { color:#a89f8c; margin:5px 0 0; font-size:14px; }
  div[data-testid="stMetric"] { background:#14120e; border:1px solid #2e2a22;
    border-radius:12px; padding:16px 18px; }
  div[data-testid="stMetricValue"] { color:#f0d878; font-weight:800; }
  .tag { display:inline-block; background:#1d1810; color:#f0d878;
    border:1px solid #3a3328; border-radius:20px; padding:3px 12px; font-size:12px; margin:2px; }
  .stTabs [data-baseweb="tab-list"] { gap:6px; }
  .stTabs [data-baseweb="tab"] { background:#14120e; border-radius:8px 8px 0 0;
    color:#a89f8c; padding:8px 18px; }
  .stTabs [aria-selected="true"] { background:#1d1810; color:#f0d878; }
  .badge-up { color:#5fb87a; font-weight:700; }
  .badge-down { color:#e07a5f; font-weight:700; }
</style>
""", unsafe_allow_html=True)

ASSETS = {
    "🥇 Gold (XAU)": "GC=F", "🥈 Silver (XAG)": "SI=F",
    "🛢️ Crude Oil (WTI)": "CL=F", "₿ Bitcoin (BTC)": "BTC-USD",
    "Ξ Ethereum (ETH)": "ETH-USD", "📊 S&P 500": "^GSPC", "💶 EUR/USD": "EURUSD=X",
}
LOOK_BACK = 60

# ============================ DATA & MODEL ============================
@st.cache_data(ttl=1800)
def load_data(ticker, start="2000-01-01"):
    df = yf.download(ticker, start=start, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

def add_indicators(df):
    df = df.copy()
    for w in (20, 50, 200):
        df[f"MA{w}"] = df["Close"].rolling(w).mean()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss)
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    df["ATR"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()
    return df

def make_sequences(scaled, look_back=LOOK_BACK):
    X, y = [], []
    for i in range(look_back, len(scaled)):
        X.append(scaled[i-look_back:i, 0]); y.append(scaled[i, 0])
    return np.array(X), np.array(y)

@st.cache_resource(ttl=3600)
def train_model(ticker, closes_tuple):
    closes = np.array(closes_tuple).reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(closes)
    X, y = make_sequences(scaled)
    split = int(len(X) * 0.85)
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
    used = "Ridge (fast fallback)"; model_obj = None

    if HAS_TF and len(Xtr) > 200:
        try:
            Xtr3 = Xtr.reshape((Xtr.shape[0], Xtr.shape[1], 1))
            Xte3 = Xte.reshape((Xte.shape[0], Xte.shape[1], 1))
            m = Sequential([
                LSTM(50, return_sequences=True, input_shape=(LOOK_BACK, 1)),
                Dropout(0.2), LSTM(50), Dropout(0.2), Dense(1)])
            m.compile(optimizer="adam", loss="mean_squared_error")
            m.fit(Xtr3, ytr, epochs=8, batch_size=32, verbose=0)
            pred_te = m.predict(Xte3, verbose=0).flatten()
            used = "LSTM (TensorFlow)"; model_obj = ("lstm", m)
        except Exception:
            model_obj = None
    if model_obj is None:
        m = Ridge(alpha=1.0); m.fit(Xtr, ytr)
        pred_te = m.predict(Xte); model_obj = ("ridge", m)

    actual = scaler.inverse_transform(yte.reshape(-1, 1)).flatten()
    pred = scaler.inverse_transform(pred_te.reshape(-1, 1)).flatten()
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mape = float(np.mean(np.abs((actual - pred) / actual)) * 100)
    rstd = float(np.std(actual - pred))
    return model_obj, scaler, used, mae, rmse, mape, rstd

def forecast_ahead(model_obj, scaler, closes, days=5):
    kind, m = model_obj
    scaled = scaler.transform(np.array(closes).reshape(-1, 1)).flatten()
    window = list(scaled[-LOOK_BACK:]); preds = []
    for _ in range(days):
        x = np.array(window[-LOOK_BACK:])
        if kind == "lstm":
            p = float(m.predict(x.reshape(1, LOOK_BACK, 1), verbose=0).flatten()[0])
        else:
            p = float(m.predict(x.reshape(1, -1))[0])
        preds.append(p); window.append(p)
    return scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()

# ============================ SIDEBAR ============================
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    asset_name = st.selectbox("Asset", list(ASSETS.keys()))
    ticker = ASSETS[asset_name]
    horizon = st.slider("Forecast horizon (days)", 1, 7, 5)
    st.markdown("---")
    st.markdown("**Built by Mohamed Iaaraben**")
    st.caption("Data Analyst · Columbus, OH")
    st.markdown("[GitHub](https://github.com/Mohamediaaraben) · "
                "[LinkedIn](https://www.linkedin.com/in/mohamed-iaaraben-6a0997274/)")
    st.caption("Data: Yahoo Finance. Educational use only.")

# ============================ HERO ============================
st.markdown(f"""
<div class="hero">
  <h1>📈 Market Pulse</h1>
  <p>AI-powered live forecasting · {asset_name} · updated {datetime.now():%Y-%m-%d %H:%M}</p>
</div>""", unsafe_allow_html=True)
st.markdown('<span class="tag">Python</span><span class="tag">LSTM</span>'
            '<span class="tag">Streamlit</span><span class="tag">yfinance</span>'
            '<span class="tag">Plotly</span>', unsafe_allow_html=True)

# ============================ MAIN ============================
try:
    with st.spinner("Loading market data & training model… (first run can take ~1 min)"):
        df = load_data(ticker)
        if df.empty or len(df) < 300:
            st.error("Not enough data for this asset."); st.stop()
        df = add_indicators(df)
        closes = df["Close"].dropna().tolist()
        model_obj, scaler, used, mae, rmse, mape, rstd = train_model(ticker, tuple(closes))
        fc = forecast_ahead(model_obj, scaler, closes, days=horizon)

    price = float(df["Close"].iloc[-1]); prev = float(df["Close"].iloc[-2])
    pct = (price - prev) / prev * 100
    rsi = float(df["RSI"].iloc[-1])
    bias = "Bullish 🟢" if df["MA20"].iloc[-1] > df["MA50"].iloc[-1] else "Bearish 🔴"
    atr = float(df["ATR"].iloc[-1])

    # KPI row
    st.write("")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Last Close", f"${price:,.2f}", f"{pct:+.2f}%")
    c2.metric("Next Day", f"${fc[0]:,.2f}", f"{(fc[0]-price)/price*100:+.2f}%")
    c3.metric(f"Day +{horizon}", f"${fc[-1]:,.2f}", f"{(fc[-1]-price)/price*100:+.2f}%")
    c4.metric("Trend Bias", bias)
    c5.metric("RSI (14)", f"{rsi:.0f}",
              "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral")

    st.caption(f"🧠 Model: **{used}** · Test MAE ${mae:,.2f} · RMSE ${rmse:,.2f} · "
               f"MAPE {mape:.2f}% · trained on {len(closes):,} daily closes")

    tab1, tab2, tab3 = st.tabs(["📈 Forecast Chart", "📊 Technical Levels", "🔢 Forecast Table"])

    # ---- TAB 1: chart ----
    with tab1:
        tail = df.tail(180)
        last_date = df.index[-1]
        fdates = [last_date + timedelta(days=i+1) for i in range(horizon)]
        lo = [fc[i] - 1.96*rstd*(i+1)**0.5 for i in range(horizon)]
        hi = [fc[i] + 1.96*rstd*(i+1)**0.5 for i in range(horizon)]
        fig = make_subplots(rows=2, cols=1, row_heights=[0.72, 0.28], vertical_spacing=0.08,
                            subplot_titles=("Price, Moving Averages & Forecast", "RSI (14)"))
        fig.add_trace(go.Scatter(x=tail.index, y=tail["Close"], name="Close",
                                 line=dict(color="#d4af37", width=2)), row=1, col=1)
        for ma, col in [("MA20", "#f4a261"), ("MA50", "#5fb87a")]:
            fig.add_trace(go.Scatter(x=tail.index, y=tail[ma], name=ma,
                                     line=dict(width=1.1, color=col)), row=1, col=1)
        fig.add_trace(go.Scatter(x=[last_date]+fdates, y=[price]+hi, line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=[last_date]+fdates, y=[price]+lo, name="95% band",
                                 fill="tonexty", fillcolor="rgba(138,123,216,0.25)",
                                 line=dict(width=0)), row=1, col=1)
        fig.add_trace(go.Scatter(x=[last_date]+fdates, y=[price]+list(fc), name="Forecast",
                                 line=dict(color="#8a7bd8", width=2, dash="dash"),
                                 mode="lines+markers"), row=1, col=1)
        fig.add_trace(go.Scatter(x=tail.index, y=tail["RSI"], name="RSI",
                                 line=dict(color="#8a7bd8")), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#e07a5f", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#5fb87a", row=2, col=1)
        fig.update_layout(height=600, template="plotly_dark", paper_bgcolor="#0a0908",
                          plot_bgcolor="#14120e", legend=dict(orientation="h", y=1.05),
                          margin=dict(l=10, r=10, t=44, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # ---- TAB 2: levels ----
    with tab2:
        recent = df.tail(60)
        st.subheader("Indicative Technical Levels")
        a, b, c, d = st.columns(4)
        a.metric("Support", f"${recent['Low'].min():,.2f}")
        b.metric("Resistance", f"${recent['High'].max():,.2f}")
        c.metric("Buy Limit", f"${recent['Low'].min()+atr*0.5:,.2f}")
        d.metric("Sell Limit", f"${recent['High'].max()-atr*0.5:,.2f}")
        e, f, g = st.columns(3)
        e.metric("Stop-Loss (1.5×ATR)", f"${price-1.5*atr:,.2f}")
        f.metric("Take-Profit (2×ATR)", f"${price+2*atr:,.2f}")
        g.metric("ATR (volatility)", f"${atr:,.2f}")
        st.warning("⚠️ **Disclaimer:** Levels come from technical indicators "
                   "(support/resistance, ATR, moving averages) for **educational and "
                   "portfolio purposes only**. This is **not financial advice**.")

    # ---- TAB 3: forecast table ----
    with tab3:
        st.subheader(f"{horizon}-Day Forecast Detail")
        rows = []
        for i in range(horizon):
            rows.append({
                "Date": (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d"),
                "Forecast": f"${fc[i]:,.2f}",
                "Low (95%)": f"${fc[i]-1.96*rstd*(i+1)**0.5:,.2f}",
                "High (95%)": f"${fc[i]+1.96*rstd*(i+1)**0.5:,.2f}",
                "vs Today": f"{(fc[i]-price)/price*100:+.2f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("The 95% range widens further into the future — uncertainty grows with time.")

    with st.expander("ℹ️ How the model works & its limits"):
        st.markdown(
            f"- **Data:** full daily history from Yahoo Finance ({len(closes):,} closes since 2000).\n"
            "- **Model:** LSTM neural network (or Ridge fallback) on a 60-day look-back window.\n"
            "- **Uncertainty band:** ±1.96 × residual standard deviation (≈95%).\n"
            "- **Honest limitation:** short-term price moves are close to random; the model "
            "captures trend/momentum, **not** guaranteed direction. Metrics are measured on a "
            "held-out test set, never on training data.")

except Exception as e:
    st.error(f"Could not load or model the data: {e}")
    st.info("Yahoo Finance may be rate-limiting, or TensorFlow may be unavailable. "
            "Refresh in a moment — the app uses the fast fallback model if needed.")
