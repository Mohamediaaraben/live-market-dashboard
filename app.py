"""
Market Pulse — Live Multi-Asset Technical Analysis Dashboard
Author: Mohamed Iaaraben | Data Analyst, Columbus OH

A polished Streamlit app that pulls live market data from Yahoo Finance for
multiple assets and presents technical analysis, a short-term forecast, and
indicative levels. Educational / portfolio use only — not financial advice.
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

# ============================ PAGE CONFIG ============================
st.set_page_config(page_title="Market Pulse · Mohamed Iaaraben",
                   page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------- STYLING -------------------------------
st.markdown("""
<style>
  .stApp { background: #0d0c0a; }
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1.5rem; max-width: 1250px; }
  h1, h2, h3 { color: #f5f1e8; font-family: 'Segoe UI', sans-serif; }
  .hero {
    background: linear-gradient(135deg, #1a1814 0%, #241d12 100%);
    border: 1px solid #d4af37; border-radius: 16px;
    padding: 22px 28px; margin-bottom: 18px;
  }
  .hero h1 {
    font-size: 30px; margin: 0;
    background: linear-gradient(90deg,#d4af37,#f0d878);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .hero p { color:#a89f8c; margin:4px 0 0; font-size:14px; }
  div[data-testid="stMetric"] {
    background:#16140f; border:1px solid #2e2a22; border-radius:12px;
    padding:14px 16px;
  }
  div[data-testid="stMetricValue"] { color:#f0d878; font-weight:800; }
  .tag {
    display:inline-block; background:#26211a; color:#f0d878;
    border:1px solid #3a3328; border-radius:20px; padding:3px 12px;
    font-size:12px; margin:2px;
  }
</style>
""", unsafe_allow_html=True)

ASSETS = {
    "🥇 Gold (XAU)": "GC=F",
    "🥈 Silver (XAG)": "SI=F",
    "🛢️ Crude Oil (WTI)": "CL=F",
    "₿ Bitcoin (BTC)": "BTC-USD",
    "Ξ Ethereum (ETH)": "ETH-USD",
    "📊 S&P 500": "^GSPC",
    "💶 EUR/USD": "EURUSD=X",
}

# ============================ DATA HELPERS ============================
@st.cache_data(ttl=900)
def load_data(ticker, period="1y", interval="1d"):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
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

def forecast_next(df, days=5):
    closes = df["Close"].dropna().values[-30:]
    x = np.arange(len(closes))
    c = np.polyfit(x, closes, 1)
    return np.polyval(c, np.arange(len(closes), len(closes) + days))

def technical_levels(df):
    recent = df.tail(60)
    price = float(df["Close"].iloc[-1])
    atr = float(df["ATR"].iloc[-1]) if not np.isnan(df["ATR"].iloc[-1]) else price * 0.01
    return {
        "price": price, "atr": atr,
        "support": float(recent["Low"].min()),
        "resistance": float(recent["High"].max()),
        "bias": "Bullish" if df["MA20"].iloc[-1] > df["MA50"].iloc[-1] else "Bearish",
        "buy_limit": round(float(recent["Low"].min()) + atr * 0.5, 2),
        "sell_limit": round(float(recent["High"].max()) - atr * 0.5, 2),
        "stop_loss": round(price - atr * 1.5, 2),
        "take_profit": round(price + atr * 2.0, 2),
    }

# ============================ SIDEBAR ============================
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    asset_name = st.selectbox("Asset", list(ASSETS.keys()))
    ticker = ASSETS[asset_name]
    period = st.select_slider("History", ["6mo", "1y", "2y", "5y"], value="1y")
    st.markdown("---")
    st.markdown("**Built by Mohamed Iaaraben**")
    st.caption("Data Analyst · Columbus, OH")
    st.markdown("[GitHub](https://github.com/Mohamediaaraben) · "
                "[LinkedIn](https://www.linkedin.com/in/mohamed-iaaraben-6a0997274/)")
    st.caption("Data: Yahoo Finance (delayed). Educational use only.")

# ============================ HERO ============================
st.markdown(f"""
<div class="hero">
  <h1>📈 Market Pulse</h1>
  <p>Live technical analysis · {asset_name.split(' ',1)[1] if ' ' in asset_name else asset_name}
  · updated {datetime.now():%Y-%m-%d %H:%M}</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<span class="tag">Python</span><span class="tag">Streamlit</span>'
            '<span class="tag">yfinance</span><span class="tag">Plotly</span>'
            '<span class="tag">Pandas</span>', unsafe_allow_html=True)

# ============================ MAIN ============================
try:
    df = load_data(ticker, period=period)
    if df.empty or len(df) < 30:
        st.error("Not enough data for this asset. Try another one.")
        st.stop()
    df = add_indicators(df)
    lv = technical_levels(df)
    preds = forecast_next(df)

    price = lv["price"]; prev = float(df["Close"].iloc[-2])
    pct = (price - prev) / prev * 100
    rsi = float(df["RSI"].iloc[-1])

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price", f"${price:,.2f}", f"{pct:+.2f}%")
    c2.metric("Trend Bias", lv["bias"])
    c3.metric("RSI (14)", f"{rsi:.0f}",
              "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral")
    c4.metric("5-Day Forecast", f"${preds[-1]:,.2f}",
              f"{(preds[-1]-price)/price*100:+.2f}%")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                        vertical_spacing=0.04,
                        subplot_titles=("Price & Moving Averages", "RSI (14)"))
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                 low=df["Low"], close=df["Close"], name="Price",
                                 increasing_line_color="#5fb87a",
                                 decreasing_line_color="#e07a5f"), row=1, col=1)
    for ma, col in [("MA20", "#f4a261"), ("MA50", "#d4af37"), ("MA200", "#8a7bd8")]:
        fig.add_trace(go.Scatter(x=df.index, y=df[ma], name=ma,
                                 line=dict(width=1.3, color=col)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                             line=dict(color="#8a7bd8")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#e07a5f", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#5fb87a", row=2, col=1)
    fig.update_layout(height=600, template="plotly_dark",
                      paper_bgcolor="#0d0c0a", plot_bgcolor="#16140f",
                      xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.03),
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 Technical Levels (indicative)")
    a, b, c, d = st.columns(4)
    a.metric("Support", f"${lv['support']:,.2f}")
    b.metric("Resistance", f"${lv['resistance']:,.2f}")
    c.metric("Buy Limit", f"${lv['buy_limit']:,.2f}")
    d.metric("Sell Limit", f"${lv['sell_limit']:,.2f}")
    e, f, g = st.columns(3)
    e.metric("Stop-Loss (1.5×ATR)", f"${lv['stop_loss']:,.2f}")
    f.metric("Take-Profit (2×ATR)", f"${lv['take_profit']:,.2f}")
    g.metric("ATR (volatility)", f"${lv['atr']:,.2f}")

    st.warning("⚠️ **Disclaimer:** Levels are generated from technical indicators "
               "(support/resistance, ATR, moving averages) for **educational and "
               "portfolio purposes only**. This is **not financial advice**.")

    with st.expander("ℹ️ How these levels are calculated"):
        st.markdown(
            "- **Support / Resistance** — lowest low / highest high over 60 periods.\n"
            "- **Buy / Sell Limit** — support/resistance adjusted by ½ ATR.\n"
            "- **Stop-Loss / Take-Profit** — current price ± an ATR multiple.\n"
            "- **Trend bias** — 20- vs 50-period moving-average crossover.\n"
            "- **RSI** — momentum; >70 overbought, <30 oversold.")

except Exception as e:
    st.error(f"Could not load data: {e}")
    st.info("Yahoo Finance may be rate-limiting. Wait a moment and refresh.")
