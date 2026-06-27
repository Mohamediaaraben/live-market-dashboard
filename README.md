# 📈 Live Market Analysis Dashboard

An interactive **Streamlit** web app that pulls **live market data** from Yahoo Finance and runs technical analysis on multiple assets — gold, silver, oil, crypto, indices, and forex. Users pick an asset and instantly see the current price, trend, momentum, a short-term forecast, and indicative trading levels.

🔗 **Live app:** _deploy on Streamlit Cloud and add your link here_

> **Tools:** Python · Streamlit · yfinance · Pandas · NumPy · Plotly
> **Skills shown:** live data ingestion · technical indicators (MA, RSI, ATR) · time-series forecasting · interactive dashboarding · clear data communication

---

## ✨ Features

- **Multi-asset selector:** Gold, Silver, Crude Oil, Bitcoin, Ethereum, S&P 500, EUR/USD.
- **Live price & daily change** pulled from Yahoo Finance.
- **Interactive candlestick chart** with 20/50/200 moving averages.
- **RSI momentum panel** with overbought/oversold zones.
- **5-day trend forecast** (linear regression on recent closes).
- **Indicative technical levels:** support, resistance, buy/sell limits, ATR-based stop-loss & take-profit.
- **Trend bias** from moving-average crossovers.

---

## ⚠️ Disclaimer

All indicators and levels in this app are generated from standard technical analysis for **educational and portfolio purposes only**. This is **not financial advice** and must not be used for real investment decisions.

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Deploy on Streamlit Cloud (free)

1. Push this repo to GitHub.
2. Go to share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick this repo, set the main file to `app.py`, and deploy.
4. You get a public `https://<your-app>.streamlit.app` link to share.

---

## 👤 Author

**Mohamed Iaaraben** — Data Analyst (Columbus, OH)
M.S. Data Science for Economics & Finance · SQL · Python · Power BI
📫 mohamediaaraben.contact@gmail.com · [LinkedIn](https://www.linkedin.com/in/mohamed-iaaraben-6a0997274/) · [GitHub](https://github.com/Mohamediaaraben)
