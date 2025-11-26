import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
from sklearn.linear_model import LinearRegression
from pandas.tseries.offsets import BDay

#----------------------UI Setup---------------------
st.set_page_config(page_title="AI Stock Predictor", layout="wide")
st.markdown("""
<style>
body { background-color: #ooo; color: #c7f8ff; }
.stApp { background-color: #000; color: #c7f8ff; }
h1, h2, h3 { color: #00eaff; }
.up { color: #00ff66; font-weight: 700; }
.down { color: #ff4d4d; font-weight: 700; }            
</style>
""", unsafe_allow_html=True)

st.title("📈 Multi-Stock Viewer &  7-Day Predictor (With AI - Linear Regression)")

#-------------------User Input-------------------
default_stocks = "RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, SBIN.NS, ICICIBANK.NS, LT.NS, AAPL, KOTAKBANK.NS, TATAMOTORS.NS, TITAN.NS"
tickers = st.text_input("Enter up to 11 tickers (comma seperated):", value=default_stocks)
run = st.button("Fetch & Predict")

#--------------AI linear Regression Model--------------
def ai_predict(df, days=7):
    df = df.reset_index()

    df["DateIndex"] = np.arange(len(df))
    x = df[["DateIndex"]].values
    y = df["Close"].values

    model = LinearRegression()
    model.fit(x, y)

    last_idx = df["DateIndex"].iloc[-1]

    future_indices = np.array([last_idx + i for i in range(1, days + 1)]).reshape(-1, 1)

    preds = model.predict(future_indices)
    preds = [round(float(p), 2) for p in preds]

    future_dates = pd.bdate_range(start=df["Date"].iloc[-1] + timedelta(days=1), periods=7)

    return future_dates, preds

#----------------Main App Logic---------------
if run:
    tickers = [t.strip().upper() for t in tickers.split(",")][ :10]

    for tk in tickers:
        st.markdown(f"## 🔵 {tk}")

        df = yf.download(tk, period="6mo")
        if df.empty:
            st.error(f"No data found for {tk}")
            continue

        df = df.reset_index()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        #------------Last 5 Days Table-----------
        st.write ("Last 5 Days:")
        st.dataframe(df.tail(5)[["Date","Open","High","Low","Close","Volume"]])
        
        #------------Price Chart(Green/Red)-----------
        fig, ax = plt.subplots(figsize=(7,3))
        dates = df["Date"]
        close_vals = df["Close"].astype(float).values

        for i in range(1, len(close_vals)):
            color = "#00ff66" if close_vals[i] > close_vals[i-1] else "#ff4d4d"
            ax.plot(dates[i-1:i+1], close_vals[i-1:i+1], color=color, linewidth=2)

        ax.set_title("Price Trend", color="#00eaff")
        plt.xticks(rotation=25)
        st.pyplot(fig)

        #------------AI Prediction------------
        future_dates_ai, preds_ai = ai_predict(df)
        pred_ai_df = pd.DataFrame({"Date": future_dates_ai, "AI Predicted Close": preds_ai})

        st.write("### 🤖 AI Prediction (Linear Regression - Next 7 Trading Days)")
        st.dataframe(pred_ai_df)

        #------------Arrow Indicator for AI Tomorrow------------
        ai_pct = float(((preds_ai[0] - float(close_vals[-1])) / float(close_vals[-1])) * 100)
        ai_arrow = (
            f"<span class='up'>'🔺 {ai_pct:.2f}%</span>" if ai_pct > 0
            else f"<span class='down'>🔻 {abs(ai_pct):.2f}%</span>"
        )    
        st.markdown(f"AI Tomorrow Movement: {ai_arrow}", unsafe_allow_html=True)

        st.markdown("---")
    