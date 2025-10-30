import streamlit as st
import pandas as pd
import yfinance as yf
import joblib
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import MACD
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("stock_model.pkl")

# Function for indicators
def add_indicators(df):
    close = df['Close'].squeeze()
    df['RSI'] = RSIIndicator(close, window=14).rsi()
    macd = MACD(close)
    df['MACD'] = macd.macd()
    df['Signal'] = macd.macd_signal()
    df['EMA20'] = close.ewm(span=20, adjust=False).mean()
    df['EMA50'] = close.ewm(span=50, adjust=False).mean()
    df = df.dropna()
    return df

st.title("📈 AI Stock Predictor Dashboard")

stocks = ["AAPL", "MSFT", "TSLA", "AMZN", "GOOG", "META"]
selected_stock = st.selectbox("Select Stock", stocks)

df = yf.download(selected_stock, start="2022-01-01", auto_adjust=False)
df = add_indicators(df)

# Predict
features = df[['RSI', 'MACD', 'Signal', 'EMA20', 'EMA50']]
df['Prediction'] = model.predict(features)

st.write(f"### ✅ Latest AI Signal: **{ 'BUY 📈' if df['Prediction'].iloc[-1] == 1 else 'SELL 📉' }**")

st.dataframe(df.tail())

# Charts
st.subheader("Price Chart + EMAs")
plt.figure(figsize=(10,4))
plt.plot(df['Close'], label="Close Price")
plt.plot(df['EMA20'], label="EMA 20")
plt.plot(df['EMA50'], label="EMA 50")
plt.legend()
st.pyplot(plt)

st.subheader("RSI")
plt.figure(figsize=(10,2))
plt.plot(df['RSI'])
plt.axhline(30, linestyle='--')
plt.axhline(70, linestyle='--')
st.pyplot(plt)

st.subheader("MACD")
plt.figure(figsize=(10,2))
plt.plot(df['MACD'], label="MACD")
plt.plot(df['Signal'], label="Signal")
plt.legend()
st.pyplot(plt)


initial_capital = 100000  # ₹1 lakh simulation
capital = float(initial_capital)
shares = 0.0

df['Returns'] = df['Close'].pct_change()

for i in range(1, len(df)):
    prediction = float(df['Prediction'].iloc[i])
    price = float(df['Close'].iloc[i])

    # Buy logic
    if prediction == 1 and shares == 0.0:
        shares = capital / price
        capital = 0.0

    # Sell logic
    elif prediction == 0 and shares > 0.0:
        capital = shares * price
        shares = 0.0

# Final value (if holding shares)
final_value = capital if shares == 0.0 else shares * float(df['Close'].iloc[-1])

profit_percent = ((final_value - initial_capital) / initial_capital) * 100

st.subheader("💡 Backtest Summary")
st.write(f"Initial Capital: ₹{initial_capital:,.2f}")
st.write(f"Final Value: ₹{final_value:,.2f}")
st.write(f"Net Profit: {profit_percent:.2f}%")

# Plot
df["StrategyValue"] = final_value
plt.figure(figsize=(10,3))
plt.plot(df["Close"], label="Market Price")
plt.title("Strategy vs Market")
st.pyplot(plt)
