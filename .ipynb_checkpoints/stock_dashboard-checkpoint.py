import streamlit as st
import pandas as pd
import yfinance as yf
from xgboost import XGBClassifier

st.title("📈 Stock Recommendation Dashboard")
st.write("This app uses ML indicators to suggest Buy or Hold/Sell signals.")

tickers = ['TCS.NS', 'RELIANCE.NS', 'HDFCBANK.NS', 'INFY.NS', 'ITC.NS']
df = yf.download(tickers[0], period='1y', interval='1d')

st.line_chart(df['Close'])

if st.button("Get Recommendations"):
    st.write("🚀 Model suggests:")
    st.dataframe(today_signals)

