import pandas as pd
import numpy as np
import yfinance as yf
from ta.momentum import RSIIndicator
from ta.trend import MACD
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib


def add_indicators(df):
    close = df['Close'].squeeze()  # ✅ Ensure it is 1D Series

    df['RSI'] = RSIIndicator(close, window=14).rsi()
    macd = MACD(close)

    df['MACD'] = macd.macd()
    df['Signal'] = macd.macd_signal()
    df['EMA20'] = close.ewm(span=20, adjust=False).mean()
    df['EMA50'] = close.ewm(span=50, adjust=False).mean()

    df['Target'] = np.where(close.shift(-1) > close, 1, 0)

    return df.dropna()


# Download stock data
df = yf.download("AAPL", start="2015-01-01", end="2024-01-01", auto_adjust=False)
df = add_indicators(df)

# Features / Target
X = df[['RSI', 'MACD', 'Signal', 'EMA20', 'EMA50']]
y = df['Target']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "stock_model.pkl")

print("✅ Model trained & saved as stock_model.pkl")
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
