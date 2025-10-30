import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ta.momentum import RSIIndicator
from ta.trend import MACD
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# Example: 5 Indian stocks
tickers = ['TCS.NS', 'RELIANCE.NS', 'HDFCBANK.NS', 'INFY.NS', 'ITC.NS']

# Download stock data
data = {}

for ticker in tickers:
    try:
        print(f"Downloading {ticker}...")
        df = yf.download(ticker, start="2020-01-01", end="2025-01-01")
        if isinstance(df.columns, pd.MultiIndex):  # flatten columns if needed
            df.columns = df.columns.get_level_values(0)
        if df.empty:
            print(f"⚠️ No data found for {ticker}. Skipping.")
            continue
        df.dropna(inplace=True)
        data[ticker] = df
        print(f"✅ Successfully added {ticker}, rows: {len(df)}")
    except Exception as e:
        print(f"❌ Failed to download {ticker}: {e}")


# Function to add technical indicators
def add_indicators(df):
    # --- Ensure df['Close'] is 1D ---
    if 'Close' in df.columns:
        df['Close'] = pd.Series(np.ravel(df['Close'].values), index=df.index)
    else:
        raise KeyError("No 'Close' column found in dataframe")

    # --- Add technical indicators ---
    rsi = RSIIndicator(close=df['Close'], window=14)
    macd = MACD(close=df['Close'])

    df['RSI'] = rsi.rsi()
    df['MACD'] = macd.macd()
    df['Signal'] = macd.macd_signal()
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

    return df.dropna()


# Apply indicators to each stock
for ticker in tickers:
    data[ticker] = add_indicators(data[ticker])

# Train model on one stock (Reliance)
df = data['RELIANCE.NS']
features = ['RSI', 'MACD', 'Signal', 'EMA20', 'EMA50']
X = df[features]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Accuracy: {acc:.2f}")

# Predict on all stocks
results = []
for ticker in tickers:
    df = data[ticker]
    X = df[features].iloc[-1:].values  # latest data
    pred = model.predict(X)[0]
    results.append((ticker, pred))

ranked = pd.DataFrame(results, columns=['Stock', 'Signal'])
ranked['Signal'] = ranked['Signal'].map({1: 'Buy', 0: 'Hold/Sell'})
print("\nPredicted Stock Signals:")
print(ranked)

# Visualization
plt.figure(figsize=(10,5))
plt.plot(df['Close'], label='Price')
plt.plot(df['EMA20'], label='EMA20')
plt.plot(df['EMA50'], label='EMA50')
plt.title('Reliance Stock with EMA Indicators')
plt.legend()
plt.show()
