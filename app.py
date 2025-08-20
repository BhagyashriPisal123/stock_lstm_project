# app.py
import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
import matplotlib.pyplot as plt

st.title("Stock Price Prediction Dashboard")

# --- User input ---
ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, MSFT):", "AAPL")
lookback = 60  # last 60 days

# --- Fetch stock data ---
@st.cache_data
def load_data(ticker):
    df = yf.download(ticker, period="1y")
    df.reset_index(inplace=True)
    return df

df = load_data(ticker)
st.subheader(f"{ticker} Historical Prices")
st.dataframe(df.tail(10))

# --- Plot historical prices ---
st.subheader("Closing Price Chart")
plt.figure(figsize=(10,4))
plt.plot(df['Date'], df['Close'], label="Close Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.xticks(rotation=45)
plt.legend()
st.pyplot(plt)

# --- Prepare data for prediction ---
data = df['Close'].values.reshape(-1,1)
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

X_test = []
for i in range(lookback, len(scaled_data)):
    X_test.append(scaled_data[i-lookback:i, 0])
X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# --- Load trained model ---
model = load_model("stock_lstm_model.h5")

# --- Predict ---
predicted_prices = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted_prices)

# --- Plot predictions vs actual ---
st.subheader("Prediction vs Actual")
plt.figure(figsize=(10,4))
plt.plot(df['Date'][lookback:], df['Close'][lookback:], label="Actual")
plt.plot(df['Date'][lookback:], predicted_prices, label="Predicted")
plt.xlabel("Date")
plt.ylabel("Price")
plt.xticks(rotation=45)
plt.legend()
st.pyplot(plt)
