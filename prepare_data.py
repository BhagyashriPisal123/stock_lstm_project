import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Download data
df = yf.download("AAPL", start="2023-01-01", end="2023-03-01", progress=False, auto_adjust=False)

# Fix multi-level columns
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(1)

# Reset index
df.reset_index(inplace=True)

# Keep only relevant columns
df = df[['Date','Open','High','Low','Close','Volume']]

# Ensure Close column is numeric
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')  # convert strings to numbers
df.dropna(inplace=True)  # remove any NaNs

# Prepare data for LSTM
data = df['Close'].values.reshape(-1,1)
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

print(scaled_data[:5])

