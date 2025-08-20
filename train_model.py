import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Load CSV
df = pd.read_csv("AAPL_data.csv")

# Check columns
print(df.columns)

# Keep only numeric columns
df = df[['Close']].copy()

# Convert to numeric and drop any non-numeric
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df.dropna(inplace=True)

# Prepare data for LSTM
data = df['Close'].values.reshape(-1,1)
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

# Create sequences
lookback = 60
X, y = [], []
for i in range(lookback, len(scaled_data)):
    X.append(scaled_data[i-lookback:i,0])
    y.append(scaled_data[i,0])
X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Define model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)),
    LSTM(50),
    Dense(25),
    Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')

# Train model
history = model.fit(X, y, batch_size=32, epochs=10, validation_split=0.1)
model.save("stock_lstm_model.h5")
print("Model trained and saved successfully!")
