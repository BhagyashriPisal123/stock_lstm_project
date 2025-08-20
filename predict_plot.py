# predict_plot.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# 1️⃣ Load CSV and clean
df = pd.read_csv("AAPL_data.csv")
df = df[['Close']].copy()
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df.dropna(inplace=True)

# 2️⃣ Scale data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(df['Close'].values.reshape(-1,1))

# 3️⃣ Prepare sequences for prediction
lookback = 60
X_test = []
for i in range(lookback, len(scaled_data)):
    X_test.append(scaled_data[i-lookback:i, 0])
X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# 4️⃣ Load trained model
model = load_model("stock_lstm_model.h5")

# 5️⃣ Make predictions
predicted_prices = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted_prices)

# 6️⃣ Plot actual vs predicted
plt.figure(figsize=(12,6))
plt.plot(df['Close'][lookback:].values, color='blue', label='Actual Price')
plt.plot(predicted_prices, color='red', label='Predicted Price')
plt.title('AAPL Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.show()
