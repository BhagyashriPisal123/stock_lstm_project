# predict_future.py
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# ------------------------------
# Step 1: Load trained model and data
# ------------------------------
model = load_model("stock_lstm_model.h5")
df = pd.read_csv("AAPL_data.csv")

# Keep only 'Close' prices
df = df[['Close']].copy()
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df.dropna(inplace=True)

# Scale data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(df['Close'].values.reshape(-1,1))

# ------------------------------
# Step 2: Prepare last 60 days data for prediction
# ------------------------------
lookback = 60
X_test = scaled_data[-lookback:]  # last 60 days
future_predictions = []

# Predict next 30 days
for _ in range(30):
    X_input = X_test[-lookback:].reshape(1, lookback, 1)
    pred_scaled = model.predict(X_input, verbose=0)
    future_predictions.append(pred_scaled[0,0])
    X_test = np.append(X_test, pred_scaled)[-lookback:]  # append for next step

# Inverse scale predictions
future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1,1))

# ------------------------------
# Step 3: Save predictions to CSV
# ------------------------------
future_dates = pd.date_range(start=df.index[-1]+1, periods=30, freq='D')
pred_df = pd.DataFrame({'Date': future_dates, 'Predicted_Close': future_predictions.flatten()})
pred_df.to_csv("future_stock_predictions.csv", index=False)
print("Future predictions saved to 'future_stock_predictions.csv'")

# ------------------------------
# Step 4: Plot actual vs predicted
# ------------------------------
plt.figure(figsize=(12,6))
plt.plot(df['Close'].values, label='Actual Close Prices')
plt.plot(range(len(df), len(df)+30), future_predictions, label='Predicted Future Prices', color='red')
plt.title('AAPL Stock Price Prediction')
plt.xlabel('Days')
plt.ylabel('Price')
plt.legend()
plt.show()
