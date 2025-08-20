import yfinance as yf
import pandas as pd

# Example: Apple stock data
ticker = "AAPL"
start_date = "2023-01-01"
end_date = "2024-01-01"

df = yf.download(ticker, start=start_date, end=end_date)
df.to_csv(f"{ticker}_data.csv")  # save data
print("Data fetched successfully!")
