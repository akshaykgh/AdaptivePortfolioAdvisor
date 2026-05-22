import os
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

# File path for caching
DATA_PATH = "backend/data/market_data.csv"

# Assets to track
ASSETS = ["SPY", "GLD", "SLV"]


def fetch_market_data(period="1y"):
    """
    Fetch historical market data using yfinance.
    Returns a DataFrame with adjusted close prices.
    """

    print("Fetching data from Yahoo Finance...")

    data = yf.download(ASSETS, period=period)

    # Keep only closing prices
    data = data["Close"]

    # Drop rows with missing values
    data = data.dropna()

    return data


def save_data(data):
    """
    Save data locally to avoid repeated API calls.
    """
    data.to_csv(DATA_PATH)
    print("Data saved locally.")


def load_cached_data():
    """
    Load cached data if available.
    """
    if os.path.exists(DATA_PATH):
        print("Loading cached data...")
        return pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    return None


def is_cache_fresh(max_age_hours=24):
    """
    Check if cached data is recent.
    """
    if not os.path.exists(DATA_PATH):
        return False

    file_time = datetime.fromtimestamp(os.path.getmtime(DATA_PATH))
    return datetime.now() - file_time < timedelta(hours=max_age_hours)


def get_market_data():
    """
    Main function:
    - Use cache if fresh
    - Otherwise fetch new data
    """

    if is_cache_fresh():
        return load_cached_data()

    data = fetch_market_data()
    save_data(data)

    return data