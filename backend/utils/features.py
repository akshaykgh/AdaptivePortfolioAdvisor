import pandas as pd

def compute_returns(data):
    """
    Calculate daily percentage returns
    """
    returns = data.pct_change()
    returns = returns.dropna()
    return returns


def compute_momentum(data, window=20):
    """
    Rolling mean to capture trend (momentum)
    """
    momentum = data.pct_change(periods=window)
    return momentum


def compute_volatility(returns, window=20):
    """
    Rolling standard deviation of returns (risk)
    """
    volatility = returns.rolling(window=window).std()
    return volatility


def compute_correlation(returns):
    """
    Correlation between assets
    """
    correlation = returns.corr()
    return correlation


def build_features(data):
    """
    Combine all features into one structure
    """

    returns = compute_returns(data)
    momentum = compute_momentum(data)
    volatility = compute_volatility(returns)
    correlation = compute_correlation(returns)

    return {
        "returns": returns,
        "momentum": momentum,
        "volatility": volatility,
        "correlation": correlation
    }