import yfinance as yf
import numpy as np
from utils.fetch_data import get_market_data
from utils.features import build_features
from models.optimizer import optimize_portfolio
from services.sentiment import get_sentiment_score

#data = yf.download(["SPY", "GLD", "SLV"], period = "1y")
def evaluate_portfolio(test_returns, weights):

    weights_array = list(weights.values())

    portfolio_returns = test_returns.dot(weights_array)

    total_return = (
        (1 + portfolio_returns)
        .cumprod()
        .iloc[-1]
        - 1
    )

    volatility = (
        portfolio_returns.std()
        * np.sqrt(252)
    )

    sharpe = (
        portfolio_returns.mean()*252
    ) / volatility if volatility != 0 else 0

    return {
        "return": total_return,
        "volatility": volatility,
        "sharpe": sharpe
    }


if __name__ == "__main__":
    data = get_market_data()
    features = build_features(data)

    returns = features["returns"]

    latest_volatility = features["volatility"].iloc[-1]
    split_ratio = 0.8

    split_index = int(
        len(returns)
        * split_ratio
    )

    train_returns = returns.iloc[:split_index]

    test_returns = returns.iloc[split_index:]
    print(
        "\nTraining rows:",
        len(train_returns)
    )

    print(
        "Testing rows:",
        len(test_returns)
    )

    result = optimize_portfolio(
        train_returns,
        latest_volatility
    )
    # result = optimize_portfolio(returns, features["volatility"].iloc[-1])
    weights = result["allocation"]

    print("\n=== TRAIN RESULTS ===")

    print(
        "Return:",
        result["return"]
    )

    print(
        "Volatility:",
        result["volatility"]
    )

    print(
        "Sharpe:",
        result["sharpe"]
    )

    print(
        "Allocation:",
        weights
    )

    # ==========================
    # TEST
    # ==========================

    test_result = evaluate_portfolio(
        test_returns,
        weights
    )

    print("\n=== TEST RESULTS ===")

    print(
        "Return:",
        test_result["return"]
    )

    print(
        "Volatility:",
        test_result["volatility"]
    )

    print(
        "Sharpe:",
        test_result["sharpe"]
    )


    print("\n=== SENTIMENTS ===")
    print(result["sentiments"])


    print("\n=== DYNAMIC WEIGHT ===")
    print(result["dynamic_weight"])


    print(
        get_sentiment_score(
            "Stock market is booming"
        )
    )

    print(
        get_sentiment_score(
            "Market crash expected"
        )
    )


    