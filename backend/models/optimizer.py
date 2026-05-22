import numpy as np
from scipy.optimize import minimize

#  import sentiment
from services.sentiment import get_average_sentiment


def optimize_portfolio(returns_df, latest_volatility):
    """
    Portfolio optimization with:
    - Sharpe ratio
    - Risk control
    - Sentiment adjustment (volatility scaled)
    """

    # --- Step 1: Expected Returns ---
    mean_returns = returns_df.mean() * 252

    # --- Step 2: Covariance Matrix ---
    cov_matrix = returns_df.cov() * 252

    # --- Step 3: Number of assets ---
    num_assets = len(mean_returns)

    # --- Step 4: Initial weights ---
    initial_weights = np.array([1 / num_assets] * num_assets)

    # --- Step 5: Constraints ---
    constraints = ({
        'type': 'eq',
        'fun': lambda weights: np.sum(weights) - 1
    })

    # --- Step 6: Bounds ---
    #bounds = tuple((0, 1) for _ in range(num_assets))
    MAX_WEIGHT = 0.6

    bounds = tuple(
    (0, MAX_WEIGHT)
        for _ in range(num_assets)
    )
    # =========================================================
    #  STEP 7: SENTIMENT INTEGRATION
    # =========================================================

    # Dummy news (replace later with API)
    asset_news = {
        "SPY": [
            "Stock market is rising strongly",
            "Tech stocks show strong growth"
        ],
        "GLD": [
            "Gold prices fall amid strong dollar",
            "Investors move away from gold"
        ],
        "SLV": [
            "Silver demand increases in industry",
            "Silver market remains stable"
        ]
    }

    # Compute sentiment per asset
    sentiments = {}

    for asset in mean_returns.index:
        texts = asset_news.get(asset, [])
        sentiments[asset] = get_average_sentiment(texts)

    # =========================================================
    #  STEP 8: VOLATILITY-BASED SCALING
    # =========================================================

    avg_volatility = latest_volatility.mean()

    dynamic_weight = 0.02 / (1 + avg_volatility * 10)

    # Adjust returns
    adjusted_returns = mean_returns.copy()

    for asset in mean_returns.index:
        sentiment = sentiments.get(asset, 0)
        adjusted_returns[asset] += sentiment * dynamic_weight

    # =========================================================
    #  STEP 9: RISK-AWARE SHARPE FUNCTION
    # =========================================================

    TARGET_VOL = 0.15

    def negative_sharpe_with_risk(weights):

        portfolio_return = np.dot(weights, adjusted_returns)

        portfolio_volatility = np.sqrt(
            np.dot(weights.T, np.dot(cov_matrix, weights))
        )

        if portfolio_volatility == 0:
            return 0

        sharpe = portfolio_return / portfolio_volatility

        # Risk penalty
        if portfolio_volatility > TARGET_VOL:
            penalty = (portfolio_volatility - TARGET_VOL) * 10
        else:
            penalty = 0

        return -(sharpe - penalty)

    # =========================================================
    # STEP 10: OPTIMIZATION
    # =========================================================

    result = minimize(
        negative_sharpe_with_risk,
        initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    optimized_weights = result.x

    # =========================================================
    # STEP 11: FINAL METRICS
    # =========================================================

    final_return = np.dot(optimized_weights, adjusted_returns)

    final_volatility = np.sqrt(
        np.dot(optimized_weights.T, np.dot(cov_matrix, optimized_weights))
    )

    final_sharpe = final_return / final_volatility if final_volatility != 0 else 0

    allocation = dict(zip(returns_df.columns, optimized_weights))

    return {
        "allocation": allocation,
        "return": final_return,
        "volatility": final_volatility,
        "sharpe": final_sharpe,
        "sentiments": sentiments,
        "dynamic_weight": dynamic_weight
    }