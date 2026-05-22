def simple_allocation(latest_momentum, latest_volatility):
    allocation = {
        "SPY": 0.5,
        "GLD": 0.3,
        "SLV": 0.2
    }

    # Rule 1: High stock volatility → reduce stocks
    if latest_volatility["SPY"] > 0.02:
        allocation["SPY"] -= 0.2
        allocation["GLD"] += 0.2

    # Rule 2: Positive stock momentum → increase stocks
    if latest_momentum["SPY"] > 0:
        allocation["SPY"] += 0.1

    # Rule 3: Negative gold momentum → reduce gold
    if latest_momentum["GLD"] < 0:
        allocation["GLD"] -= 0.1
        allocation["SPY"] += 0.1

    return allocation


