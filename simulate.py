"""Generate a fictional utility portfolio and twelve months of price history."""
import numpy as np
import pandas as pd


def simulate(n=12000, seed=27):
    """All parameters are invented for this exercise. No client files are read."""
    rng = np.random.default_rng(seed)
    accounts = np.arange(n)
    tenure = rng.integers(1, 121, n)
    renewal = rng.integers(1, 13, n)
    usage = rng.lognormal(9.4, 1.1, n).round()
    complaints = rng.poisson(0.42, n)
    dual_fuel = rng.binomial(1, 0.35, n)
    customers = pd.DataFrame({
        "account": accounts, "tenure_months": tenure, "months_to_renewal": renewal,
        "annual_kwh": usage, "complaints": complaints, "dual_fuel": dual_fuel,
    })

    # A gradual market drift and one contract-specific change from month 4 to 11.
    month = np.arange(1, 13)
    initial = rng.uniform(12, 24, n)
    switch = rng.integers(4, 12, n)
    shock = rng.normal(0.03, 0.075, n).clip(-0.15, 0.25)
    drift = rng.normal(0.001, 0.006, (n, 12)).cumsum(axis=1)
    price = initial[:, None] * (1 + drift + shock[:, None] * (month >= switch[:, None]))
    history = pd.DataFrame({
        "account": np.repeat(accounts, 12), "month": np.tile(month, n),
        "cents_per_kwh": price.round(4).ravel(),
    })

    # Simulate departures in the following quarter. The model never sees these odds.
    log_odds = (-3.05 + 0.84 * complaints + 1.10 * (renewal <= 3)
                - 0.012 * tenure - 0.42 * dual_fuel
                + (5 + 4 * (renewal <= 3)) * shock + rng.normal(0, 0.55, n))
    customers["churn"] = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    return customers, history


def features(customers, history):
    """Build one row per customer. Fail if price records are ambiguous."""
    if not customers.account.is_unique or customers.account.isna().any():
        raise ValueError("Expected one record per account")
    if history.isna().any().any() or set(history.account) != set(customers.account):
        raise ValueError("Price history does not match the customer cohort")
    prices = history.pivot(index="account", columns="month", values="cents_per_kwh")
    if (list(prices.columns) != list(range(1, 13))
            or not np.isfinite(prices).all().all() or (prices <= 0).any().any()):
        raise ValueError("Need 12 positive monthly prices per account")
    changes = prices.pct_change(axis=1, fill_method=None)
    tariffs = pd.DataFrame({
        "price_change": prices[12] / prices[1] - 1,
        "price_largest_rise": changes.max(axis=1).clip(lower=0),
        "price_volatility": changes.std(axis=1),
        "price_last_quarter": prices[[10, 11, 12]].mean(axis=1),
    })
    frame = customers.set_index("account").join(tariffs, validate="one_to_one")
    y = frame.pop("churn")
    return frame, y
