import yfinance as yf
import pandas as pd

# Your actual holdings — good story for the interview since it's real
tickers = ["AAPL", "AMZN", "GOOG", "NVDA", "SPY", "TLT"]
# Pull 3 years of daily price data
data = yf.download(tickers, period="3y")["Close"]

print(data.shape)
print(data.head())
print(data.tail())

# --- Step 2: Compute daily returns ---
returns = data.pct_change().dropna()

print("\nDaily returns (first 5 rows):")
print(returns.head())

# --- Step 3: Covariance matrix ---
cov_matrix = returns.cov()
print("\nCovariance matrix:")
print(cov_matrix)

# --- Correlation matrix (easier to read than covariance) ---
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

corr_matrix = returns.corr()
print("\nCorrelation matrix:")
print(corr_matrix)

import numpy as np
from scipy.optimize import minimize

# --- Step 4: Portfolio optimization ---
n_assets = len(tickers)

# Annualize returns and covariance (252 trading days/year)
mean_returns = returns.mean() * 252
cov_annual = returns.cov() * 252

def portfolio_performance(weights):
    ret = np.dot(weights, mean_returns)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_annual, weights)))
    return ret, vol

def negative_sharpe(weights, risk_free_rate=0.04):
    ret, vol = portfolio_performance(weights)
    return -(ret - risk_free_rate) / vol

# Constraints: weights must sum to 1, each weight between 0 and 1 (no shorting)
constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
bounds = tuple((0, 1) for _ in range(n_assets))
initial_guess = np.array([1/n_assets] * n_assets)

result = minimize(negative_sharpe, initial_guess, method='SLSQP',
                   bounds=bounds, constraints=constraints)

optimal_weights = result.x
opt_ret, opt_vol = portfolio_performance(optimal_weights)
opt_sharpe = (opt_ret - 0.04) / opt_vol

print("\n--- Optimal Portfolio (Max Sharpe Ratio) ---")
for ticker, weight in zip(tickers, optimal_weights):
    print(f"{ticker}: {weight:.2%}")
print(f"\nExpected Annual Return: {opt_ret:.2%}")
print(f"Expected Annual Volatility: {opt_vol:.2%}")
print(f"Sharpe Ratio: {opt_sharpe:.2f}")