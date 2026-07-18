# Portfolio Optimizer

A Python tool that finds the optimal asset allocation for a portfolio using Modern Portfolio Theory (Markowitz mean-variance optimization). Given a set of assets, it computes the weight combination that maximizes risk-adjusted return (Sharpe ratio).

## What it does

1. Pulls 3 years of historical price data for a set of tickers via the Yahoo Finance API
2. Computes daily returns and checks pairwise correlations between assets
3. Builds the covariance matrix — the mathematical core of portfolio risk
4. Uses constrained optimization (`scipy.optimize`) to find the weight allocation that maximizes the Sharpe ratio
5. Outputs the optimal weights, expected annual return, expected volatility, and Sharpe ratio

## Key finding

Initial asset selection included both SPY and VTI (S&P 500 and total US market index funds). Correlation analysis showed these two had a **0.996 correlation** — statistically redundant for diversification purposes. VTI was replaced with TLT (a long-term Treasury bond ETF), dropping the correlation to **0.15** and providing genuine diversification benefit.

## The math

- **Covariance matrix**: captures not just each asset's individual risk (variance), but how pairs of assets move together
- **Portfolio risk**: computed as `wᵀΣw` (a quadratic form), where `w` is the weight vector and `Σ` is the covariance matrix — this is why diversification works mathematically, not just intuitively
- **Sharpe ratio**: `(portfolio return − risk-free rate) / portfolio volatility` — measures return earned per unit of risk taken

## Results (as of July 17, 2026, 3-year lookback)

| Asset | Weight |
|-------|--------|
| AAPL  | 5.97%  |
| AMZN  | 0.00%  |
| GOOG  | 57.06% |
| NVDA  | 36.98% |
| SPY   | 0.00%  |
| TLT   | 0.00%  |

- Expected Annual Return: 45.73%
- Expected Annual Volatility: 29.44%
- Sharpe Ratio: 1.42

## Limitations

This is a backward-looking optimization based on historical returns — it identifies what *would have* maximized Sharpe ratio, not a forecast. Pure Sharpe maximization also tends to concentrate heavily in a small number of assets (here, GOOG and NVDA), since it has no built-in preference for diversification. A production version would add position limits (e.g., max weight per asset) to avoid over-concentration.

## Tech stack

- `yfinance` — market data
- `pandas` / `numpy` — data manipulation and linear algebra
- `scipy.optimize` — constrained optimization (SLSQP)
- `matplotlib` — visualization

## Setup

\`\`\`bash
python3 -m venv venv
source venv/bin/activate
pip install yfinance pandas numpy matplotlib scipy
python3 portfolio_optimizer.py
\`\`\`