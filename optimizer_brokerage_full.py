import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# Full portfolio holdings as tickers with amount
current_holdings = {
}

selected = list(current_holdings.keys())
portfolio_value = sum(current_holdings()) # total portfolio value
risk_free_rate = 0.04  # 4% risk-free rate

# Download historical data and drop any tickers that fail to load
table = yf.download(selected, start='2021-01-01', end='2026-12-13', auto_adjust=True)['Close']
table = table.dropna(axis=1, how='all')
selected = [s for s in selected if s in table.columns]
table = table[selected]

# Calculate annualized returns and covariance (252 trading days/year)
returns_daily = table.pct_change().dropna()
returns_annual = returns_daily.mean() * 252
cov_annual = returns_daily.cov() * 252

num_assets = len(selected)
init_weights = np.ones(num_assets) / num_assets
bounds = tuple((0.0, 1.0) for _ in range(num_assets))  # Long-only (0% to 100%)
sum_to_one = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

# Portfolio math helper functions
def portfolio_return(weights):
    return np.dot(weights, returns_annual)

def portfolio_volatility(weights):
    return np.sqrt(np.dot(weights.T, np.dot(cov_annual, weights)))

def neg_sharpe_ratio(weights):
    ret = portfolio_return(weights)
    vol = portfolio_volatility(weights)
    return -(ret - risk_free_rate) / vol

# 1. Exact Max Sharpe Ratio Portfolio
opt_sharpe = minimize(
    neg_sharpe_ratio, init_weights, method='SLSQP', bounds=bounds, constraints=sum_to_one
)
sharpe_weights = opt_sharpe.x

# 2. Exact Min Volatility Portfolio
opt_min_vol = minimize(
    portfolio_volatility, init_weights, method='SLSQP', bounds=bounds, constraints=sum_to_one
)
min_vol_weights = opt_min_vol.x

# 3. Calculate the Exact Efficient Frontier Curve
min_vol_ret = portfolio_return(min_vol_weights)
max_ret = returns_annual.max()
target_returns = np.linspace(min_vol_ret, max_ret, 50)
frontier_vols = []

for target in target_returns:
    constraints = (
        sum_to_one,
        {'type': 'eq', 'fun': lambda w, t=target: portfolio_return(w) - t},
    )
    res = minimize(
        portfolio_volatility, init_weights, method='SLSQP', bounds=bounds, constraints=constraints
    )
    frontier_vols.append(res.fun)

# Print Rebalance Plans
latest_prices = table.iloc[-1]

def print_rebalance_plan(title, weights, total_value, current_pos):
    ret = portfolio_return(weights)
    vol = portfolio_volatility(weights)
    sharpe = (ret - risk_free_rate) / vol

    print(f"\n--- {title} (${total_value:,.2f}) ---")
    print(f"Expected Annual Return: {ret:.2%}")
    print(f"Annual Volatility:      {vol:.2%}")
    print(f"Sharpe Ratio:           {sharpe:.2f}")
    print(f"\n{'Ticker':<6} {'Weight':>7} {'Target ($)':>11} {'Current ($)':>12} {'Action ($)':>12} {'Shares':>8}")
    print("-" * 62)

    # Sort by target weight descending
    order = np.argsort(weights)[::-1]
    for idx in order:
        symbol = selected[idx]
        weight = weights[idx]
        target_val = weight * total_value
        curr_val = current_pos.get(symbol, 0)
        diff = target_val - curr_val
        price = latest_prices[symbol]
        shares_diff = diff / price

        action = f"+${diff:,.2f}" if diff >= 0 else f"-${abs(diff):,.2f}"
        print(f"{symbol:<6} {weight:7.2%} {target_val:11,.2f} {curr_val:12,.2f} {action:>12} {shares_diff:+8.2f}")

print_rebalance_plan("Exact Max Sharpe Ratio Rebalance", sharpe_weights, portfolio_value, current_holdings)
print_rebalance_plan("Exact Min Volatility Rebalance", min_vol_weights, portfolio_value, current_holdings)

# Plot Exact Efficient Frontier + Individual Assets
plt.style.use('seaborn-v0_8-dark')
plt.figure(figsize=(10, 8))
plt.plot(frontier_vols, target_returns, 'g--', linewidth=2.5, label='Efficient Frontier')

# Plot individual tickers for reference
asset_vols = np.sqrt(np.diag(cov_annual))
plt.scatter(asset_vols, returns_annual, c='gray', alpha=0.7, s=60, label='Individual Assets')
for i, symbol in enumerate(selected):
    plt.annotate(symbol, (asset_vols[i], returns_annual.iloc[i]), xytext=(5, 5), textcoords='offset points', fontsize=9)

# Highlight optimal portfolios
plt.scatter(portfolio_volatility(sharpe_weights), portfolio_return(sharpe_weights),
            c='red', marker='D', s=200, zorder=5, label='Max Sharpe')
plt.scatter(portfolio_volatility(min_vol_weights), portfolio_return(min_vol_weights),
            c='blue', marker='D', s=200, zorder=5, label='Min Volatility')

plt.xlabel('Volatility (Std. Deviation)')
plt.ylabel('Expected Annual Return')
plt.title('Exact Efficient Frontier (20-Ticker Portfolio)')
plt.grid(True)
plt.legend()
plt.show()
