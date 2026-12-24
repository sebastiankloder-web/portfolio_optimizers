import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# Full portfolio holdings (all 20 tickers)
current_holdings = {
    'CBU':  2631,
    'NEE':   323,
    'DE':   1935,
    'MCFT':   43,
    'NVDA':  191,
    'GOOGL': 386,
    'DKS':   136,
    'ANET':   37,
    'FE':      5,
    'SCHG': 3743,
    'VGT':  2458,
    'FNDX':  221,
    'FNDF':  321,
    'SCHF':  107,
    'FTEC':  978,
    'VOO':  2017,
    'IJH':    73,
    'VDE':   164,
    'SCHD':   34,
    'IBIT':   26,
}

# Automatically include every ticker in your portfolio
selected = list(current_holdings.keys())

# Total account value (set to 28000 if deploying cash, or use sum(current_holdings.values()))
portfolio_value = 28000

# Download historical data and drop any tickers that fail to load
table = yf.download(selected, start='2021-01-01', end='2026-12-09', auto_adjust=True)['Close']
table = table.dropna(axis=1, how='all')
selected = [s for s in selected if s in table.columns]
table = table[selected]

# Calculate daily and annual returns
returns_daily = table.pct_change().dropna()
returns_annual = returns_daily.mean() * 250

# Calculate daily and annual covariance
cov_daily = returns_daily.cov()
cov_annual = cov_daily * 250

# Simulate portfolios
num_assets = len(selected)
num_portfolios = 50000
np.random.seed(33)

port_returns, port_volatility, sharpe_ratio, stock_weights = [], [], [], []

for _ in range(num_portfolios):
    weights = np.random.random(num_assets)
    weights /= np.sum(weights)
    returns = np.dot(weights, returns_annual)
    volatility = np.sqrt(np.dot(weights.T, np.dot(cov_annual, weights)))
    sharpe_ratio.append(returns / volatility)
    port_returns.append(returns)
    port_volatility.append(volatility)
    stock_weights.append(weights)

# Build DataFrame
portfolio = {
    'Returns': port_returns,
    'Volatility': port_volatility,
    'Sharpe Ratio': sharpe_ratio,
}
for counter, symbol in enumerate(selected):
    portfolio[symbol + ' Weight'] = [w[counter] for w in stock_weights]

column_order = ['Returns', 'Volatility', 'Sharpe Ratio'] + [s + ' Weight' for s in selected]
df = pd.DataFrame(portfolio)[column_order]

# Locate optimal portfolios
sharpe_portfolio = df.loc[df['Sharpe Ratio'].idxmax()]
min_variance_port = df.loc[df['Volatility'].idxmin()]

latest_prices = table.iloc[-1]

def print_rebalance_plan(title, portfolio_series, total_value, current_pos):
    print(f"\n--- {title} (${total_value:,.2f}) ---")
    print(f"Expected Annual Return: {portfolio_series['Returns']:.2%}")
    print(f"Annual Volatility:      {portfolio_series['Volatility']:.2%}")
    print(f"Sharpe Ratio:           {portfolio_series['Sharpe Ratio']:.2f}")
    print(f"\n{'Ticker':<6} {'Weight':>7} {'Target ($)':>11} {'Current ($)':>12} {'Action ($)':>12} {'Shares':>8}")
    print("-" * 62)

    # Sort holdings from largest target weight to smallest
    sorted_symbols = sorted(selected, key=lambda s: portfolio_series[f'{s} Weight'], reverse=True)

    for symbol in sorted_symbols:
        weight = portfolio_series[f'{symbol} Weight']
        target_val = weight * total_value
        curr_val = current_pos.get(symbol, 0)
        diff = target_val - curr_val
        price = latest_prices[symbol]
        shares_diff = diff / price

        action = f"+${diff:,.2f}" if diff >= 0 else f"-${abs(diff):,.2f}"
        print(f"{symbol:<6} {weight:7.2%} {target_val:11,.2f} {curr_val:12,.2f} {action:>12} {shares_diff:+8.2f}")

print_rebalance_plan("Max Sharpe Ratio Rebalance", sharpe_portfolio, portfolio_value, current_holdings)
print_rebalance_plan("Min Volatility Rebalance", min_variance_port, portfolio_value, current_holdings)

# Plot Efficient Frontier
plt.style.use('seaborn-v0_8-dark')
df.plot.scatter(x='Volatility', y='Returns', c='Sharpe Ratio',
                cmap='RdYlGn', edgecolors='black', figsize=(10, 8), grid=True)
plt.scatter(x=sharpe_portfolio['Volatility'], y=sharpe_portfolio['Returns'], c='red', marker='D', s=200, label='Max Sharpe')
plt.scatter(x=min_variance_port['Volatility'], y=min_variance_port['Returns'], c='blue', marker='D', s=200, label='Min Volatility')
plt.xlabel('Volatility (Std. Deviation)')
plt.ylabel('Expected Returns')
plt.title('Efficient Frontier')
plt.legend()
plt.show()