import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf  # Alternative to nasdaqdatalink

selected = ['DIA', 'AVDE', 'SCHD', 'SCHG', 'AVUV']

table = yf.download(selected, start='2021-01-01', end='2026-12-20', auto_adjust=True)['Close'][selected]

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

def print_holdings(title, portfolio_series, investment=10000):
    print(f"\n--- {title} ---")
    print(f"Expected Annual Return: {portfolio_series['Returns']:.2%}")
    print(f"Annual Volatility:      {portfolio_series['Volatility']:.2%}")
    print(f"Sharpe Ratio:           {portfolio_series['Sharpe Ratio']:.2f}")
    print("\nHoldings:")
    for symbol in selected:
        weight = portfolio_series[f'{symbol} Weight']
        dollars = weight * investment
        print(f"  {symbol:<5} {weight:6.2%}  (${dollars:,.2f})")

print_holdings("Max Sharpe Ratio Portfolio", sharpe_portfolio, investment=4000)
print_holdings("Min Volatility Portfolio", min_variance_port, investment=4000)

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