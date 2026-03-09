import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math
from Data_Fetch import fetch_data, get_prices
from Data_Fetch import tickers, tickers_names

# Fetch the data
data = fetch_data()
df = get_prices(data=data, ticker_names=tickers_names, financial_instrument='Close', get_missing_values_info=True)
# Extract Close prices and forward fill missing values
close_prices = df.copy()
close_prices.index = pd.to_datetime(close_prices.index)
for indice in tickers_names:
    min_date = close_prices[indice].index.min()
    # forward fill missing values after the minimum date
    close_prices[indice] = close_prices[indice].ffill()

# Compute and plot the percentage change
pct_change_df = close_prices.pct_change().dropna() * 100

def plot_percentage_change(pct_change_df: pd.DataFrame, tickers: dict):
    n_tickers = len(pct_change_df.columns)
    n_cols = 2
    n_rows = math.ceil(n_tickers / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    axes = axes.flatten()

    for i, ticker in enumerate(pct_change_df.columns):
        ax = axes[i]
        data = pct_change_df[ticker].dropna()
        mu, sigma = data.mean(), data.std()

        ax.plot(data, label=f'{ticker} % Change')

        ax.axhline(mu, label=f'Mean ({mu:.2f})', color='red', linestyle='-.')
        ax.axhline(mu + sigma, color='green', linestyle='--', alpha=0.5, label=f'Std Dev ({mu:.2f} +/- {sigma:.2f})')
        ax.axhline(mu - sigma, color='green', linestyle='-.', alpha=0.5)
        ax.axhline(mu + 1.96 * sigma, color='blue', linestyle='-.', alpha=0.5, label=f'95% CI ({mu:.2f} +/- {1.96 * sigma:.2f})')
        ax.axhline(mu - 1.96 * sigma, color='blue', linestyle='-.', alpha=0.5)

        ax.set_title(f'Pourcentage change in the {ticker} index value across time')
        ax.set_xlabel('Time (years)')
        ax.set_ylabel(f'Pourcentage change')
        ax.legend(fontsize='x-small', loc='upper right')
        ax.grid(True, alpha=0.3)

        if len(axes) > n_tickers:
            axes[-1].axis('off')

    plt.tight_layout()
    plt.show()

def plot_percentage_change_rolling_window(pct_change_df: pd.DataFrame, tickers: dict, rolling_window: int = 126):
    """
    Plots the percentage change of the specified tickers over time with rolling mean and standard deviation.
    Args:
        pct_change_df (pd.DataFrame): A DataFrame containing the percentage change of the tickers.
        tickers (dict): A dictionary mapping ticker symbols to their corresponding names.
        rolling_window (int, optional): The window size for calculating the rolling mean and standard deviation. Defaults to 126 (approximately 6 months of trading days).
    """
    n_tickers = len(pct_change_df.columns)
    n_cols = 2
    n_rows = math.ceil(n_tickers / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    axes = axes.flatten()

    for i, ticker in enumerate(pct_change_df.columns):
        ax = axes[i]
        data = pct_change_df[ticker].dropna()
        rolling_mean = data.rolling(window=rolling_window).mean()
        rolling_std = data.rolling(window=rolling_window).std()

        ax.plot(data, label=f'{ticker} % Change')

        ax.plot(rolling_mean, label='Rolling Mean (1/2 Year)', color='red')
        ax.plot(1.96 * rolling_std, label='Rolling 95% interval (1/2 Year)', color='green', linestyle='--')
        ax.plot(-1.96 * rolling_std, color='green', linestyle='--')

        ax.set_title(f'Pourcentage change in the {ticker} index value across time')
        ax.set_xlabel('Time (years)')
        ax.set_ylabel(f'Pourcentage change')
        ax.legend(fontsize='x-small', loc='upper right')
        ax.grid(True, alpha=0.3)

        if len(axes) > n_tickers:
            axes[-1].axis('off')

    plt.tight_layout()
    plt.show()


def plot_pct_change_distribution(pct_change_df: pd.DataFrame, tickers: dict):
    """
    Plots the percentage change distribution of the specified tickers over time.

    Args:
        pct_change_df (pd.DataFrame): A DataFrame containing the percentage change of the tickers.
        tickers (dict): A dictionary mapping ticker symbols to their corresponding names.
    """
    
    # 1. Setup the grid (4 rows, 2 columns for your 7 tickers)
    n_tickers = len(pct_change_df.columns)
    n_cols = 2
    n_rows = math.ceil(n_tickers / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    axes = axes.flatten()  # Flatten the 2D grid into a 1D list for easy access

    # 2. Populate the subplots
    for i, ticker in enumerate(pct_change_df.columns):
        ax = axes[i]
        data = pct_change_df[ticker].dropna()
        mu, sigma = data.mean(), data.std()

        # Main Histogram
        ax.hist(data, bins=60, density=True, alpha=0.6, color='g')

        # Statistical Lines
        ax.axvline(mu, color='red', linestyle='-.', label=f'Mean ({mu:.4f})')
        ax.axvline(mu + sigma, color='green', linestyle='-.', alpha=0.5, label=f'Std Dev ({mu:.2f} +/- {sigma:.2f})')
        ax.axvline(mu - sigma, color='green', linestyle='-.', alpha=0.5)
        ax.axvline(mu + 1.96 * sigma, color='blue', linestyle='-.', alpha=0.5, label=f'95% CI ({mu:.2f} +/- {1.96 * sigma:.2f})')
        ax.axvline(mu - 1.96 * sigma, color='blue', linestyle='-.', alpha=0.5)

        # Subplot Formatting
        ax.set_title(f'Distribution: {ticker}', fontsize=14)
        ax.set_xlabel('Daily % Change')
        ax.set_ylabel('Density')
        ax.legend(fontsize='x-small', loc='upper right')
        ax.grid(True, alpha=0.3)

    # 3. Clean up: Hide the empty 8th subplot (since you have 7 tickers)
    ax_corr = axes[7]
    correlation_matrix = pct_change_df.corr()

    # Use imshow on the specific subplot axis
    im = ax_corr.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)

    # Add colorbar specifically for this subplot
    fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)

    tick_labels = list(tickers.values())
    ax_corr.set_xticks(np.arange(len(tick_labels)))
    ax_corr.set_yticks(np.arange(len(tick_labels)))
    ax_corr.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)
    ax_corr.set_yticklabels(tick_labels, fontsize=8)

    ax_corr.set_title('Correlation Matrix', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.show()

def compute_performance_metrics(close_prices: pd.DataFrame, tickers: dict):
    """
    Computes and prints performance metrics (mean, standard deviation, Sharpe ratio) for each ticker.

    Args:
        close_prices (pd.DataFrame): A DataFrame containing the closing prices of the tickers.
        tickers (dict): A dictionary mapping ticker symbols to their corresponding names.
    """
    metrics = {}

    print("Performance Metrics:")
    for ticker in close_prices.columns:
        data = close_prices[ticker].dropna()
        data.index = pd.to_datetime(data.index)

            # Total Return
        total_return = (data.iloc[-1] / data.iloc[0]) - 1
            # CAGR (Compound Annual Growth Rate)
        num_years = len(data) / 252
        cagr = (data.iloc[-1] / data.iloc[0])**(1 / num_years) - 1
            # Annualized Arithmetic Mean Return
        daily_returns = data.pct_change().dropna()
        annual_mean_return = daily_returns.mean() * 252
            # Best and Worst Year
        annual_prices = data.resample('YE').last()
        annual_returns = annual_prices.pct_change().dropna()
        
        best_yearly_return = annual_returns.max()
        best_year = annual_returns.idxmax().year

        worst_yearly_return = annual_returns.min()
        worst_year = annual_returns.idxmin().year

        print(f"Best Year: {best_year} with a return of {best_yearly_return:.2%}")
        print(f"Worst Year: {worst_year} with a return of {worst_yearly_return:.2%}\n")
            # Store metrics in the dictionary
        metrics[ticker] = {
                'Total Return (%)': round(total_return * 100, 2),
                'CAGR (%)': round(cagr * 100, 2),
                'Annual Mean Return (%)': round(annual_mean_return * 100, 2),
                'Best Year (%)': round(best_yearly_return * 100, 2),
                'Worst Year (%)': round(worst_yearly_return * 100, 2)
        }

    return pd.DataFrame(metrics).T
    
def compute_risk_metrics(close_prices: pd.DataFrame, tickers: dict):
    """
    Computes and prints risk metrics (volatility, Sharpe ratio) for each ticker.

    Args:
        close_prices (pd.DataFrame): A DataFrame containing the closing prices of the tickers.
        tickers (dict): A dictionary mapping ticker symbols to their corresponding names.
    """
    risk_metrics = {}
    print("Risk Metrics:")
    for ticker in close_prices.columns:
        data = close_prices[ticker].dropna()
        data.index = pd.to_datetime(data.index)
        daily_returns = data.pct_change().dropna()
            # annual volatility
        annual_volatility = daily_returns.std() * np.sqrt(252)
        print(f"Annualized Volatility for {ticker}: {annual_volatility:.2%}")
            # Max Drawdown
        cumulative_max = data.cummax()
        max_dd = abs((data - cumulative_max) / cumulative_max).max()
        print(f"Maximum Drawdown for {ticker}: {max_dd:.2%}")
            # Value at Risk (VaR) at 95% confidence level
        var_95 = np.percentile(daily_returns, 5)
        print(f"Daily VaR at 95% confidence level for {ticker}: {var_95:.2%}\n")
            # Store metrics in the dictionary
        risk_metrics[ticker] = {
                'Annual Volatility (%)': round(annual_volatility * 100, 2),
                'Max Drawdown (%)': round(max_dd * 100, 2),
                'Daily VaR 95% (%)': round(var_95 * 100, 2)
            }
    return pd.DataFrame(risk_metrics).T

def compute_risk_adjusted_metrics(close_prices: pd.DataFrame, tickers: dict, risk_free_rate: float = 0.02):
    """
    Computes and prints risk-adjusted performance metrics (Sharpe ratio) for each ticker.

    Args:
        close_prices (pd.DataFrame): A DataFrame containing the closing prices of the tickers.
        tickers (dict): A dictionary mapping ticker symbols to their corresponding names.
        risk_free_rate (float, optional): The annual risk-free rate used for Sharpe ratio calculation. Defaults to 0.02 (2%).
    """
    risk_adjusted_metrics = {}
    rf_daily = (1 + risk_free_rate)**(1/252) - 1

    print("Risk-Adjusted Performance Metrics:")
    for ticker in close_prices.columns:
        data = close_prices[ticker].dropna()
        data.index = pd.to_datetime(data.index)
        daily_returns = data.pct_change().dropna()
            # Excess Return
        excess_returns = daily_returns - rf_daily
            # Sharpe Ratio
        sharpe_ratio = excess_returns.mean() / excess_returns.std()* np.sqrt(252) if excess_returns.std() != 0 else 0
        print(f"Sharpe Ratio for {ticker}: {sharpe_ratio:.2f}\n")
            # Sortino Ratio
        downside_returns = daily_returns[daily_returns < 0]
        downside_std = downside_returns.std() * np.sqrt(252)
        annual_return = daily_returns.mean() * 252
        sortino_ratio = (annual_return - risk_free_rate) / downside_std
            # Calmar Ratio
        num_years = len(data) / 252
        cagr = (data.iloc[-1] / data.iloc[0])**(1 / num_years) - 1
        cum_max = data.cummax()
        max_dd = abs((data - cum_max) / cum_max).max()
        calmar_ratio = cagr / abs(max_dd)

            # Store metrics in the dictionary
        risk_adjusted_metrics[ticker] = {
            'Sharpe Ratio': round(sharpe_ratio, 2),
            'Sortino Ratio': round(sortino_ratio, 2),
            'Calmar Ratio': round(calmar_ratio, 2)
        }
    return pd.DataFrame(risk_adjusted_metrics).T

if __name__ == "__main__":
    plot_percentage_change(pct_change_df, tickers)
    plot_percentage_change_rolling_window(pct_change_df, tickers)
    plot_pct_change_distribution(pct_change_df, tickers)
    performance_metrics = compute_performance_metrics(close_prices, tickers)
    print(performance_metrics)
    risk_metrics = compute_risk_metrics(close_prices, tickers)
    print(risk_metrics)
    risk_adjusted_metrics = compute_risk_adjusted_metrics(close_prices, tickers)
    print(risk_adjusted_metrics)