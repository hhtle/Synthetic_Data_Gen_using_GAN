"""
The script fetches historical indices data for the past 25 years.
It calculates standard performance & risk metrics, and visualizes the results using Matplotlib.

This script is to be run in a Jupyter Notebook environment, where the visualizations will be displayed inline.

Author: Hannah Tollié
"""
# Import necessary libraries
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Define the indices to analyze
tickers = {
    '^GSPC': 'S&P 500',
    '^DJI': 'Dow Jones',
    '^IXIC': 'NASDAQ',
    '^FTSE': 'FTSE 100',
    '^GDAXI': 'DAX',
    '^FCHI': 'CAC 40',
    '^N225': 'Nikkei 225'
}
tickers_list = [*tickers.keys()]
tickers_names = [*tickers.values()]

implied_volatility_tickers = {}

def fetch_data(tickers_list: list = tickers_list, start_date: str = '2000-01-01', end_date: str = '2024-12-31', name_change: bool = True, changes: dict = tickers) -> pd.DataFrame:
    """
    Fetch historical data for the specified tickers and date range.

    Args:
        tickers_list (list, optional): List of ticker symbols to fetch data for. Defaults to tickers_list.
        start_date (str, optional): Start date for fetching data in 'YYYY-MM-DD' format. Defaults to '2000-01-01'.
        end_date (str, optional): End date for fetching data in 'YYYY-MM-DD' format. Defaults to '2024-12-31'.
        name_change (bool, optional): Whether to rename the columns based on the provided changes dictionary. Defaults to True.
        changes (dict, optional): A dictionary mapping original ticker symbols to new names for renaming columns. Defaults to tickers.

    Returns:
        pd.DataFrame: A DataFrame containing the historical data for the specified tickers and date range.
    """
    data = yf.download(tickers_list, interval='1d', start=start_date, end=end_date)
    if name_change:
        data.rename(columns=changes, inplace=True)
    return data

data = fetch_data()

def get_prices(data: pd.DataFrame = data, ticker_names: list = tickers_names, 
               financial_instrument: str = 'Close', get_missing_values_info: bool = True) -> pd.DataFrame:
    """
    This function extracts the specified financial instrument (e.g., 'Close' prices) for the given ticker names from the data.
    It also provides information about missing values, start date, and end date for each ticker if get_missing_values_info is set to True.
    It reset the data frame index to date object.

    Args:
        data (pd.DataFrame, optional): [description]. Defaults to data.
        ticker_names (list, optional): [description]. Defaults to list(tickers.values()).
        financial_instrument (list, optional): [description]. Defaults to ['Close']. Note: This should be a list of column names in the data DataFrame, such as ['Close'], ['Open'], ['High'], ['Low'], or ['Volume'].
        get_missing_values_info (bool, optional): [description]. Defaults to True.
    Returns:
        pd.DataFrame: A DataFrame containing the specified financial instrument for the given ticker names, with the index set to date only (removing time component).
    """
    # Select the requested financial instrument(s)
    prices_df = data[financial_instrument]
    prices_df.index = prices_df.index.date

    if get_missing_values_info:
        # if financial_instrument is not 'Close':
        #     print("Warning: 'Close' is not in the specified financial_instrument list. Missing values info will not be displayed.")
        #     return prices_df
        for indice in ticker_names:
            print(f"{indice}: \
            \n \t {prices_df[indice].isna().sum()} missing values. \
            \n \t Start date: {prices_df[indice].index.min()}. \
            \n \t End date: {prices_df[indice].index.max()}.\n")
    return prices_df

def visualize_indice_instrument(data: pd.DataFrame, ticker_names: list = list(tickers.values()), financial_instrument: str = 'Close'):
    plt.figure(figsize=(14, 7))
    for indice in ticker_names:
        plt.plot(data[financial_instrument][indice], label=indice)
    plt.title('Historical Closing Prices of Major Indices (2000-2024)')
    plt.xlabel('Date')
    plt.ylabel('Closing Price')
    plt.legend()
    plt.grid()
    plt.show()

def save_to_csv(data: pd.DataFrame, file_name: str = 'data', file_dir: str = ''):
    data.to_csv(file_dir + file_name + '.csv', index = True)

if __name__ == '__main__':
    data = fetch_data()
    Close_prices = get_prices(data=data, ticker_names=tickers_names, financial_instrument='Close', get_missing_values_info=True)
    visualize_indice_instrument(data=data, financial_instrument='Close')