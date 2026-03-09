from Data_Fetch import *
import pandas as pd
import numpy as np

# Get the indices data from yfinance
raw_data = fetch_data()
# Get each subdataframe for each financial instrument
closes = get_prices(raw_data, financial_instrument ='Close', get_missing_values_info=False)
open_pr = get_prices(raw_data, financial_instrument ='Open', get_missing_values_info=False)
high = get_prices(raw_data, financial_instrument ='High', get_missing_values_info=False)
low = get_prices(raw_data, financial_instrument ='Low', get_missing_values_info=False)
volume = get_prices(raw_data, financial_instrument ='Volume', get_missing_values_info=False)
# Forward fill after the latest start of every indices date for each instrument
def complete_df(df):
    """
    Complete the dataframe with foward fill after the latest date data collection start for every columns.
    """
    latest_start_date = df.apply(lambda col: col.first_valid_index()).max()
    print(f"Last index to start start on: {latest_start_date}")
    df = df[latest_start_date:]
    df_filled = df.ffill()
    
    return df_filled
closes_filled = complete_df(closes)
open_pr_filled = complete_df(open_pr)
high_filled = complete_df(high)
low_filled = complete_df(low)
volume_filled = complete_df(volume)


# Get the implied volatility data for the indices (We focus on only one )
implied_volatility_tickers = {
    '^VIX': 'VIX'
    }
implied_vol_data = fetch_data(tickers_list=list(implied_volatility_tickers.keys()), name_change=True, changes = implied_volatility_tickers)
vix = implied_vol_data['Close']
vix = complete_df(vix)

# Create datasets for GAN, TimeGAN and FinGAN models input
def build_input_data(closes: pd.DataFrame = closes_filled, open_pr: pd.DataFrame = open_pr_filled, 
                    high: pd.DataFrame = high_filled, low: pd.DataFrame = low_filled, volume: pd.DataFrame = volume_filled,
                      vix: pd.DataFrame = vix):
    """
    Build the input data for the GANs (GAN, TimeGAN, FinGAN) by taking already filled single columned dataframes.
    Compute the log returns, intraday dynamic, and volume for each dataframe and concatenate them into three data dataframes for each model input.
    """
    returns_closes = np.log(closes / closes.shift(1))
    returns_closes.columns = [f"{col}_Ret" for col in returns_closes.columns]
    
    high_stretch = np.log(high / closes)
    high_stretch.columns = [f"{col}_HighStretch" for col in high_stretch.columns]

    low_stretch = np.log(low / closes)
    low_stretch.columns = [f"{col}_LowStretch" for col in low_stretch.columns]
    
    volume_change = np.log(   (volume / (volume.shift(1) + 1e-8)) * (1+ 1e-8)   )
    volume_change.columns = [f"{col}_Volume_Change" for col in volume_change.columns]
    
    vix.columns = [f"{col}" for col in vix.columns]
    # Concatenate the features into a single dataframe for each model input
    df_gan = returns_closes.copy().dropna()
    df_timegan = pd.concat([returns_closes, high_stretch, low_stretch, volume_change], axis = 1).dropna()
    df_fingan = pd.concat([returns_closes, high_stretch, low_stretch, volume_change, vix], axis = 1).dropna()
    return df_gan, df_timegan, df_fingan

if __name__ == "__main__":
    df_gan, df_timegan, df_fingan = build_input_data()
    df_gan.to_csv("Model/Data/df_gan.csv")
    df_timegan.to_csv("Model/Data/df_timegan.csv")
    df_fingan.to_csv("Model/Data/df_fingan.csv")
    print("Data saved successfully.")