"""
Data Preprocessing Module
Handles resampling, timezone normalization, and missing value imputation.
"""

import pandas as pd


def preprocess_data(df, resample_freq=None):
    """
    Preprocess stock market data.
    
    Args:
        df: DataFrame with DatetimeIndex and OHLCV columns
        resample_freq: Optional frequency string for resampling (e.g., 'W', 'M')
        
    Returns:
        Processed DataFrame
    """
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Handle timezone if present
    if df.index.tz is not None:
        df.index = df.index.tz_convert('UTC').tz_localize(None)
    
    # Forward fill missing values
    df.fillna(method='ffill', inplace=True)
    
    # Backward fill any remaining NaN values at the start
    df.fillna(method='bfill', inplace=True)
    
    # Resampling if requested
    if resample_freq is not None:
        # Define aggregation logic for OHLCV
        ohlc_agg = {
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': 'last',
            'Volume': 'sum'
        }
        
        # Handle additional columns if present
        agg_dict = {col: 'first' for col in df.columns if col not in ohlc_agg}
        agg_dict.update(ohlc_agg)
        
        df = df.resample(resample_freq).agg(agg_dict)
        
        # Fill any gaps created by resampling
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)
    
    return df
