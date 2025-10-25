"""
Technical Indicators Module
Contains functions to calculate common technical indicators for stock analysis.
"""

import pandas as pd
import numpy as np


def compute_sma(series, window=20):
    """
    Compute Simple Moving Average.
    
    Args:
        series: Price series (e.g., Close prices)
        window: Rolling window size
        
    Returns:
        Series with SMA values
    """
    return series.rolling(window=window).mean()


def compute_ema(series, window=20):
    """
    Compute Exponential Moving Average.
    
    Args:
        series: Price series (e.g., Close prices)
        window: EMA period
        
    Returns:
        Series with EMA values
    """
    return series.ewm(span=window, adjust=False).mean()


def compute_rsi(series, window=14):
    """
    Compute Relative Strength Index.
    
    Args:
        series: Price series (e.g., Close prices)
        window: RSI period (typically 14)
        
    Returns:
        Series with RSI values (0-100)
    """
    delta = series.diff()
    
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def compute_bollinger_bands(series, window=20, std_dev=2):
    """
    Compute Bollinger Bands.
    
    Args:
        series: Price series (e.g., Close prices)
        window: Rolling window size
        std_dev: Number of standard deviations
        
    Returns:
        Tuple of (middle, upper, lower) bands
    """
    sma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    
    return sma, upper, lower


def compute_vwap(df, window=20):
    """
    Compute Volume Weighted Average Price.
    
    Args:
        df: DataFrame with High, Low, Close, Volume columns
        window: Rolling window size
        
    Returns:
        Series with VWAP values
    """
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    tpv = tp * df['Volume']
    
    return tpv.rolling(window).sum() / df['Volume'].rolling(window).sum()


def add_all_indicators(df, sma_window=20, ema_window=20, rsi_window=14, 
                       bb_window=20, vwap_window=20):
    """
    Add all technical indicators to a DataFrame.
    
    Args:
        df: DataFrame with OHLCV columns
        sma_window: SMA period
        ema_window: EMA period
        rsi_window: RSI period
        bb_window: Bollinger Bands period
        vwap_window: VWAP period
        
    Returns:
        DataFrame with indicator columns added
    """
    df['SMA'] = compute_sma(df['Close'], sma_window)
    df['EMA'] = compute_ema(df['Close'], ema_window)
    df['RSI'] = compute_rsi(df['Close'], rsi_window)
    
    bb_middle, bb_upper, bb_lower = compute_bollinger_bands(df['Close'], bb_window)
    df['BB_Middle'] = bb_middle
    df['BB_Upper'] = bb_upper
    df['BB_Lower'] = bb_lower
    
    df['VWAP'] = compute_vwap(df, vwap_window)
    
    return df
