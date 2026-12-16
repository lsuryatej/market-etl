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


def compute_macd(series, fast=12, slow=26, signal=9):
    """
    Compute Moving Average Convergence Divergence.

    Args:
        series: Price series (e.g., Close prices)
        fast: Fast EMA period
        slow: Slow EMA period
        signal: Signal line EMA period

    Returns:
        Tuple of (macd_line, signal_line, histogram)
    """
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)

    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def compute_stochastic(df, window=14, smooth_k=3, smooth_d=3):
    """
    Compute Stochastic Oscillator.

    Args:
        df: DataFrame with High, Low, Close columns
        window: Lookback period for the raw %K
        smooth_k: Smoothing window applied to raw %K
        smooth_d: Smoothing window applied to %K to produce %D

    Returns:
        Tuple of (%K, %D) series, both in the 0-100 range
    """
    lowest_low = df['Low'].rolling(window=window).min()
    highest_high = df['High'].rolling(window=window).max()

    raw_k = 100 * (df['Close'] - lowest_low) / (highest_high - lowest_low)
    percent_k = raw_k.rolling(window=smooth_k).mean()
    percent_d = percent_k.rolling(window=smooth_d).mean()

    return percent_k, percent_d


def add_all_indicators(df, sma_window=20, ema_window=20, rsi_window=14,
                       bb_window=20, vwap_window=20, macd_fast=12,
                       macd_slow=26, macd_signal=9, stoch_window=14,
                       stoch_smooth_k=3, stoch_smooth_d=3):
    """
    Add all technical indicators to a DataFrame.

    Args:
        df: DataFrame with OHLCV columns
        sma_window: SMA period
        ema_window: EMA period
        rsi_window: RSI period
        bb_window: Bollinger Bands period
        vwap_window: VWAP period
        macd_fast: MACD fast EMA period
        macd_slow: MACD slow EMA period
        macd_signal: MACD signal line EMA period
        stoch_window: Stochastic oscillator lookback period
        stoch_smooth_k: Stochastic %K smoothing window
        stoch_smooth_d: Stochastic %D smoothing window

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

    macd_line, signal_line, histogram = compute_macd(
        df['Close'], macd_fast, macd_slow, macd_signal
    )
    df['MACD'] = macd_line
    df['MACD_Signal'] = signal_line
    df['MACD_Histogram'] = histogram

    percent_k, percent_d = compute_stochastic(
        df, stoch_window, stoch_smooth_k, stoch_smooth_d
    )
    df['Stoch_K'] = percent_k
    df['Stoch_D'] = percent_d

    return df
