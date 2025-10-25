"""
Data Loader Module
Downloads stock market data using yfinance and saves it as Parquet files.
"""

import argparse
import time
import pandas as pd
import yfinance as yf


def download_data(symbol, start_date, end_date, max_retries=3, retry_delay=5):
    """
    Download stock data with retry logic.
    
    Args:
        symbol: Stock symbol (e.g., 'RELIANCE.NS')
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        max_retries: Maximum number of retry attempts
        retry_delay: Delay between retries in seconds
        
    Returns:
        DataFrame with stock data
        
    Raises:
        Exception: If all retry attempts fail
    """
    for attempt in range(max_retries):
        try:
            print(f"Attempt {attempt + 1}/{max_retries}: Downloading {symbol}...")
            df = yf.download(
                symbol,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                progress=False
            )
            
            if df.empty:
                raise ValueError(f"No data retrieved for symbol {symbol}")
            
            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] if col[1] == symbol else col[0] for col in df.columns]
            
            print(f"Successfully downloaded {len(df)} rows of data")
            return df
            
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {str(e)}")
            if attempt < max_retries - 1:
                print(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                print(f"All {max_retries} attempts failed.")
                raise


def main():
    """Main function to handle CLI arguments and execute data download."""
    parser = argparse.ArgumentParser(
        description='Download stock market data and save as Parquet file'
    )
    parser.add_argument(
        '--symbol',
        type=str,
        required=True,
        help='Stock symbol (e.g., RELIANCE.NS)'
    )
    parser.add_argument(
        '--start',
        type=str,
        required=True,
        help='Start date in YYYY-MM-DD format'
    )
    parser.add_argument(
        '--end',
        type=str,
        required=True,
        help='End date in YYYY-MM-DD format'
    )
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Output file path (e.g., data/reliance.parquet)'
    )
    
    args = parser.parse_args()
    
    # Download data
    df = download_data(args.symbol, args.start, args.end)
    
    # Save to Parquet
    df.to_parquet(args.out, index=True)
    print(f"Data successfully saved to {args.out}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
