import yfinance as yf
import pandas as pd
from typing import Optional
from pathlib import Path
import logging
import time

from src.utils.data_loader_utils import (
    calculate_sma,
    calculate_wma,
    calculate_momentum,
    calculate_stochastic_oscillator,
    calculate_rsi,
    calculate_macd,
    calculate_larry_williams_r,
    calculate_accumulation_distribution_oscillator,
    calculate_commodity_channel_index

)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

def load_and_store_stock_data(
        ticker: str = "NVDA",
        start_date: str = "2018-01-01", 
        end_date: str = "2025-01-01",
        data_dir: str = RAW_DATA_DIR
        ) -> Optional[pd.DataFrame]:
    """
    Load stock data with error handling and retries
    
    Args:
        ticker (str): Stock ticker symbol
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        
    Returns:
        Optional[pd.DataFrame]: DataFrame with stock data or None if failed
    """

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    file_path = data_path / f"{ticker}.csv"
    try:
        # If file exists, load it
        if file_path.exists():
            logger.info(f"Loading existing data from {file_path}")

            return pd.read_csv(file_path)
        
        # Get new data
        logger.info(f"Fetching {ticker} data from {start_date} to {end_date}")
        stock = yf.Ticker(ticker)
        time.sleep(2)  # Rate limiting
        df = stock.history(start=start_date, end=end_date)
        
        # Save to CSV
        df.to_csv(file_path)
        logger.info(f"Data saved to {file_path}")

        return df
        
    except Exception as e:
        logger.error(f"Error processing {ticker}: {str(e)}")

        return None




def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to the DataFrame.
    
    Args:
        df (pd.DataFrame): DataFrame containing stock data
        
    Returns:
        pd.DataFrame: DataFrame with added technical indicators
    """
    from src.utils.data_loader_utils import (
        calculate_sma,
        calculate_wma,
        calculate_momentum,
        calculate_stochastic_oscillator
    )

    df['SMA_20'] = calculate_sma(df, window=20)
    df['WMA_20'] = calculate_wma(df, window=20)
    df['Momentum_10'] = calculate_momentum(df, period=10)
    
    stochastic_df = calculate_stochastic_oscillator(df)
    df['%K'] = stochastic_df['%K']
    df['%D'] = stochastic_df['%D']
    
    return df