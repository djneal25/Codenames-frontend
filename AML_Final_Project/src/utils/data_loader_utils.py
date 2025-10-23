import pandas as pd
import numpy as np

def calculate_sma(data: pd.DataFrame, window: int, column: str = 'Close') -> pd.Series:
    """
    Calculate Simple Moving Average
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        window (int): Window size for moving average
        column (str): Column name to calculate SMA for
        
    Returns:
        pd.Series: Series containing SMA values
    """
    return data[column].rolling(window=window).mean()


def calculate_wma(data: pd.DataFrame, window: int, column: str = 'Close') -> pd.Series:
    """
    Calculate Weighted Moving Average
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        window (int): Window size for moving average
        column (str): Column name to calculate WMA for
        
    Returns:
        pd.Series: Series containing WMA values
    """
    weights = pd.Series(range(1, window + 1))
    wma = data[column].rolling(window=window).apply(
        lambda x: sum(weights * x) / weights.sum()
    )
    return wma


def calculate_momentum(data: pd.DataFrame, period: int, column: str = 'Close') -> pd.Series:
    """
    Calculate Momentum indicator
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        period (int): Period for momentum calculation
        column (str): Column name to calculate momentum for
        
    Returns:
        pd.Series: Series containing momentum values
    """
    return data[column].diff(period)

def calculate_stochastic_oscillator(data: pd.DataFrame, k_window: int = 14, d_window: int = 3) -> pd.DataFrame:
    """
    Calculate Stochastic Oscillator
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        k_window (int): Window size for %K
        d_window (int): Window size for %D
        
    Returns:
        pd.DataFrame: DataFrame containing %K and %D values
    """
    low_min = data['Low'].rolling(window=k_window).min()
    high_max = data['High'].rolling(window=k_window).max()
    
    data['%K'] = 100 * ((data['Close'] - low_min) / (high_max - low_min))
    data['%D'] = data['%K'].rolling(window=d_window).mean()
    
    return data[['%K', '%D']]

def calculate_rsi(data: pd.DataFrame, period: int = 14, column: str = 'Close') -> pd.Series:
    """
    Calculate Relative Strength Index (RSI)
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        period (int): Period for RSI calculation
        column (str): Column name to calculate RSI for
        
    Returns:
        pd.Series: Series containing RSI values
    """
    delta = data[column].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

def calculate_macd(data: pd.DataFrame, short_window: int = 12, long_window: int = 26, signal_window: int = 9, column: str = 'Close') -> pd.DataFrame:
    """
    Calculate Moving Average Convergence Divergence (MACD)
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        short_window (int): Short-term EMA window
        long_window (int): Long-term EMA window
        signal_window (int): Signal line EMA window
        column (str): Column name to calculate MACD for
        
    Returns:
        pd.DataFrame: DataFrame containing MACD and Signal line values
    """
    ema_short = data[column].ewm(span=short_window, adjust=False).mean()
    ema_long = data[column].ewm(span=long_window, adjust=False).mean()
    
    data['MACD'] = ema_short - ema_long
    data['Signal_Line'] = data['MACD'].ewm(span=signal_window, adjust=False).mean()
    
    return data[['MACD', 'Signal_Line']]  

def calculate_larry_williams_r(data: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Calculate Larry Williams %R indicator
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        window (int): Window size for %R calculation
        
    Returns:
        pd.Series: Series containing %R values
    """
    high_max = data['High'].rolling(window=window).max()
    low_min = data['Low'].rolling(window=window).min()
    
    percent_r = -100 * ((high_max - data['Close']) / (high_max - low_min))
    
    return percent_r

def calculate_accumulation_distribution_oscillator(data: pd.DataFrame) -> pd.Series:
    """
    Calculate Accumulation/Distribution Oscillator
    
    Args:
        data (pd.DataFrame): DataFrame containing price and volume data
        
    Returns:
        pd.Series: Series containing A/D Oscillator values
    """
    ad = ((data['Close'] - data['Low']) - (data['High'] - data['Close'])) / (data['High'] - data['Low'])
    ad = ad.fillna(0) * data['Volume']
    ad_oscillator = ad.cumsum()
    
    return ad_oscillator

def calculate_commodity_channel_index(data: pd.DataFrame, window: int = 20, column: str = 'Close') -> pd.Series:
    """
    Calculate Commodity Channel Index (CCI)
    
    Args:
        data (pd.DataFrame): DataFrame containing price data
        window (int): Window size for CCI calculation
        column (str): Column name to calculate CCI for
        
    Returns:
        pd.Series: Series containing CCI values
    """
    tp = (data['High'] + data['Low'] + data[column]) / 3
    sma = tp.rolling(window=window).mean()
    mad = tp.rolling(window=window).apply(lambda x: np.fabs(x - x.mean()).mean())
    
    cci = (tp - sma) / (0.015 * mad)
    
    return cci

