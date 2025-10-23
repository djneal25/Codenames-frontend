import pytest
from datetime import datetime, timedelta
import pandas as pd
from src.data.data_loader import load_stock_data

def test_valid_ticker():
    """Test loading valid ticker data"""
    result = load_stock_data("AAPL", 
                           "2023-01-01", 
                           "2023-12-31")
    assert isinstance(result, pd.DataFrame)
    assert not result.empty