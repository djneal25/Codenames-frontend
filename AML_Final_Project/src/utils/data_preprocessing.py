import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(filepath: str):
    """
    Load data from a CSV file and preprocess it.
    """
    df = pd.read_csv(filepath)

    return df

def split_and_scale_data(X, y, test_size=0.2, random_state=42):

    pass