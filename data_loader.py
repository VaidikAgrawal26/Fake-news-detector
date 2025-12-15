import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(filepath="news.csv"):
    """
    Loads the dataset from a CSV file.
    
    Args:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataframe.
    """
    try:
        df = pd.read_csv(filepath)
        # Basic cleaning: Drop rows with missing values
        df = df.dropna()
        return df
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        return None

def prepare_data(df, test_size=0.2, random_state=42):
    """
    Splits the data into training and testing sets.
    
    Args:
        df (pd.DataFrame): The dataset.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed for reproducibility.
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Dataset must contain 'text' and 'label' columns.")
    
    X = df['text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test the loader
    df = load_data()
    if df is not None:
        print(f"Data loaded successfully. Shape: {df.shape}")
        X_train, X_test, y_train, y_test = prepare_data(df)
        print(f"Training set size: {len(X_train)}")
        print(f"Testing set size: {len(X_test)}")
