import pandas as pd


def load_data(filepath):
    """
    Load the customer churn dataset.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """
    return pd.read_csv(filepath)