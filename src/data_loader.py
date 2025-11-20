import os
import pandas as pd


def load_data(path: str = "/Users/ariel/github/heart_disease_classification_project/data/heart.csv") -> pd.DataFrame:
    """
    Loads the heart disease dataset from the specified path.

    Args:
        path: Relative path to the CSV file inside the project.

    Returns:
        A pandas DataFrame containing the dataset.

    Raises:
        FileNotFoundError: if the CSV file does not exist.
    """
    abs_path = os.path.abspath(path)

    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"❌ Dataset not found at: {abs_path}")

    df = pd.read_csv(abs_path)

    if "HeartDisease" not in df.columns:
        raise ValueError("❌ Dataset missing required column: 'HeartDisease'")

    return df