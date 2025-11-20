import joblib
import os

def load_model(path: str):
    """
    Loads the trained model pipeline (.pkl file).
    Returns the loaded model.
    """
    abs_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", path))

    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Model file not found at {abs_path}")

    model = joblib.load(abs_path)
    return model