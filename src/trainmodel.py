import os
import sys

# → Absolute path to the project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# → Add root to Python path
sys.path.insert(0, PROJECT_ROOT)


import logging
import os
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from data_loader import load_data
from src.preprocessing import build_preprocessor

np.int = int

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "heart_model.pkl"


def train_model(
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """
    Trains a Random Forest model with hyperparameter tuning and evaluation.
    
    Args:
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        cv_folds: Number of cross-validation folds
    
    Returns:
        Dictionary containing trained model, metrics, and best parameters
    """
    logger.info("Starting model training pipeline...")
    
    df = load_data()
    logger.info(f"Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    X = df.drop("HeartDisease", axis=1)
    y = df["HeartDisease"]
    
    logger.info(f"Class distribution - 0: {(y==0).sum()}, 1: {(y==1).sum()}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    logger.info(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    
    preprocessor = build_preprocessor()
    
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])
    
    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [5, 10, 15, None],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }
    
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    logger.info(f"Starting GridSearchCV with {len(param_grid['model__n_estimators']) * len(param_grid['model__max_depth']) * len(param_grid['model__min_samples_split']) * len(param_grid['model__min_samples_leaf'])} parameter combinations...")
    
    grid = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )
    
    grid.fit(X_train, y_train)
    
    logger.info(f"Best parameters: {grid.best_params_}")
    logger.info(f"Best CV F1-score: {grid.best_score_:.4f}")
    
    y_pred_train = grid.best_estimator_.predict(X_train)
    y_pred_test = grid.best_estimator_.predict(X_test)
    y_proba_test = grid.best_estimator_.predict_proba(X_test)[:, 1]
    
    train_metrics = _calculate_metrics(y_train, y_pred_train)
    test_metrics = _calculate_metrics(y_test, y_pred_test, y_proba_test)
    
    logger.info("=" * 50)
    logger.info("Training Metrics:")
    for metric_name, value in train_metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")
    
    logger.info("Test Metrics:")
    for metric_name, value in test_metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")
    logger.info("=" * 50)
    
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(grid.best_estimator_, MODEL_PATH)
    logger.info(f"Model saved to {MODEL_PATH}")
    
    return {
        "model": grid.best_estimator_,
        "grid": grid,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "best_params": grid.best_params_,
        "best_cv_score": grid.best_score_,
    }


def _calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
) -> Dict[str, float]:
    """Calculate classification metrics."""
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
    }
    
    if y_proba is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_proba)
    
    return metrics


if __name__ == "__main__":
    logger.info("Training pipeline finished successfully ✔️")