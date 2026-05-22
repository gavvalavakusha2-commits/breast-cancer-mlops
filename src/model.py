import os
import sys
import joblib

# Ensure local project directory is at top priority in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.utils import setup_logger

logger = setup_logger()

def create_model(n_estimators=100, max_depth=None, random_state=42):
    """Initializes a Random Forest Classifier model."""
    logger.info(f"Initializing Random Forest with n_estimators={n_estimators}, max_depth={max_depth}")
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )

def train_model(model, X_train, y_train):
    """Trains the Random Forest model on training data."""
    logger.info("Training Random Forest model...")
    model.fit(X_train, y_train)
    logger.info("Model training completed successfully.")
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluates the model on test data and returns classification metrics."""
    logger.info("Evaluating model predictions on test partition...")
    predictions = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="binary")
    recall = recall_score(y_test, predictions, average="binary")
    f1 = f1_score(y_test, predictions, average="binary")
    
    logger.info(f"Metrics: Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "predictions": predictions
    }

def save_model(model, path=None):
    """Saves the trained model to a joblib file."""
    if path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(base_dir, "models", "model.joblib")
    
    # Ensure destination directory exists
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    logger.info(f"Saving model binary to {path}...")
    joblib.dump(model, path)
    return path

def load_model(path=None):
    """Loads a trained model from a joblib file."""
    if path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(base_dir, "models", "model.joblib")
        
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at {path}")
        
    logger.info(f"Loading model binary from {path}...")
    return joblib.load(path)
