import os
import sys
import joblib

# Ensure local project directory is at top priority in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.utils import ensure_directories, setup_logger

logger = setup_logger()

def load_and_preprocess_data(test_size=0.2, random_state=42):
    """
    Loads the Breast Cancer Wisconsin dataset, performs split and standard scaling,
    and saves the scaler object for deployment inference.
    """
    ensure_directories()
    
    logger.info("Loading Breast Cancer Wisconsin dataset from sklearn...")
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names
    
    logger.info(f"Dataset shape: {X.shape}, target classes: {target_names}")
    
    # Train-test split (80/20 standard)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Split completed: Train shape={X_train.shape}, Test shape={X_test.shape}")
    
    # Initialize and fit StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler to the models directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scaler_path = os.path.join(base_dir, "models", "scaler.joblib")
    
    logger.info(f"Saving StandardScaler to {scaler_path}...")
    joblib.dump(scaler, scaler_path)
    
    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(feature_names),
        "target_names": list(target_names),
        "scaler": scaler
    }
