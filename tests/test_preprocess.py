import os
import pytest
from src.preprocess import load_and_preprocess_data

def test_load_and_preprocess_data():
    """
    Tests that load_and_preprocess_data fetches, splits, and scales
    the Breast Cancer dataset successfully.
    """
    # Run preprocess function
    data = load_and_preprocess_data(test_size=0.2, random_state=42)
    
    # Assert data dict contains correct keys
    assert "X_train" in data
    assert "X_test" in data
    assert "y_train" in data
    assert "y_test" in data
    assert "feature_names" in data
    assert "target_names" in data
    assert "scaler" in data
    
    # Verify train-test split sizes
    # Original Breast Cancer dataset contains 569 samples and 30 features
    n_samples = 569
    n_features = 30
    
    # 80/20 train/test split of 569 samples:
    # 569 * 0.8 = 455.2 (~455 train)
    # 569 * 0.2 = 113.8 (~114 test)
    assert data["X_train"].shape[0] == 455
    assert data["X_test"].shape[0] == 114
    assert data["X_train"].shape[1] == n_features
    assert data["X_test"].shape[1] == n_features
    
    # Assert labels shape matches feature row shapes
    assert len(data["y_train"]) == 455
    assert len(data["y_test"]) == 114
    
    # Assert scaler binary exists on disk
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scaler_path = os.path.join(base_dir, "models", "scaler.joblib")
    assert os.path.exists(scaler_path)
