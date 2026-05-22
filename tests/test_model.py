import os
import pytest
import numpy as np
from src.model import create_model, train_model, evaluate_model, save_model, load_model

def test_model_lifecycle():
    """
    Tests model instantiation, training, scoring, evaluation,
    saving, and reloading cycles.
    """
    # 1. Initialize Model
    model = create_model(n_estimators=10, max_depth=3, random_state=42)
    assert model.n_estimators == 10
    assert model.max_depth == 3
    
    # 2. Mock some training data
    # Let's say 20 samples, 30 features
    np.random.seed(42)
    X_train = np.random.randn(20, 30)
    y_train = np.random.randint(0, 2, size=20)
    
    X_test = np.random.randn(10, 30)
    y_test = np.random.randint(0, 2, size=10)
    
    # 3. Train Model
    trained_model = train_model(model, X_train, y_train)
    assert hasattr(trained_model, "classes_")
    
    # 4. Evaluate Model
    metrics = evaluate_model(trained_model, X_test, y_test)
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "predictions" in metrics
    
    # Metrics should be valid floating percentages between 0.0 and 1.0
    for key in ["accuracy", "precision", "recall", "f1_score"]:
        assert 0.0 <= metrics[key] <= 1.0
        
    assert len(metrics["predictions"]) == 10
    
    # 5. Save & Load Model
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_model_path = os.path.join(base_dir, "models", "test_model.joblib")
    
    save_path = save_model(trained_model, test_model_path)
    assert os.path.exists(save_path)
    
    loaded_model = load_model(test_model_path)
    assert loaded_model.n_estimators == 10
    assert loaded_model.max_depth == 3
    
    # Clean up test model artifact
    if os.path.exists(test_model_path):
        os.remove(test_model_path)
