import os
import sys
import argparse

# Ensure local project directory is at top priority in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import mlflow
import mlflow.sklearn
from src.utils import setup_logger, ensure_directories
from src.preprocess import load_and_preprocess_data
from src.model import create_model, train_model, evaluate_model, save_model

logger = setup_logger()

def run_training_pipeline(n_estimators=100, max_depth=None, random_state=42):
    """
    Executes the full end-to-end training pipeline.
    Loads & preprocesses data, trains a Random Forest Classifier, 
    evaluates its performance, and logs parameters, metrics, and models to MLflow.
    """
    ensure_directories()
    
    # Establish local MLflow directory tracking
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mlruns_path = os.path.join(base_dir, "mlruns")
    mlflow.set_tracking_uri(f"file:///{mlruns_path}".replace("\\", "/"))
    mlflow.set_experiment("breast_cancer_prediction_experiment")
    
    logger.info("Starting MLflow Run...")
    with mlflow.start_run() as run:
        # Preprocess dataset
        data = load_and_preprocess_data(random_state=random_state)
        
        # Instantiate and train model
        model = create_model(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
        model = train_model(model, data["X_train"], data["y_train"])
        
        # Evaluate model performance
        metrics = evaluate_model(model, data["X_test"], data["y_test"])
        
        # Log Hyperparameters to MLflow
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth if max_depth is not None else "None")
        mlflow.log_param("random_state", random_state)
        
        # Log Metrics to MLflow
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("precision", metrics["precision"])
        mlflow.log_metric("recall", metrics["recall"])
        mlflow.log_metric("f1_score", metrics["f1_score"])
        
        # Save local artifacts
        model_path = save_model(model)
        
        # Log standard artifact outputs and Scikit-Learn Model object to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="random_forest_model",
            registered_model_name="BreastCancerRFClassifier"
        )
        
        logger.info(f"MLflow Run ID: {run.info.run_id}")
        logger.info("Pipeline executed successfully and tracked metrics/artifacts.")
        
        # Output summary print for convenience
        print("\n" + "="*50)
        print("MLFLOW PIPELINE TRAINING SUMMARY")
        print("="*50)
        print(f"Run ID:    {run.info.run_id}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        print("="*50 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Breast Cancer Random Forest Classifier")
    parser.add_argument("--n_estimators", type=int, default=100, help="Number of trees in forest")
    parser.add_argument("--max_depth", type=int, default=None, help="Maximum depth of trees")
    parser.add_argument("--random_state", type=int, default=42, help="Seed used by the random number generator")
    
    args = parser.parse_args()
    run_training_pipeline(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state
    )
