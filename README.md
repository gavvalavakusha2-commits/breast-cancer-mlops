# Automated CI/CD MLOps Pipeline for Breast Cancer Prediction

This repository implements a complete, end-to-end, and production-ready MLOps project for automated breast cancer diagnostic prediction. The system utilizes machine learning best practices: modular engineering, automated unit testing, local metric tracking, Docker containerization, Kubernetes cluster orchestration, and automated GitHub Actions CI/CD pipelines.

---

## 🎗️ Project Overview

- **Dataset**: Breast Cancer Wisconsin (Diagnostic) Dataset from `sklearn.datasets`
- **Model**: Scikit-Learn `RandomForestClassifier` (100 Trees)
- **MLOps Stack**: MLflow, Pytest, Docker, Kubernetes (Minikube), GitHub Actions
- **User Interface**: Streamlit Dashboard with responsive design and custom glassmorphism styling
- **Student Name**: **Lavakusha Gavva**
- **Project Title**: **“Automated CI/CD Pipeline for Breast Cancer Prediction”**

---

## 📐 Pipeline Architecture

```text
  +------------------------------------------------------------------------+
  |                           Local Developer Workspace                     |
  |                                                                        |
  |   [Data Import] ---> [Preprocess] ---> [RF Training] ---> [Inference]   |
  |        |                  |                 |                 |        |
  |        v                  v                 v                 v        |
  |  (Sklearn Dataset)  (Std Scaler)       (MLflow Log)      (Streamlit)   |
  |                     models/scaler.joblib   mlruns/      models/model.joblib
  +------------------------------------------------------------------------+
                                       |
                                       v
  +------------------------------------------------------------------------+
  |                       CI/CD Pipeline (GitHub Actions)                  |
  |                                                                        |
  |   [Git Push] ---> [Pytest Runs] ---> [Auto Train] ---> [Docker Build]  |
  |                         |                  |                  |        |
  |                         v                  v                  v        |
  |                  (Passes Unit)      (Logs Metrics)      (Creates Image)|
  +------------------------------------------------------------------------+
                                       |
                                       v
  +------------------------------------------------------------------------+
  |                     Kubernetes Deployments (Minikube)                  |
  |                                                                        |
  |   [Image Load] ---> [Kubectl Apply] ---> [Rolling Update] ---> [NodePort]|
  |                           |                      |                 |   |
  |                           v                      v                 v   |
  |                    (2 Replicas Active)   (Liveness/Readiness)  (Port 30501)
  +------------------------------------------------------------------------+
```

---

## 📁 Repository Directory Structure

```text
project/
│
├── .github/
│   └── workflows/
│       ├── ci.yml              # Automated Testing, Training, and Docker Verification
│       └── cd.yml              # Minikube Container Loading and K8s Orchestration
│
├── src/
│   ├── __init__.py
│   ├── utils.py                # Logging configurations and dynamic directory builders
│   ├── preprocess.py           # Stratified splitting and StandardScaler operations
│   ├── model.py                # Random Forest model definitions and score calculations
│   └── train.py                # Pipeline orchestrator integrating MLflow runs
│
├── app/
│   ├── __init__.py
│   └── app.py                  # Responsive Streamlit UI using glassmorphic styles
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py      # Preprocessing split and scaler assertions
│   └── test_model.py           # Model training, inference, and persistence tests
│
├── k8s/
│   ├── deployment.yaml         # Kubernetes rolling updates and healthcheck probes
│   └── service.yaml            # NodePort bindings mapping port 8501 to 30501
│
├── models/                     # Holds serialized model.joblib and scaler.joblib
├── artifacts/                  # Local evaluation charts and output files
├── requirements.txt            # Package dependencies
├── Dockerfile                  # Slim Python runner with built-in test & compile steps
├── setup.py                    # Package builder for editable module namespaces
├── .gitignore                  # Keeps binaries, cache, and MLflow run databases out of Git
└── Makefile                    # Make commands for developer automation
```

---

## 🚀 Execution Guide

### 1. Local Environment Setup

Create and activate a virtual environment, then install packages:

```bash
# Using standard Python
pip install -r requirements.txt
pip install -e .
```

Alternatively, use the automation **Makefile**:
```bash
make install
```

### 2. Run Automated Pytest Suite

Run comprehensive validation assertions covering data shapes, normalizers, and training cycles:

```bash
# Using pytest
pytest -v
```

Using the **Makefile**:
```bash
make test
```

### 3. Model Training & MLflow Tracking

Execute the training script to fetch the Breast Cancer dataset, pre-process attributes, train the Random Forest, and log metrics, parameters, and model artifacts directly into local **MLflow**:

```bash
python src/train.py
```

Using the **Makefile**:
```bash
make train
```

To launch the interactive **MLflow Dashboard** locally to review parameters, loss curves, and artifact registers:
```bash
mlflow ui
```
*Access the MLflow web UI locally at `http://localhost:5000`.*

### 4. Run Streamlit Application Locally

Launch the high-end custom-styled dashboard locally:

```bash
streamlit run app/app.py
```

Using the **Makefile**:
```bash
make run-app
```
*Access the Streamlit Dashboard locally at `http://localhost:8501`.*

---

## 🐳 Docker Deployment

The `Dockerfile` builds a highly efficient, multi-stage certified container based on `python:3.10-slim`. It compiles package bindings, runs unit tests, triggers a fresh model train to ensure fresh predictive binaries exist in the image, and exposes the app.

### Build the Docker Image
```bash
docker build -t breast-cancer-predictor:latest .
```

### Start the Docker Container
```bash
docker run -d -p 8501:8501 --name predictor-app breast-cancer-predictor:latest
```
*Access the containerized application at `http://localhost:8501`.*

---

## ☸️ Kubernetes Deployment (Minikube)

The configuration maps out a reliable, enterprise-grade deployment strategy.

1. **Start your local Minikube cluster**:
   ```bash
   minikube start
   ```

2. **Load your local Docker image into Minikube's context**:
   ```bash
   minikube image load breast-cancer-predictor:latest
   ```
   *(Or point your local environment to Minikube's Docker daemon during builds: `eval $(minikube -p minikube docker-env)` then `docker build -t breast-cancer-predictor:latest .`)*

3. **Deploy manifests to Kubernetes**:
   ```bash
   kubectl apply -f k8s/deployment.yaml
   kubectl apply -f k8s/service.yaml
   ```

4. **Verify rollout status**:
   ```bash
   kubectl rollout status deployment/breast-cancer-predictor-deployment
   ```

5. **Expose the Streamlit app externally**:
   ```bash
   minikube service breast-cancer-predictor-service
   ```
   *This command retrieves the NodePort URL automatically and launches the application in your browser.*

---

## 🛠️ CI/CD Pipelines

### 1. Continuous Integration (`ci.yml`)
- Triggers on any push or pull request to the `main` or `master` branches.
- Sets up virtualized Python environments.
- Runs `pytest` assertions.
- Executes `src/train.py` pipeline.
- Archives MLflow models and training runs inside GitHub Actions build assets.
- Compiles the `Dockerfile` to guarantee build readiness.

### 2. Continuous Delivery (`cd.yml`)
- Triggers automatically upon successful CI runs.
- Launches a local virtualized Kubernetes instance using Minikube inside the runner.
- Builds the production image directly into Minikube's internal registry.
- Performs `kubectl apply` commands on Kubernetes manifests.
- Verifies pod rollouts and liveness status.
