from setuptools import setup, find_packages

setup(
    name="breast_cancer_prediction",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.15.0",
        "scikit-learn>=1.0.0",
        "mlflow>=2.0.0",
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "pytest>=7.0.0",
        "joblib>=1.1.0"
    ],
    author="Lavakusha Gavva",
    description="Automated CI/CD Pipeline for Breast Cancer Prediction",
)
