# Use official Python 3.10 slim image
FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8501

# Set working directory inside container
WORKDIR /app

# Install system dependencies (compiler, git, etc.) if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy editable setup configuration
COPY setup.py .

# Copy core codebase and folders
COPY src/ ./src/
COPY app/ ./app/
COPY tests/ ./tests/

# Install the project package in editable mode
RUN pip install -e .

# Run tests to verify build integrity
RUN pytest

# Train the model inside the build environment so model/scaler binaries
# are pre-packaged and tracked locally inside the image
RUN python src/train.py

# Expose Streamlit default port
EXPOSE 8501

# Health check to ensure Streamlit container is healthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Start the Streamlit application
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
