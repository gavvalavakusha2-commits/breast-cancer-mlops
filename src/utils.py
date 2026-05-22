import os
import logging

def setup_logger():
    """Sets up logging format and levels."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("MLOpsPipeline")

def ensure_directories():
    """Ensures directories for models and artifacts exist."""
    directories = ["models", "artifacts"]
    for directory in directories:
        # Determine path relative to project root
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        target_path = os.path.join(base_dir, directory)
        if not os.path.exists(target_path):
            os.makedirs(target_path)
            logging.info(f"Created directory: {target_path}")
