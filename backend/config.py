"""
Application configuration
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATABASE_DIR = BASE_DIR / "database"
MODELS_DIR = BASE_DIR / "models"

# Create directories
DATABASE_DIR.mkdir(exist_ok=True)

# Database
DATABASE_URL = f"sqlite:///{DATABASE_DIR}/auth_system.db"
DATABASE_PATH = DATABASE_DIR / "auth_system.db"

# Security
SECRET_KEY = os.getenv("SECRET_KEY", "your-super-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

# Model paths
MODEL_PATH = MODELS_DIR / "best_model.pt"
NORM_PARAMS_PATH = MODELS_DIR / "norm_params.json"
MODEL_CONFIG_PATH = MODELS_DIR / "config.json"

# Trust thresholds
TRUST_HIGH_THRESHOLD = 0.7
TRUST_WARNING_THRESHOLD = 0.4
SIMILARITY_THRESHOLD = 0.7417  # From EER evaluation

# Keystroke settings
MIN_KEYSTROKES_FOR_AUTH = 20
BATCH_SIZE = 50
