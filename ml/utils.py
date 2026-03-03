"""
Utility functions for ML pipeline
"""
import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Get the best available device"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str):
    """Create directory if it doesn't exist"""
    os.makedirs(path, exist_ok=True)


def normalize_features(features: np.ndarray) -> np.ndarray:
    """Normalize features to [0, 1] range with clipping for outliers"""
    # Clip extreme values (beyond 3 standard deviations)
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0) + 1e-8

    clipped = np.clip(features, mean - 3 * std, mean + 3 * std)

    # Min-max normalization
    min_val = np.min(clipped, axis=0)
    max_val = np.max(clipped, axis=0)

    normalized = (clipped - min_val) / (max_val - min_val + 1e-8)
    return normalized


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.should_stop
