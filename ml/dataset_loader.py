"""
Dataset loader for CMU Keystroke Dynamics Dataset
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import Tuple, List
import torch
from torch.utils.data import Dataset


class CMUKeystrokeDataset(Dataset):
    """PyTorch Dataset for CMU Keystroke data"""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        pairs: List[Tuple[int, int, int]] = None
    ):
        """
        Args:
            features: Feature array (N, 31)
            labels: User labels (N,)
            pairs: Optional list of (idx1, idx2, label) for Siamese training
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs) if self.pairs else len(self.features)

    def __getitem__(self, idx):
        if self.pairs:
            # Return pair for Siamese network
            idx1, idx2, label = self.pairs[idx]
            return (
                self.features[idx1],
                self.features[idx2],
                torch.FloatTensor([label])
            )
        else:
            # Return single sample
            return self.features[idx], self.labels[idx]


def load_cmu_dataset(data_path: str = "data/DSL-StrongPasswordData.csv") -> pd.DataFrame:
    """Load the CMU dataset"""
    df = pd.read_csv(data_path)
    print(f"✓ Loaded CMU dataset: {len(df)} samples, {df['subject'].nunique()} users")
    return df


def extract_features_and_labels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix and labels from dataframe

    Returns:
        X: Features (N, 31)
        y: User IDs encoded as integers (N,)
    """
    # Get feature columns
    feature_cols = [col for col in df.columns if col.startswith(('H.', 'DD.', 'UD.'))]

    # Extract features
    X = df[feature_cols].values.astype(np.float32)

    # Encode user labels as integers
    y = df['subject'].astype('category').cat.codes.values

    print(f"✓ Features shape: {X.shape}")
    print(f"✓ Labels shape: {y.shape}")
    print(f"✓ Number of users: {len(np.unique(y))}")

    return X, y


def normalize_features(X: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    Normalize features with clipping for outliers

    Returns:
        X_normalized: Normalized features
        norm_params: Normalization parameters for later use
    """
    # Compute statistics
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0) + 1e-8

    # Clip outliers (3 standard deviations)
    X_clipped = np.clip(X, mean - 3 * std, mean + 3 * std)

    # Min-max normalization to [0, 1]
    min_val = np.min(X_clipped, axis=0)
    max_val = np.max(X_clipped, axis=0)

    X_normalized = (X_clipped - min_val) / (max_val - min_val + 1e-8)

    # Store normalization parameters
    norm_params = {
        'mean': mean,
        'std': std,
        'min': min_val,
        'max': max_val
    }

    return X_normalized, norm_params


def create_siamese_pairs(
    X: np.ndarray,
    y: np.ndarray,
    num_pairs: int = 10000
) -> List[Tuple[int, int, int]]:
    """
    Create pairs for Siamese network training

    Returns:
        List of (idx1, idx2, label) where:
        - label=1 means same user
        - label=0 means different users
    """
    pairs = []
    n_samples = len(X)

    # Create positive pairs (same user)
    num_positive = num_pairs // 2
    for _ in range(num_positive):
        # Pick a random user
        user = np.random.choice(np.unique(y))
        user_indices = np.where(y == user)[0]

        if len(user_indices) >= 2:
            idx1, idx2 = np.random.choice(user_indices, size=2, replace=False)
            pairs.append((idx1, idx2, 1))

    # Create negative pairs (different users)
    num_negative = num_pairs - num_positive
    for _ in range(num_negative):
        idx1 = np.random.randint(0, n_samples)
        idx2 = np.random.randint(0, n_samples)

        # Ensure different users
        while y[idx1] == y[idx2]:
            idx2 = np.random.randint(0, n_samples)

        pairs.append((idx1, idx2, 0))

    print(f"✓ Created {len(pairs)} pairs ({num_positive} positive, {num_negative} negative)")
    return pairs


def prepare_data_loaders(
    batch_size: int = 64,
    test_split: float = 0.2,
    num_pairs: int = 20000
) -> dict:
    """
    Prepare PyTorch data loaders for training

    Returns:
        Dictionary with train/val/test loaders and normalization params
    """
    # Load data
    df = load_cmu_dataset()
    X, y = extract_features_and_labels(df)

    # Split data: 60% train, 20% val, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    print(f"\n✓ Data split:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")

    # Normalize features
    X_train_norm, norm_params = normalize_features(X_train)

    # Apply same normalization to val and test
    X_val_norm = (np.clip(X_val, norm_params['mean'] - 3 * norm_params['std'],
                          norm_params['mean'] + 3 * norm_params['std']) - norm_params['min']) / \
                 (norm_params['max'] - norm_params['min'] + 1e-8)

    X_test_norm = (np.clip(X_test, norm_params['mean'] - 3 * norm_params['std'],
                           norm_params['mean'] + 3 * norm_params['std']) - norm_params['min']) / \
                  (norm_params['max'] - norm_params['min'] + 1e-8)

    # Create pairs
    train_pairs = create_siamese_pairs(X_train_norm, y_train, num_pairs)
    val_pairs = create_siamese_pairs(X_val_norm, y_val, num_pairs // 4)

    # Create datasets
    train_dataset = CMUKeystrokeDataset(X_train_norm, y_train, train_pairs)
    val_dataset = CMUKeystrokeDataset(X_val_norm, y_val, val_pairs)
    test_dataset = CMUKeystrokeDataset(X_test_norm, y_test)

    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'norm_params': norm_params,
        'X_test': X_test_norm,
        'y_test': y_test
    }


if __name__ == "__main__":
    # Test the data loader
    data = prepare_data_loaders(batch_size=32)
    print(f"\n✓ Data loaders ready")
    print(f"  Train batches: {len(data['train_loader'])}")
    print(f"  Val batches: {len(data['val_loader'])}")
    print(f"  Test batches: {len(data['test_loader'])}")
