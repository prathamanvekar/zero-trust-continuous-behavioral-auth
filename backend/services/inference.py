"""
ML Model inference service
"""
import sys
import json
import numpy as np
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import MODEL_PATH, NORM_PARAMS_PATH, MODEL_CONFIG_PATH

class InferenceService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.model = None
        self.norm_params = None
        self.device = torch.device("cpu")
        self.feature_size = 31

        self._load_model()
        self._initialized = True

    def _load_model(self):
        """Load trained model and normalization parameters"""
        try:
            # Import model architecture
            from ml.model import create_model

            # Load config
            with open(MODEL_CONFIG_PATH, 'r') as f:
                config = json.load(f)

            # Create and load model
            self.model = create_model(config.get('model', {}))
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()

            # Load normalization parameters
            with open(NORM_PARAMS_PATH, 'r') as f:
                norm_params = json.load(f)
                self.norm_params = {k: np.array(v) for k, v in norm_params.items()}

            print("✓ ML model loaded successfully")

        except Exception as e:
            print(f"⚠ Warning: Could not load ML model: {e}")
            print("  System will use fallback similarity calculation")
            self.model = None

    def extract_features(self, events: list) -> np.ndarray:
        """
        Extract features from keystroke events

        Args:
            events: List of {'key': str, 'keydown': float, 'keyup': float}

        Returns:
            Feature vector of shape (31,)
        """
        if len(events) < 2:
            return np.zeros(self.feature_size, dtype=np.float32)

        # Sort by keydown time
        events = sorted(events, key=lambda x: x['keydown'])

        hold_times = []
        dd_times = []  # Down-Down
        ud_times = []  # Up-Down

        for i, event in enumerate(events):
            # Hold time (keyup - keydown) in seconds
            hold = (event['keyup'] - event['keydown']) / 1000.0
            hold_times.append(max(0, hold))

            if i > 0:
                prev = events[i - 1]

                # Down-Down time
                dd = (event['keydown'] - prev['keydown']) / 1000.0
                dd_times.append(max(0, dd))

                # Up-Down time (can be negative for overlapping keys)
                ud = (event['keydown'] - prev['keyup']) / 1000.0
                ud_times.append(ud)

        # Pad to expected size (11 hold, 10 DD, 10 UD)
        hold_times = self._pad_or_truncate(hold_times, 11)
        dd_times = self._pad_or_truncate(dd_times, 10)
        ud_times = self._pad_or_truncate(ud_times, 10)

        features = np.array(hold_times + dd_times + ud_times, dtype=np.float32)

        return features

    def _pad_or_truncate(self, lst: list, target_len: int) -> list:
        """Pad or truncate list to target length"""
        if len(lst) >= target_len:
            return lst[:target_len]
        return lst + [0.0] * (target_len - len(lst))

    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Apply saved normalization"""
        if self.norm_params is None:
            return features

        # Clip outliers
        clipped = np.clip(
            features,
            self.norm_params['mean'] - 3 * self.norm_params['std'],
            self.norm_params['mean'] + 3 * self.norm_params['std']
        )

        # Min-max normalize
        normalized = (clipped - self.norm_params['min']) / \
                     (self.norm_params['max'] - self.norm_params['min'] + 1e-8)

        return normalized.astype(np.float32)

    def compute_similarity(self, current_events: list, profile_vector: list) -> float:
        """
        Compute similarity between current typing and stored profile

        Args:
            current_events: List of keystroke events
            profile_vector: Stored user profile (31 floats)

        Returns:
            Similarity score (0 to 1)
        """
        # Extract and normalize features
        features = self.extract_features(current_events)
        features_norm = self.normalize_features(features)

        if self.model is None:
            # Fallback: cosine similarity
            return self._cosine_similarity(features_norm, np.array(profile_vector))

        # Use trained model
        current_tensor = torch.FloatTensor(features_norm).unsqueeze(0)
        profile_tensor = torch.FloatTensor(profile_vector).unsqueeze(0)

        with torch.no_grad():
            similarity, _, _ = self.model(current_tensor, profile_tensor)
            return float(similarity.item())

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Fallback cosine similarity"""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = dot / (norm_a * norm_b)
        # Convert from [-1, 1] to [0, 1]
        return (similarity + 1) / 2

    def create_profile_from_samples(self, samples: list) -> list:
        """
        Create a profile vector from enrollment samples

        Args:
            samples: List of keystroke event lists

        Returns:
            Profile vector (31 floats)
        """
        if not samples:
            return [0.0] * self.feature_size

        feature_vectors = []

        for sample_events in samples:
            if len(sample_events) >= 10:
                features = self.extract_features(sample_events)
                features_norm = self.normalize_features(features)
                feature_vectors.append(features_norm)

        if not feature_vectors:
            return [0.0] * self.feature_size

        # Average all samples
        profile = np.mean(feature_vectors, axis=0)

        return profile.tolist()


# Global singleton
inference_service = InferenceService()
