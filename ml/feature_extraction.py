"""
Feature extraction for keystroke dynamics
Based on CMU dataset format: Hold, Down-Down, Up-Down times
"""
import numpy as np
from typing import List, Dict, Optional
import pandas as pd


class KeystrokeFeatureExtractor:
    """Extract features from keystroke timing data"""

    def __init__(self):
        # Feature vector size: 31 (11 H + 10 DD + 10 UD)
        self.feature_size = 31

    def extract_from_cmu_format(self, row: pd.Series) -> np.ndarray:
        """
        Extract features from CMU dataset row format

        Args:
            row: Pandas Series with H.*, DD.*, UD.* columns

        Returns:
            Feature vector of shape (31,)
        """
        # Get all feature columns in order
        h_cols = [col for col in row.index if col.startswith('H.')]
        dd_cols = [col for col in row.index if col.startswith('DD.')]
        ud_cols = [col for col in row.index if col.startswith('UD.')]

        # Extract values
        features = []
        features.extend(row[h_cols].values)
        features.extend(row[dd_cols].values)
        features.extend(row[ud_cols].values)

        return np.array(features, dtype=np.float32)

    def extract_from_events(self, events: List[Dict]) -> np.ndarray:
        """
        Extract features from raw keystroke events (for real-time use)

        Args:
            events: List of keystroke events with format:
                    {'key': str, 'keydown': float, 'keyup': float}

        Returns:
            Feature vector compatible with CMU format
        """
        if len(events) < 2:
            return np.zeros(self.feature_size, dtype=np.float32)

        # Sort events by keydown time
        events = sorted(events, key=lambda x: x['keydown'])

        hold_times = []
        dd_times = []  # Down-Down (keydown to keydown)
        ud_times = []  # Up-Down (keyup to next keydown)

        for i, event in enumerate(events):
            # Hold time: keyup - keydown (in seconds)
            hold_time = (event['keyup'] - event['keydown']) / 1000.0
            hold_times.append(hold_time)

            if i > 0:
                prev_event = events[i - 1]

                # Down-Down time: current keydown - previous keydown
                dd = (event['keydown'] - prev_event['keydown']) / 1000.0
                dd_times.append(dd)

                # Up-Down time: current keydown - previous keyup
                ud = (event['keydown'] - prev_event['keyup']) / 1000.0
                ud_times.append(ud)

        # Combine features
        features = []
        features.extend(hold_times)
        features.extend(dd_times)
        features.extend(ud_times)

        # Pad or truncate to expected size (31)
        features = np.array(features, dtype=np.float32)
        if len(features) < self.feature_size:
            features = np.pad(features, (0, self.feature_size - len(features)))
        else:
            features = features[:self.feature_size]

        return features

    def create_statistical_features(self, feature_vector: np.ndarray) -> np.ndarray:
        """
        Create additional statistical features from raw timing features

        Args:
            feature_vector: Raw feature vector (31 values)

        Returns:
            Extended feature vector with statistics
        """
        # Split into components
        hold_times = feature_vector[:11]
        dd_times = feature_vector[11:21]
        ud_times = feature_vector[21:31]

        stats = []

        for times in [hold_times, dd_times, ud_times]:
            valid_times = times[times > 0]  # Remove padding zeros
            if len(valid_times) > 0:
                stats.extend([
                    np.mean(valid_times),
                    np.std(valid_times),
                    np.min(valid_times),
                    np.max(valid_times),
                    np.median(valid_times)
                ])
            else:
                stats.extend([0, 0, 0, 0, 0])

        # Combine raw features + statistics
        return np.concatenate([feature_vector, stats])


# Global instance
feature_extractor = KeystrokeFeatureExtractor()
