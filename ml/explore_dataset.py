"""
Dataset Exploration Script
Downloads and explores keystroke dynamics datasets
"""
import os
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def download_cmu_dataset():
    """Download CMU Keystroke Dynamics Dataset"""

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # CMU Dataset URL
    url = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
    filepath = data_dir / "DSL-StrongPasswordData.csv"

    if filepath.exists():
        print(f"✓ Dataset already exists at {filepath}")
        return filepath

    print(f"Downloading CMU Keystroke Dataset...")
    print(f"URL: {url}")

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        with open(filepath, 'wb') as f:
            f.write(response.content)

        print(f"✓ Downloaded successfully to {filepath}")
        print(f"  Size: {filepath.stat().st_size / 1024:.2f} KB")
        return filepath

    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        return None


def explore_dataset(filepath):
    """Explore the dataset structure and contents"""

    print("\n" + "="*80)
    print("DATASET EXPLORATION")
    print("="*80)

    # Load dataset
    print("\n[1] Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"✓ Loaded {len(df)} rows")

    # Basic info
    print("\n" + "-"*80)
    print("[2] BASIC INFORMATION")
    print("-"*80)
    print(f"Shape: {df.shape}")
    print(f"Columns: {len(df.columns)}")
    print(f"\nColumn names:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:2d}. {col}")

    # Data types
    print("\n" + "-"*80)
    print("[3] DATA TYPES")
    print("-"*80)
    print(df.dtypes)

    # First few rows
    print("\n" + "-"*80)
    print("[4] FIRST 3 ROWS")
    print("-"*80)
    print(df.head(3))

    # Subject/User information
    print("\n" + "-"*80)
    print("[5] USER/SUBJECT INFORMATION")
    print("-"*80)
    if 'subject' in df.columns:
        n_users = df['subject'].nunique()
        print(f"Number of unique users: {n_users}")
        print(f"\nSamples per user:")
        user_counts = df['subject'].value_counts()
        print(f"  Mean: {user_counts.mean():.1f}")
        print(f"  Median: {user_counts.median():.1f}")
        print(f"  Min: {user_counts.min()}")
        print(f"  Max: {user_counts.max()}")
        print(f"\nFirst 10 users and their sample counts:")
        print(user_counts.head(10))

    # Session information
    print("\n" + "-"*80)
    print("[6] SESSION INFORMATION")
    print("-"*80)
    if 'sessionIndex' in df.columns:
        print(f"Number of sessions: {df['sessionIndex'].nunique()}")
        print(f"Session values: {sorted(df['sessionIndex'].unique())}")
    if 'rep' in df.columns:
        print(f"Number of repetitions: {df['rep'].nunique()}")
        print(f"Rep values: {sorted(df['rep'].unique())}")

    # Feature columns analysis
    print("\n" + "-"*80)
    print("[7] FEATURE COLUMNS ANALYSIS")
    print("-"*80)

    # Identify feature types
    hold_cols = [col for col in df.columns if col.startswith('H.')]
    dd_cols = [col for col in df.columns if col.startswith('DD.')]
    ud_cols = [col for col in df.columns if col.startswith('UD.')]

    print(f"Hold time columns (H.*): {len(hold_cols)}")
    print(f"  Examples: {hold_cols[:5]}")

    print(f"\nDown-Down time columns (DD.*): {len(dd_cols)}")
    print(f"  Examples: {dd_cols[:5]}")

    print(f"\nUp-Down time columns (UD.*): {len(ud_cols)}")
    print(f"  Examples: {ud_cols[:5]}")

    # Statistics for feature columns
    print("\n" + "-"*80)
    print("[8] FEATURE STATISTICS")
    print("-"*80)

    feature_cols = hold_cols + dd_cols + ud_cols
    if feature_cols:
        feature_data = df[feature_cols]
        print(f"Feature columns: {len(feature_cols)}")
        print(f"\nStatistics:")
        print(feature_data.describe())

        print(f"\nMissing values:")
        missing = feature_data.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("  No missing values ✓")

    # Sample a single user's data
    print("\n" + "-"*80)
    print("[9] SINGLE USER SAMPLE")
    print("-"*80)
    if 'subject' in df.columns:
        sample_user = df['subject'].iloc[0]
        user_data = df[df['subject'] == sample_user]
        print(f"User: {sample_user}")
        print(f"Number of samples: {len(user_data)}")
        print(f"\nFirst sample for this user:")
        print(user_data.iloc[0])

        if feature_cols:
            print(f"\nFeature values for first sample:")
            print(user_data[feature_cols].iloc[0])

    # Value ranges
    print("\n" + "-"*80)
    print("[10] VALUE RANGES (in milliseconds)")
    print("-"*80)
    if feature_cols:
        print("\nHold times (H.*):")
        if hold_cols:
            hold_data = df[hold_cols].values.flatten()
            hold_data = hold_data[~np.isnan(hold_data)]
            print(f"  Min: {hold_data.min():.2f} ms")
            print(f"  Max: {hold_data.max():.2f} ms")
            print(f"  Mean: {hold_data.mean():.2f} ms")
            print(f"  Median: {np.median(hold_data):.2f} ms")

        print("\nDown-Down times (DD.*):")
        if dd_cols:
            dd_data = df[dd_cols].values.flatten()
            dd_data = dd_data[~np.isnan(dd_data)]
            print(f"  Min: {dd_data.min():.2f} ms")
            print(f"  Max: {dd_data.max():.2f} ms")
            print(f"  Mean: {dd_data.mean():.2f} ms")
            print(f"  Median: {np.median(dd_data):.2f} ms")

    # Password information
    print("\n" + "-"*80)
    print("[11] PASSWORD INFORMATION")
    print("-"*80)
    # Try to infer password from column names
    if hold_cols:
        # Extract characters from column names like 'H.t', 'H.i', etc.
        password_chars = [col.split('.')[1] for col in hold_cols if '.' in col]
        if password_chars:
            password = ''.join(password_chars)
            print(f"Password being typed: '{password}'")
            print(f"Password length: {len(password)} characters")

    print("\n" + "="*80)
    print("EXPLORATION COMPLETE")
    print("="*80)

    return df


def visualize_sample_data(df):
    """Create visualization of sample data"""

    print("\n[12] CREATING VISUALIZATIONS...")

    hold_cols = [col for col in df.columns if col.startswith('H.')]

    if not hold_cols:
        print("No hold time columns found for visualization")
        return

    # Plot hold times for first 5 users
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Plot 1: Hold times for multiple users
    if 'subject' in df.columns:
        users = df['subject'].unique()[:5]
        for user in users:
            user_data = df[df['subject'] == user][hold_cols].iloc[0]
            axes[0].plot(user_data.values, marker='o', label=f'User {user}', alpha=0.7)

        axes[0].set_xlabel('Keystroke Index')
        axes[0].set_ylabel('Hold Time (ms)')
        axes[0].set_title('Hold Time Patterns for Different Users')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    # Plot 2: Distribution of hold times
    hold_data = df[hold_cols].values.flatten()
    hold_data = hold_data[~np.isnan(hold_data)]
    axes[1].hist(hold_data, bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Hold Time (ms)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Hold Times Across All Users')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path("data") / "exploration_visualization.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to {output_path}")

    plt.close()


def main():
    """Main exploration workflow"""

    print("="*80)
    print("KEYSTROKE DYNAMICS DATASET EXPLORATION")
    print("="*80)

    # Download dataset
    filepath = download_cmu_dataset()

    if filepath is None:
        print("\n✗ Could not download dataset. Exiting.")
        return

    # Explore dataset
    df = explore_dataset(filepath)

    # Visualize
    try:
        visualize_sample_data(df)
    except Exception as e:
        print(f"Warning: Could not create visualizations: {e}")

    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("="*80)
    print("1. Review the output above")
    print("2. Share the output with the developer")
    print("3. We'll design the feature extraction based on actual data structure")
    print("="*80)


if __name__ == "__main__":
    main()
