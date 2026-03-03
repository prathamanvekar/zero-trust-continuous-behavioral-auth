"""
Evaluation script for Keystroke Authentication Model
Computes FAR, FRR, EER metrics
"""
import os
import sys
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc, confusion_matrix
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))

from model import create_model
from dataset_loader import load_cmu_dataset, extract_features_and_labels, normalize_features


def load_trained_model(model_path: str = "models/best_model.pt", config_path: str = "models/config.json"):
    """Load trained model"""

    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Create model
    model = create_model(config['model'])

    # Load weights
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✓ Loaded model from {model_path}")
    print(f"  Validation loss: {checkpoint.get('val_loss', 'N/A')}")
    print(f"  Validation acc: {checkpoint.get('val_acc', 'N/A')}")

    return model, config


def load_norm_params(norm_path: str = "models/norm_params.json"):
    """Load normalization parameters"""
    with open(norm_path, 'r') as f:
        norm_params = json.load(f)

    # Convert lists back to numpy arrays
    return {k: np.array(v) for k, v in norm_params.items()}


def compute_similarity_scores(model, X, y, device, num_pairs: int = 5000):
    """
    Compute similarity scores for genuine and impostor pairs

    Returns:
        genuine_scores: Similarity scores for same-user pairs
        impostor_scores: Similarity scores for different-user pairs
    """
    model.eval()

    X_tensor = torch.FloatTensor(X).to(device)

    genuine_scores = []
    impostor_scores = []

    unique_users = np.unique(y)

    print("Computing similarity scores...")

    # Genuine pairs (same user)
    for _ in tqdm(range(num_pairs // 2), desc="Genuine pairs"):
        user = np.random.choice(unique_users)
        user_indices = np.where(y == user)[0]

        if len(user_indices) >= 2:
            idx1, idx2 = np.random.choice(user_indices, size=2, replace=False)

            with torch.no_grad():
                x1 = X_tensor[idx1:idx1+1]
                x2 = X_tensor[idx2:idx2+1]
                similarity, _, _ = model(x1, x2)
                genuine_scores.append(similarity.item())

    # Impostor pairs (different users)
    for _ in tqdm(range(num_pairs // 2), desc="Impostor pairs"):
        user1, user2 = np.random.choice(unique_users, size=2, replace=False)

        idx1 = np.random.choice(np.where(y == user1)[0])
        idx2 = np.random.choice(np.where(y == user2)[0])

        with torch.no_grad():
            x1 = X_tensor[idx1:idx1+1]
            x2 = X_tensor[idx2:idx2+1]
            similarity, _, _ = model(x1, x2)
            impostor_scores.append(similarity.item())

    return np.array(genuine_scores), np.array(impostor_scores)


def compute_far_frr(genuine_scores, impostor_scores, thresholds):
    """
    Compute FAR and FRR at different thresholds

    FAR (False Acceptance Rate): Impostors incorrectly accepted
    FRR (False Rejection Rate): Genuine users incorrectly rejected
    """
    far_list = []
    frr_list = []

    for threshold in thresholds:
        # FAR: proportion of impostor scores >= threshold
        far = np.mean(impostor_scores >= threshold)

        # FRR: proportion of genuine scores < threshold
        frr = np.mean(genuine_scores < threshold)

        far_list.append(far)
        frr_list.append(frr)

    return np.array(far_list), np.array(frr_list)


def compute_eer(far, frr, thresholds):
    """
    Compute Equal Error Rate (EER)
    EER is where FAR == FRR
    """
    # Find the point where FAR and FRR cross
    diff = np.abs(far - frr)
    eer_idx = np.argmin(diff)

    eer = (far[eer_idx] + frr[eer_idx]) / 2
    eer_threshold = thresholds[eer_idx]

    return eer, eer_threshold


def plot_results(genuine_scores, impostor_scores, far, frr, thresholds, eer, eer_threshold, save_dir="models"):
    """Create evaluation plots"""

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: Score distributions
    ax1 = axes[0, 0]
    ax1.hist(genuine_scores, bins=50, alpha=0.7, label='Genuine', color='green', density=True)
    ax1.hist(impostor_scores, bins=50, alpha=0.7, label='Impostor', color='red', density=True)
    ax1.axvline(x=eer_threshold, color='black', linestyle='--', label=f'EER Threshold ({eer_threshold:.3f})')
    ax1.set_xlabel('Similarity Score')
    ax1.set_ylabel('Density')
    ax1.set_title('Score Distributions')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: FAR vs FRR
    ax2 = axes[0, 1]
    ax2.plot(thresholds, far * 100, label='FAR', color='red', linewidth=2)
    ax2.plot(thresholds, frr * 100, label='FRR', color='blue', linewidth=2)
    ax2.axvline(x=eer_threshold, color='black', linestyle='--', label=f'EER Threshold')
    ax2.axhline(y=eer * 100, color='gray', linestyle=':', alpha=0.7)
    ax2.set_xlabel('Threshold')
    ax2.set_ylabel('Error Rate (%)')
    ax2.set_title(f'FAR vs FRR (EER = {eer*100:.2f}%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: ROC Curve
    ax3 = axes[1, 0]
    # Create labels and scores for ROC
    labels = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
    scores = np.concatenate([genuine_scores, impostor_scores])
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    ax3.plot(fpr, tpr, color='blue', linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    ax3.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random')
    ax3.set_xlabel('False Positive Rate')
    ax3.set_ylabel('True Positive Rate')
    ax3.set_title('ROC Curve')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: DET Curve (Detection Error Tradeoff)
    ax4 = axes[1, 1]
    ax4.plot(far * 100, frr * 100, color='purple', linewidth=2)
    ax4.plot(eer * 100, eer * 100, 'ro', markersize=10, label=f'EER = {eer*100:.2f}%')
    ax4.set_xlabel('False Acceptance Rate (%)')
    ax4.set_ylabel('False Rejection Rate (%)')
    ax4.set_title('DET Curve')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim([0, 50])
    ax4.set_ylim([0, 50])

    plt.tight_layout()

    save_path = Path(save_dir) / "evaluation_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved evaluation plots to {save_path}")

    plt.close()


def main():
    """Main evaluation function"""

    print("="*60)
    print("KEYSTROKE AUTHENTICATION MODEL EVALUATION")
    print("="*60)

    # Check if model exists
    if not os.path.exists("models/best_model.pt"):
        print("✗ Model not found. Please run training first:")
        print("  python ml/train.py")
        return

    # Get device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n✓ Using device: {device}")

    # Load model
    print("\n[1] Loading trained model...")
    model, config = load_trained_model()
    model = model.to(device)

    # Load normalization parameters
    print("\n[2] Loading normalization parameters...")
    norm_params = load_norm_params()

    # Load test data
    print("\n[3] Loading test data...")
    df = load_cmu_dataset()
    X, y = extract_features_and_labels(df)

    # Normalize using saved parameters
    X_clipped = np.clip(X, norm_params['mean'] - 3 * norm_params['std'],
                        norm_params['mean'] + 3 * norm_params['std'])
    X_norm = (X_clipped - norm_params['min']) / (norm_params['max'] - norm_params['min'] + 1e-8)

    # Compute similarity scores
    print("\n[4] Computing similarity scores...")
    genuine_scores, impostor_scores = compute_similarity_scores(
        model, X_norm, y, device, num_pairs=10000
    )

    print(f"\n  Genuine scores: {len(genuine_scores)}")
    print(f"    Mean: {genuine_scores.mean():.4f}")
    print(f"    Std:  {genuine_scores.std():.4f}")
    print(f"    Min:  {genuine_scores.min():.4f}")
    print(f"    Max:  {genuine_scores.max():.4f}")

    print(f"\n  Impostor scores: {len(impostor_scores)}")
    print(f"    Mean: {impostor_scores.mean():.4f}")
    print(f"    Std:  {impostor_scores.std():.4f}")
    print(f"    Min:  {impostor_scores.min():.4f}")
    print(f"    Max:  {impostor_scores.max():.4f}")

    # Compute FAR/FRR
    print("\n[5] Computing FAR/FRR...")
    thresholds = np.linspace(0, 1, 1000)
    far, frr = compute_far_frr(genuine_scores, impostor_scores, thresholds)

    # Compute EER
    print("\n[6] Computing EER...")
    eer, eer_threshold = compute_eer(far, frr, thresholds)

    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"\n  Equal Error Rate (EER): {eer*100:.2f}%")
    print(f"  EER Threshold: {eer_threshold:.4f}")

    # Find FAR/FRR at common thresholds
    print(f"\n  Performance at different thresholds:")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        idx = np.argmin(np.abs(thresholds - t))
        print(f"    Threshold {t:.1f}: FAR={far[idx]*100:.2f}%, FRR={frr[idx]*100:.2f}%")

    # Plot results
    print("\n[7] Creating evaluation plots...")
    plot_results(genuine_scores, impostor_scores, far, frr, thresholds, eer, eer_threshold)

    # Save metrics
    metrics = {
        'eer': float(eer),
        'eer_threshold': float(eer_threshold),
        'genuine_mean': float(genuine_scores.mean()),
        'genuine_std': float(genuine_scores.std()),
        'impostor_mean': float(impostor_scores.mean()),
        'impostor_std': float(impostor_scores.std()),
        'num_genuine_pairs': len(genuine_scores),
        'num_impostor_pairs': len(impostor_scores)
    }

    with open("models/evaluation_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✓ Saved metrics to models/evaluation_metrics.json")

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}\n")

    return metrics


if __name__ == "__main__":
    main()
