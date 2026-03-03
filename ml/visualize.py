"""
Visualization script for training history
"""
import json
import matplotlib.pyplot as plt
from pathlib import Path


def plot_training_history(history_path: str = "models/training_history.json"):
    """Plot training history"""

    with open(history_path, 'r') as f:
        history = json.load(f)

    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot
    train_acc = [a * 100 for a in history['train_acc']]
    val_acc = [a * 100 for a in history['val_acc']]

    axes[1].plot(epochs, train_acc, 'b-', label='Train Accuracy', linewidth=2)
    axes[1].plot(epochs, val_acc, 'r-', label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = Path("models") / "training_history.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved training history plot to {save_path}")

    plt.close()


if __name__ == "__main__":
    plot_training_history()
