"""
Training script for Siamese Keystroke Authentication Model
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from model import SiameseNetwork, CombinedLoss, create_model
from dataset_loader import prepare_data_loaders


class Trainer:
    """Training manager for Siamese network"""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        device: torch.device,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Loss and optimizer
        self.criterion = CombinedLoss(margin=1.0, alpha=0.5)
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler (compatible across PyTorch versions)
        try:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
            )
        except TypeError:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_model_state = None

    def train_epoch(self) -> tuple:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc="Training", leave=False)

        for batch_idx, (x1, x2, labels) in enumerate(pbar):
            x1 = x1.to(self.device)
            x2 = x2.to(self.device)
            labels = labels.squeeze().to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            similarity, emb1, emb2 = self.model(x1, x2)

            # Compute loss
            loss = self.criterion(similarity, emb1, emb2, labels)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            predictions = (similarity > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total

        return avg_loss, accuracy

    def validate(self) -> tuple:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for x1, x2, labels in self.val_loader:
                x1 = x1.to(self.device)
                x2 = x2.to(self.device)
                labels = labels.squeeze().to(self.device)

                # Forward pass
                similarity, emb1, emb2 = self.model(x1, x2)

                # Compute loss
                loss = self.criterion(similarity, emb1, emb2, labels)

                # Track metrics
                total_loss += loss.item()
                predictions = (similarity > 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total

        return avg_loss, accuracy

    def train(self, num_epochs: int = 50, save_dir: str = "models") -> dict:
        """Full training loop"""

        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Starting training on {self.device}")
        print(f"{'='*60}\n")

        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 40)

            # Train
            train_loss, train_acc = self.train_epoch()

            # Validate
            val_loss, val_acc = self.validate()

            # Update scheduler
            self.scheduler.step(val_loss)

            # Track history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)

            # Print metrics
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()

                # Save checkpoint
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc
                }
                torch.save(checkpoint, save_path / "best_model.pt")
                print(f"✓ Saved best model (val_loss: {val_loss:.4f})")

        # Load best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)

        # Save final model
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': self.history
        }, save_path / "final_model.pt")

        # Save history
        with open(save_path / "training_history.json", 'w') as f:
            json.dump(self.history, f, indent=2)

        print(f"\n{'='*60}")
        print(f"Training complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Models saved to: {save_path}")
        print(f"{'='*60}\n")

        return self.history


def get_device():
    """Get best available device"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    """Main training function"""

    # Configuration
    config = {
        'batch_size': 64,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'num_epochs': 50,
        'num_pairs': 20000,
        'model': {
            'input_size': 31,
            'hidden_sizes': [128, 64, 32],
            'embedding_size': 16,
            'dropout': 0.3
        }
    }

    print("="*60)
    print("KEYSTROKE AUTHENTICATION MODEL TRAINING")
    print("="*60)

    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)

    # Get device
    device = get_device()
    print(f"\n✓ Using device: {device}")

    # Prepare data
    print("\n[1] Loading and preparing data...")
    data = prepare_data_loaders(
        batch_size=config['batch_size'],
        num_pairs=config['num_pairs']
    )

    # Create model
    print("\n[2] Creating model...")
    model = create_model(config['model'])
    print(model)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create trainer
    print("\n[3] Initializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=data['train_loader'],
        val_loader=data['val_loader'],
        device=device,
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # Train
    print("\n[4] Starting training...")
    history = trainer.train(
        num_epochs=config['num_epochs'],
        save_dir="models"
    )

    # Save normalization parameters
    norm_params = {k: v.tolist() for k, v in data['norm_params'].items()}
    with open("models/norm_params.json", 'w') as f:
        json.dump(norm_params, f, indent=2)
    print("✓ Saved normalization parameters")

    # Save config
    with open("models/config.json", 'w') as f:
        json.dump(config, f, indent=2)
    print("✓ Saved configuration")

    return history


if __name__ == "__main__":
    main()
