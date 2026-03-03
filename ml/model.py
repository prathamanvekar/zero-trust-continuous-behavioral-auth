"""
Siamese Network for Keystroke Authentication
Uses feature vectors (not sequences) from CMU dataset
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEncoder(nn.Module):
    """Encoder for keystroke feature vectors"""

    def __init__(
        self,
        input_size: int = 31,
        hidden_sizes: list = [128, 64, 32],
        embedding_size: int = 16,
        dropout: float = 0.3
    ):
        super().__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size

        # Final embedding layer
        layers.append(nn.Linear(prev_size, embedding_size))

        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features (batch, 31)
        Returns:
            Normalized embedding (batch, embedding_size)
        """
        embedding = self.encoder(x)
        # L2 normalization
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding


class SiameseNetwork(nn.Module):
    """Siamese Network for keystroke verification"""

    def __init__(
        self,
        input_size: int = 31,
        hidden_sizes: list = [128, 64, 32],
        embedding_size: int = 16,
        dropout: float = 0.3
    ):
        super().__init__()

        # Shared encoder
        self.encoder = FeatureEncoder(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            embedding_size=embedding_size,
            dropout=dropout
        )

        # Similarity prediction head
        self.similarity_head = nn.Sequential(
            nn.Linear(embedding_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a single sample"""
        return self.encoder(x)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        """
        Forward pass for two samples

        Args:
            x1, x2: Feature vectors (batch, 31)

        Returns:
            (similarity, embedding1, embedding2)
        """
        emb1 = self.encoder(x1)
        emb2 = self.encoder(x2)

        # Concatenate embeddings
        combined = torch.cat([emb1, emb2], dim=1)

        # Predict similarity
        similarity = self.similarity_head(combined).squeeze(-1)

        return similarity, emb1, emb2

    def compute_similarity(self, emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
        """Compute similarity from embeddings"""
        combined = torch.cat([emb1, emb2], dim=1)
        return self.similarity_head(combined).squeeze(-1)


class ContrastiveLoss(nn.Module):
    """Contrastive loss for Siamese networks"""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, label: torch.Tensor):
        # Euclidean distance
        distance = F.pairwise_distance(emb1, emb2)

        # Contrastive loss
        loss = label * distance.pow(2) + \
               (1 - label) * F.relu(self.margin - distance).pow(2)

        return loss.mean()


class CombinedLoss(nn.Module):
    """Combined BCE + Contrastive loss"""

    def __init__(self, margin: float = 1.0, alpha: float = 0.5):
        super().__init__()
        self.contrastive = ContrastiveLoss(margin)
        self.bce = nn.BCELoss()
        self.alpha = alpha

    def forward(self, similarity, emb1, emb2, label):
        bce_loss = self.bce(similarity, label)
        contrastive_loss = self.contrastive(emb1, emb2, label)
        return self.alpha * bce_loss + (1 - self.alpha) * contrastive_loss


def create_model(config: dict = None) -> SiameseNetwork:
    """Factory function"""
    config = config or {}
    return SiameseNetwork(
        input_size=config.get('input_size', 31),
        hidden_sizes=config.get('hidden_sizes', [128, 64, 32]),
        embedding_size=config.get('embedding_size', 16),
        dropout=config.get('dropout', 0.3)
    )


if __name__ == "__main__":
    # Test model
    model = create_model()
    print(model)

    x1 = torch.randn(8, 31)
    x2 = torch.randn(8, 31)

    similarity, emb1, emb2 = model(x1, x2)
    print(f"Similarity shape: {similarity.shape}")
    print(f"Embedding shape: {emb1.shape}")
