from torch import nn


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, embedding_dim=8):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Tanh(),
        )

    def forward(self, features):
        return self.layers(features)


class EncoderClassifier(nn.Module):
    def __init__(self, input_dim, variant, hidden_dim=64, embedding_dim=8):
        super().__init__()
        self.variant = variant
        self.encoder = Encoder(input_dim, hidden_dim, embedding_dim)
        self.subtype_head = nn.Linear(embedding_dim, 5)
        aux_classes = {"A": 0, "B": 2, "C": 10}[variant]
        self.aux_head = nn.Linear(embedding_dim, aux_classes) if aux_classes else None

    def forward(self, features):
        embedding = self.encoder(features)
        subtype_logits = self.subtype_head(embedding)
        aux_logits = self.aux_head(embedding) if self.aux_head is not None else None
        return subtype_logits, aux_logits


class FusionClassifier(nn.Module):
    def __init__(self, hidden_dim=32, embedding_dim=8):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2 * embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 5),
        )

    def forward(self, paired_features):
        return self.layers(paired_features)
