import torch
import torch.nn as nn


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ResidualBlock(nn.Module):
    """Small residual MLP block for compact tile-count features."""

    def __init__(self, width, dropout=0.05):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.activation(x + self.layers(x))


class DiscardValueNetwork(nn.Module):
    """Scores one discard action for a 69-dim action/hand/discard state."""

    def __init__(self):
        super().__init__()
        self.action_embedding = nn.Embedding(34, 12)
        self.input_norm = nn.LayerNorm(34 * 4 + 12)
        self.input_proj = nn.Sequential(
            nn.Linear(34 * 4 + 12, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.backbone = nn.Sequential(
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            nn.Dropout(0.05),
        )
        self.value_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.to(device)

    def forward(self, x):
        x = x.to(device)
        action_idx = x[:, 0].round().long().clamp_(0, 33)
        hand = x[:, 1:35].clamp(0, 4) / 4.0
        discards = x[:, 35:69].clamp(0, 4) / 4.0
        visible = torch.clamp(hand + discards, 0, 4) / 4.0
        hidden = 1.0 - visible
        action = self.action_embedding(action_idx)
        features = torch.cat([action, hand, discards, visible, hidden], dim=1)
        features = self.input_norm(features)
        features = self.input_proj(features)
        return self.value_head(self.backbone(features))
