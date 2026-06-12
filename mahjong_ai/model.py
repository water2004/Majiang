import torch
import torch.nn as nn

from mahjong_ai.features import ACTION_STATE_SIZE, ACTION_TYPE_COUNT, NO_TILE, PHASE_COUNT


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


class ActionValueNetwork(nn.Module):
    """Scores one legal Mahjong action for a full state/action pair."""

    def __init__(self):
        super().__init__()
        self.action_type_embedding = nn.Embedding(ACTION_TYPE_COUNT, 8)
        self.tile_embedding = nn.Embedding(35, 12)
        self.phase_embedding = nn.Embedding(PHASE_COUNT, 4)
        feature_width = 8 + 12 + 4 + 4 + 34 * 4
        self.input_norm = nn.LayerNorm(feature_width)
        self.input_proj = nn.Sequential(
            nn.Linear(feature_width, 256),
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
        if x.shape[1] != ACTION_STATE_SIZE:
            raise RuntimeError(f"expected state width {ACTION_STATE_SIZE}, got {x.shape[1]}")

        action_type = x[:, 0].round().long().clamp_(0, ACTION_TYPE_COUNT - 1)
        tile = (x[:, 1].round().long() + 1).clamp_(0, 34)
        phase = x[:, 2].round().long().clamp_(0, PHASE_COUNT - 1)
        meld_count = x[:, 3:4].clamp(0, 4) / 4.0
        ready = x[:, 4:5].clamp(0, 1)
        drawn = (x[:, 5:6].clamp(NO_TILE, 33) + 1.0) / 34.0
        last_discard = (x[:, 6:7].clamp(NO_TILE, 33) + 1.0) / 34.0
        hand = x[:, 7:41].clamp(0, 4) / 4.0
        visible = x[:, 41:75].clamp(0, 4) / 4.0
        meld_tiles = x[:, 75:109].clamp(0, 4) / 4.0
        hidden = 1.0 - torch.clamp(visible, 0, 1)

        features = torch.cat(
            [
                self.action_type_embedding(action_type),
                self.tile_embedding(tile),
                self.phase_embedding(phase),
                meld_count,
                ready,
                drawn,
                last_discard,
                hand,
                visible,
                meld_tiles,
                hidden,
            ],
            dim=1,
        )
        features = self.input_norm(features)
        features = self.input_proj(features)
        return self.value_head(self.backbone(features))
