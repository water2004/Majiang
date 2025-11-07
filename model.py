import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RES_CNN_MODEL(nn.Module):
    def __init__(self):
        super(RES_CNN_MODEL, self).__init__()

        # 保持原始激活函数和正则化配置
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.2)

        # 输入特征处理（保持原始结构）
        self.input_proj = nn.Sequential(
            nn.Linear(69, 512),
            nn.LayerNorm(512),
            self.activation,
            nn.Dropout(0.1)
        )

        # 增强的CNN架构（处理全部69维输入）
        self.conv1 = nn.Conv1d(1, 64, kernel_size=5, padding=2)  # 扩大感受野
        self.bn1 = nn.BatchNorm1d(64)

        # 优化的残差块结构
        self.res_blocks = nn.ModuleList([
            self._make_res_block(64, 64),
            self._make_res_block(64, 128),
            self._make_res_block(128, 256)
        ])

        self.shortcuts = nn.ModuleList([
            nn.Identity(),
            nn.Conv1d(64, 128, 1),
            nn.Conv1d(128, 256, 1)
        ])

        # 简化的注意力机制（无位置编码）
        self.attention = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        # 特征融合优化
        self.fusion = nn.Sequential(
            nn.Linear(256 + 256, 512),  # 合并CNN和注意力特征
            nn.LayerNorm(512),
            self.activation,
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            self.activation
        )

        # 保持原始输出结构
        self.final_layers = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            self.activation,
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )

        self.to(device)

    def _make_res_block(self, in_channels, out_channels):
        """优化的残差块"""
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm1d(out_channels),
            self.activation,
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm1d(out_channels),
            self.dropout
        )

    def forward(self, x):
        x = x.to(device)

        # 初始特征提取（保持原始流程）
        input_features = self.input_proj(x)

        # CNN特征提取（处理全部输入）
        cnn_input = x.view(x.size(0), 1, -1)  # [batch, 1, 69]
        out = self.activation(self.bn1(self.conv1(cnn_input)))

        # 残差块处理
        for res_block, shortcut in zip(self.res_blocks, self.shortcuts):
            identity = shortcut(out)
            out = res_block(out)
            out = out + identity
            out = self.activation(out)

        # CNN特征池化
        cnn_features = F.adaptive_avg_pool1d(out, 1).flatten(1)

        # 注意力机制优化（无位置编码）
        attn_input = input_features.view(input_features.size(0), -1, 256)
        attn_output, _ = self.attention(attn_input, attn_input, attn_input)
        attn_features = attn_output.mean(dim=1)

        # 特征融合
        combined = torch.cat([cnn_features, attn_features], dim=1)
        fused = self.fusion(combined)

        return self.final_layers(fused)
