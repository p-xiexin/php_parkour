"""Depth patches for body and policy queries."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


EMBED_DIM = 64
NUM_HEADS = 4


class DepthViT(nn.Module):
    """58 × 87 depth → 60 × 90 → 10 × 15 patches → 150 tokens of width 64."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv2d(1, EMBED_DIM, kernel_size=6, stride=6)
        self.position = nn.Parameter(torch.empty(1, 10 * 15, EMBED_DIM))
        nn.init.trunc_normal_(self.position, std=.02)

        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=EMBED_DIM, nhead=NUM_HEADS, dim_feedforward=2 * EMBED_DIM,
                dropout=0., activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        )
        self.norm = nn.LayerNorm(EMBED_DIM)

    def forward(self, depth: Tensor) -> Tensor:
        """Accept normalized depth [B, 58, 87] or [B, 1, 58, 87]."""
        if depth.ndim == 3:
            depth = depth[:, None]
        # Extend the image edges so padding introduces no artificial depth discontinuity.
        depth = F.pad(depth, (1, 2, 1, 1), mode="replicate")
        patches = self.patch_embedding(depth).flatten(2).transpose(1, 2)

        # Keep one learned position per grid cell in row-major order.
        tokens = patches + self.position.to(patches.dtype)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)
