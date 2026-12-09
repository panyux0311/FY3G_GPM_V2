"""Cuboid attention with four global context vectors shared across windows."""
import torch
from torch import nn

from utils.config import ModelConfig
from .comparison import ComparisonModel, TemporalExtractor, windows, restore_windows
from .SimVPv2 import DropPath


class CuboidAttentionBlock(nn.Module):
    def __init__(self, dim, probability):
        super().__init__()
        self.local = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.global_attention = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.global_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
        self.global_ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
        self.drop = DropPath(probability)

    def forward(self, frames, context):
        normalized = self.norm(frames)
        tokens = windows(normalized)
        global_tokens = self.global_norm(context)
        all_tokens = normalized.flatten(1, 3)
        context = context + self.drop(self.global_attention(global_tokens, all_tokens, all_tokens, need_weights=False)[0])
        context = context + self.drop(self.global_ff(context))
        replicated = self.global_norm(context).repeat_interleave(tokens.size(0) // frames.size(0), dim=0)
        keys = torch.cat((tokens, replicated), dim=1)
        update = self.local(tokens, keys, keys, need_weights=False)[0]
        frames = frames + self.drop(restore_windows(update, frames.shape))
        return frames + self.drop(self.ff(frames)), context


class Earthformer(ComparisonModel):
    def __init__(self, config: ModelConfig):
        dim = config.earthformer_dim
        super().__init__(config, config.earthformer_hidden, dim)
        self.context = nn.Parameter(torch.randn(1, 4, dim) * 0.02)
        self.position = nn.Parameter(torch.randn(1, self.input_steps, 16, 16, dim) * 0.02)
        self.blocks = nn.ModuleList(CuboidAttentionBlock(dim, config.simvpv2_drop_path)
                                    for _ in range(config.earthformer_depth))
        self.temporal = TemporalExtractor(dim, self.leads)

    def translate(self, frames):
        tokens = frames.movedim(2, -1) + self.position.to(frames.dtype)
        context = self.context.to(tokens.dtype).expand(tokens.size(0), -1, -1)
        for block in self.blocks:
            tokens, context = block(tokens, context)
        return self.temporal(tokens.movedim(-1, 2))
