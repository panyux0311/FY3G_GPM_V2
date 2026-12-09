"""Patch transformer with factorized temporal and spatial attention."""
import torch
from torch import nn
from torch.nn import functional as F

from utils.config import ModelConfig
from .comparison import ComparisonModel, TemporalExtractor
from .SimVPv2 import DropPath


class GatedSTBlock(nn.Module):
    def __init__(self, dim, probability):
        super().__init__()
        self.temporal = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.spatial = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.time_norm = nn.LayerNorm(dim)
        self.space_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.expand = nn.Linear(dim, 8 * dim)
        self.reduce = nn.Linear(4 * dim, dim)
        self.drop = DropPath(probability)

    def forward(self, x):
        b, t, n, d = x.shape
        tokens = self.time_norm(x).transpose(1, 2).reshape(b*n, t, d)
        update = self.temporal(tokens, tokens, tokens, need_weights=False)[0]
        x = x + self.drop(update.reshape(b, n, t, d).transpose(1, 2))
        tokens = self.space_norm(x).flatten(0, 1)
        update = self.spatial(tokens, tokens, tokens, need_weights=False)[0]
        x = x + self.drop(update.reshape_as(x))
        gate, values = self.expand(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.reduce(F.silu(gate) * values))


class PredFormer(ComparisonModel):
    def __init__(self, config: ModelConfig):
        dim = config.predformer_dim
        super().__init__(config, 64, dim, patch=True)
        self.position = nn.Parameter(torch.randn(1, 1, 256, dim) * 0.02)
        self.time = nn.Parameter(torch.randn(1, self.input_steps, 1, dim) * 0.02)
        self.blocks = nn.Sequential(*(GatedSTBlock(dim, config.simvpv2_drop_path)
                                      for _ in range(config.predformer_depth)))
        self.temporal = TemporalExtractor(dim, self.leads)

    def translate(self, frames):
        tokens = frames.flatten(3).transpose(2, 3)
        position = (self.position + self.time).to(tokens.dtype)
        tokens = self.blocks(tokens + position)
        return self.temporal(tokens.transpose(2, 3).reshape_as(frames))
