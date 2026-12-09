"""Local space-time attention with gated cubic dual upsampling."""
import torch
from torch import nn
from torch.nn import functional as F

from utils.config import ModelConfig
from .comparison import ComparisonModel, TemporalExtractor, windows, restore_windows
from .SimVPv2 import DropPath


class CDUBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.texture = nn.Sequential(nn.Conv2d(cin, 4 * cout, 3, padding=1), nn.PixelShuffle(2))
        self.trend = nn.Conv2d(cin, cout, 3, padding=1)
        self.gate = nn.Conv2d(2 * cout, cout, 1)

    def forward(self, x):
        detail = self.texture(x)
        smooth = self.trend(F.interpolate(x.float(), scale_factor=2, mode="bicubic", align_corners=False).to(x.dtype))
        gate = self.gate(torch.cat((detail, smooth), 1)).sigmoid()
        return smooth + gate * (detail - smooth)


class LocalSTAttentionBlock(nn.Module):
    def __init__(self, dim, shift, probability):
        super().__init__()
        self.shift = shift
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Conv2d(dim, 4*dim, 1), nn.GELU(),
                                nn.Conv2d(4*dim, 4*dim, 3, padding=1, groups=4*dim),
                                nn.GELU(), nn.Conv2d(4*dim, dim, 1))
        self.drop = DropPath(probability)

    def forward(self, x):
        b, t, h, w, _ = x.shape
        local = self.norm(x)
        mask = None
        if self.shift:
            local = local.roll((-2, -2), (2, 3))
            # Mark wrapped rows and columns in the shifted coordinate system.
            rows = torch.arange(h, device=x.device) >= h - 2
            cols = torch.arange(w, device=x.device) >= w - 2
            region = 2 * rows[:, None] + cols
            ids = windows(region.expand(b, t, h, w).unsqueeze(-1)).squeeze(-1)
            mask = (ids[:, :, None] != ids[:, None, :]).repeat_interleave(self.attn.num_heads, 0)
        tokens = windows(local)
        result = self.attn(tokens, tokens, tokens, attn_mask=mask, need_weights=False)[0]
        local = restore_windows(result, x.shape)
        x = x + self.drop(local.roll((2, 2), (2, 3)) if self.shift else local)
        frames = self.ff_norm(x).flatten(0, 1).movedim(-1, 1)
        return x + self.drop(self.ff(frames).movedim(1, -1).reshape_as(x))


class ExPreCast(ComparisonModel):
    def __init__(self, config: ModelConfig):
        hidden = config.exprecast_hidden
        dim = 4 * hidden
        super().__init__(config, hidden, dim, up=CDUBlock, activation=nn.GELU)
        self.blocks = nn.Sequential(*(LocalSTAttentionBlock(dim, i % 2, config.simvpv2_drop_path)
                                      for i in range(config.exprecast_blocks)))
        self.temporal = TemporalExtractor(dim, self.leads)
        self.time = nn.Parameter(torch.randn(1, self.input_steps, 1, 1, dim) * 0.02)

    def translate(self, frames):
        tokens = frames.movedim(2, -1)
        return self.temporal(self.blocks(tokens + self.time.to(tokens.dtype)).movedim(-1, 2))
