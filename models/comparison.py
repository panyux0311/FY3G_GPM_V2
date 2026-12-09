"""Input, masked skip and lead decoding shared by the comparison backbones."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from schema import PATCH_SIZE
from .SimVPv2 import _compute_physics_features
from .precipitation import PrecipitationModel


def conv(cin, cout, stride=1, activation=nn.SiLU):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1),
                         nn.GroupNorm(math.gcd(8, cout), cout), activation())


class TemporalExtractor(nn.Module):
    """Learn a separate content-dependent temporal average for each lead."""
    def __init__(self, dim, leads):
        super().__init__()
        self.score = nn.Linear(dim, leads)

    def forward(self, frames):
        weights = self.score(frames.movedim(2, -1)).softmax(dim=1)
        return torch.einsum("bthwl,btchw->blchw", weights, frames)


class SmoothUp(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.project = conv(cin, cout)

    def forward(self, x):
        return self.project(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))


class ComparisonModel(PrecipitationModel):
    def __init__(self, config, hidden, dim, up=SmoothUp, patch=False, activation=nn.SiLU):
        super().__init__(config, hidden, dim)
        self.physics = config.simvpv2_physics_features
        channels = self.input_channels + 7 * self.physics
        self.full = conv(channels, hidden, activation=activation)
        self.patch = patch
        if patch:
            self.embed = nn.Conv2d(channels, dim, 4, 4)
        else:
            self.mid = conv(hidden, hidden, 2, activation)
            self.embed = nn.Sequential(conv(hidden, dim, 2, activation), conv(dim, dim, activation=activation))
            self.mid_merge = conv(2 * hidden, hidden)
        self.mid_up = up(dim, hidden)
        self.full_up = up(hidden, hidden)
        self.full_merge = conv(2 * hidden, hidden)
        self.leads = self.forecast_leads if self.multi_lead else 1

    def forward(self, x):
        expected = (self.input_steps, self.input_channels, PATCH_SIZE, PATCH_SIZE)
        if x.ndim != 5 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"Expected input [B, {expected}], got {tuple(x.shape)}")
        b, t = x.shape[:2]
        frames = (_compute_physics_features(x) if self.physics else x).flatten(0, 1)
        mask = x[:, :, 20:40].bool().any(2, keepdim=True).flatten(0, 1)
        full = self.full(frames)

        def fuse(decoded, skip, observed, merge):
            skip = (skip * observed).unflatten(0, (b, t)).mean(1)
            return merge(torch.cat((decoded, skip.repeat_interleave(self.leads, dim=0)), dim=1))

        if self.patch:
            latent = self.embed(frames)
        else:
            mid = self.mid(full)
            latent = self.embed(mid)
        feature = self.translate(latent.unflatten(0, (b, t)))
        decoded = self.mid_up(feature.flatten(0, 1))
        if not self.patch:
            decoded = fuse(decoded, mid, F.max_pool2d(mask.to(mid.dtype), 2), self.mid_merge)
        decoded = fuse(self.full_up(decoded), full, mask, self.full_merge)
        if self.multi_lead:
            decoded = decoded.unflatten(0, (b, self.leads))
        return self._forecast_outputs(x, decoded, feature)


def windows(frames):
    b, t, h, w, d = frames.shape
    return frames.reshape(b, t, h//4, 4, w//4, 4, d).permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, t*16, d)


def restore_windows(tokens, shape):
    b, t, h, w, d = shape
    return tokens.reshape(b, h//4, w//4, t, 4, 4, d).permute(0, 3, 1, 4, 2, 5, 6).reshape(shape)
