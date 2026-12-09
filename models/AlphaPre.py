"""Amplitude and phase forecasting on the encoder's real Fourier spectrum."""
import torch
from torch import nn
from torch.nn import functional as F

from utils.config import ModelConfig
from .comparison import ComparisonModel, conv


class PhaseNet(nn.Module):
    def __init__(self, dim, steps, leads, depth):
        super().__init__()
        self.project = nn.Conv2d(2 * steps * dim, 2 * dim, 1)
        self.blocks = nn.ModuleList(conv(2 * dim, 2 * dim) for _ in range(depth))
        self.out = nn.Conv2d(2 * dim, leads * 2 * dim, 1)
        self.leads = leads

    def forward(self, phase):
        z = self.project(phase.flatten(1, 2))
        for block in self.blocks:
            z = z + block(z)
        pair = self.out(z).unflatten(1, (self.leads, 2, -1)).float()
        length = pair.norm(dim=2, keepdim=True)
        fallback = torch.zeros_like(pair)
        fallback[:, :, 0] = 1
        return torch.where(length > 1e-6, pair / length.clamp_min(1e-6), fallback).unbind(2)


class AmplitudeNet(nn.Module):
    def __init__(self, dim, depth, steps, leads):
        super().__init__()
        self.spectral = nn.ModuleList(nn.Sequential(nn.Conv2d(dim, dim, 1), conv(dim, dim)) for _ in range(depth))
        self.spatial = nn.ModuleList(conv(dim, dim) for _ in range(depth))
        self.out = nn.Conv2d(steps * dim, leads * dim, 1)
        self.leads = leads

    def forward(self, amp, phasor, size):
        b, t = amp.shape[:2]
        z = amp.flatten(0, 1)
        for spectral, spatial in zip(self.spectral, self.spatial):
            z = z + spectral(z)
            field = torch.fft.irfft2(z.float() * phasor, s=size, norm="ortho")
            correction = torch.fft.rfft2(spatial(field).float(), norm="ortho")
            z = z + correction.abs()
        return F.softplus(self.out(z.unflatten(0, (b, t)).flatten(1, 2))).unflatten(1, (self.leads, -1))


class AlphaPre(ComparisonModel):
    def __init__(self, config: ModelConfig):
        hidden = config.alphapre_hidden
        dim = 2 * hidden
        super().__init__(config, hidden, dim)
        self.phase = PhaseNet(dim, self.input_steps, self.leads, config.alphapre_blocks)
        self.amplitude = AmplitudeNet(dim, config.alphapre_blocks, self.input_steps, self.leads)
        self.spatial = nn.Conv2d(dim * self.input_steps, dim * self.leads, 1)
        self.gate = nn.Conv2d(2 * dim, dim, 3, padding=1)
        self.lead_embedding = nn.Parameter(torch.randn(1, self.leads, dim, 1, 1) * 0.02)

    def translate(self, frames):
        size = frames.shape[-2:]
        spec = torch.fft.rfft2(frames.float(), norm="ortho")
        amp = (spec.real.square() + spec.imag.square() + 1e-6).sqrt()
        phasor = spec / (amp + 1e-6)
        cos, sin = self.phase(torch.cat((phasor.real, phasor.imag), dim=2))
        forecast = self.amplitude(amp, phasor.flatten(0, 1), size).float()
        spectrum = torch.complex(forecast * cos, forecast * sin)
        field = torch.fft.irfft2(spectrum, s=size, norm="ortho").to(frames.dtype)
        residual = self.spatial(frames.flatten(1, 2)).unflatten(1, (self.leads, -1))
        gate = self.gate(torch.cat((field, residual), dim=2).flatten(0, 1)).sigmoid().reshape_as(field)
        return residual + gate * (field - residual) + self.lead_embedding.to(field.dtype)
