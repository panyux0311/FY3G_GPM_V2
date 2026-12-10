"""SimVPv2-style spatial encoder, gSTA temporal translator, and decoder.

The architecture follows Tan et al., SimVPv2 (arXiv:2211.12509). This
implementation is written for the project's three-frame precipitation contract.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from schema import PATCH_SIZE
from utils.config import ModelConfig

from .precipitation import PrecipitationModel


def _make_norm(channels: int, use_groupnorm: bool) -> nn.Module:
    if not use_groupnorm:
        return nn.BatchNorm2d(channels)
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


def _compute_physics_features(x: torch.Tensor) -> torch.Tensor:
    """Derive 7 zero-cost radar physics channels from the 43-channel input:
    - frame_recency: observation recency (0.33 / 0.67 / 1.0 where observed, else 0)
    - low_mean: masked mean reflectivity over 2-5 km (Ku+Ka)
    - high_mean: masked mean reflectivity over 6-11 km (Ku+Ka)
    - vertical_shear: high_mean - low_mean where both low & high valid
    - dfr_low: Ku - Ka dual-frequency ratio over 2-5 km where both bands valid
    - dfr_mid: Ku - Ka dual-frequency ratio over 6-11 km where both bands valid
    - col_max: column-maximum valid reflectivity across all 20 Ku/Ka layers
    """
    batch, steps, _, height, width = x.shape
    ku = x[:, :, 0:10]
    ka = x[:, :, 10:20]
    ku_valid = x[:, :, 20:30] > 0.5
    ka_valid = x[:, :, 30:40] > 0.5

    refl_all = x[:, :, 0:20]
    valid_all = x[:, :, 20:40] > 0.5
    any_valid = valid_all.any(dim=2, keepdim=True)

    recency_scale = torch.linspace(1.0 / steps, 1.0, steps, device=x.device, dtype=x.dtype).view(1, steps, 1, 1, 1)
    frame_recency = any_valid.to(x.dtype) * recency_scale

    low_refl = torch.cat((ku[:, :, 0:4], ka[:, :, 0:4]), dim=2)
    low_valid = torch.cat((ku_valid[:, :, 0:4], ka_valid[:, :, 0:4]), dim=2)
    low_count = low_valid.to(x.dtype).sum(dim=2, keepdim=True)
    low_mean = (low_refl * low_valid.to(x.dtype)).sum(dim=2, keepdim=True) / low_count.clamp_min(1.0)

    high_refl = torch.cat((ku[:, :, 4:10], ka[:, :, 4:10]), dim=2)
    high_valid = torch.cat((ku_valid[:, :, 4:10], ka_valid[:, :, 4:10]), dim=2)
    high_count = high_valid.to(x.dtype).sum(dim=2, keepdim=True)
    high_mean = (high_refl * high_valid.to(x.dtype)).sum(dim=2, keepdim=True) / high_count.clamp_min(1.0)

    both_lh = (low_count > 0) & (high_count > 0)
    vertical_shear = torch.where(both_lh, high_mean - low_mean, torch.zeros_like(low_mean))

    dual_low = ku_valid[:, :, 0:4] & ka_valid[:, :, 0:4]
    dual_low_cnt = dual_low.to(x.dtype).sum(dim=2, keepdim=True)
    dfr_low = ((ku[:, :, 0:4] - ka[:, :, 0:4]) * dual_low.to(x.dtype)).sum(dim=2, keepdim=True) / dual_low_cnt.clamp_min(1.0)

    dual_mid = ku_valid[:, :, 4:10] & ka_valid[:, :, 4:10]
    dual_mid_cnt = dual_mid.to(x.dtype).sum(dim=2, keepdim=True)
    dfr_mid = ((ku[:, :, 4:10] - ka[:, :, 4:10]) * dual_mid.to(x.dtype)).sum(dim=2, keepdim=True) / dual_mid_cnt.clamp_min(1.0)

    neg_fill = torch.full_like(refl_all, -1e4)
    col_max_raw = torch.where(valid_all, refl_all, neg_fill).max(dim=2, keepdim=True).values
    col_max = torch.where(any_valid, col_max_raw, torch.zeros_like(col_max_raw))

    extra = torch.cat((frame_recency, low_mean, high_mean, vertical_shear, dfr_low, dfr_mid, col_max), dim=2)
    return torch.cat((x, extra), dim=2)


def _warp_feature(feature: torch.Tensor, flow_px: torch.Tensor) -> torch.Tensor:
    """Backward-warp feature [N, C, H, W] using pixel displacement flow_px [N, 2, H_f, W_f]."""
    batch, _, height, width = feature.shape
    if flow_px.shape[-2:] != (height, width):
        flow = F.interpolate(flow_px, size=(height, width), mode="bilinear", align_corners=True)
    else:
        flow = flow_px
    ys = torch.linspace(-1.0, 1.0, height, device=feature.device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, width, device=feature.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)
    norm_dx = flow[:, 0].float() * (2.0 / max(width - 1, 1))
    norm_dy = flow[:, 1].float() * (2.0 / max(height - 1, 1))
    sample_grid = base_grid - torch.stack((norm_dx, norm_dy), dim=-1)
    warped = F.grid_sample(
        feature.float(), sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return warped.to(feature.dtype)


class DropPath(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, device=x.device) < keep
        return x * mask.to(x.dtype) / keep


class GatedSpatialBlock(nn.Module):
    """Large-kernel gated spatial attention plus a depthwise convolution MLP."""

    def __init__(self, channels: int, mlp_ratio: float, drop_path: float, use_groupnorm: bool = False) -> None:
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.norm1 = _make_norm(channels, use_groupnorm)
        self.project_in = nn.Conv2d(channels, channels, 1)
        self.local = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.dilated = nn.Conv2d(channels, channels, 7, padding=9, dilation=3, groups=channels)
        self.gate = nn.Conv2d(channels, channels * 2, 1)
        self.project_out = nn.Conv2d(channels, channels, 1)
        self.norm2 = _make_norm(channels, use_groupnorm)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )
        self.layer_scale_1 = nn.Parameter(torch.full((channels, 1, 1), 1e-2))
        self.layer_scale_2 = nn.Parameter(torch.full((channels, 1, 1), 1e-2))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.dilated(self.local(F.gelu(self.project_in(self.norm1(x)))))
        value, gate = self.gate(attention).chunk(2, dim=1)
        x = x + self.drop_path(self.layer_scale_1 * self.project_out(value * gate.sigmoid()))
        return x + self.drop_path(self.layer_scale_2 * self.mlp(self.norm2(x)))


class SpectralAPBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(1, channels // 4)
        self.amplitude = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))
        self.phase = nn.Sequential(nn.Conv2d(2 * channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))
        self.spectral_scale = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            spec = torch.fft.rfft2(x.float(), norm="ortho")
            amp = (spec.real.square() + spec.imag.square() + 1e-6).sqrt()
            cos_p, sin_p = spec.real / amp, spec.imag / amp
            refined = amp * (1 + self.amplitude(amp).tanh())
            angle = 0.1 * self.phase(torch.cat((cos_p, sin_p), dim=1)).tanh()
            cos_d, sin_d = angle.cos(), angle.sin()
            rotated = torch.complex(cos_p * cos_d - sin_p * sin_d, sin_p * cos_d + cos_p * sin_d)
            detail = torch.fft.irfft2(refined * rotated, s=x.shape[-2:], norm="ortho")
            return (x.float() + self.spectral_scale * detail).to(x.dtype)


class DualUpsample2x(nn.Module):
    def __init__(self, channels: int, use_groupnorm: bool = True) -> None:
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(channels, 4 * channels, 3, padding=1), nn.PixelShuffle(2))
        self.gate = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        detail = self.detail(x)
        smooth = F.interpolate(x.float(), scale_factor=2, mode="bicubic", align_corners=False).to(x.dtype)
        gate = self.gate(torch.cat((detail, smooth), dim=1)).sigmoid()
        return gate * detail + (1 - gate) * smooth


class SpatialBlock(nn.Sequential):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        downsample: bool = False,
        use_groupnorm: bool = False,
    ) -> None:
        norm = _make_norm(output_channels, True) if use_groupnorm else nn.GroupNorm(1, output_channels)
        super().__init__(
            nn.Conv2d(input_channels, output_channels, 3, stride=2 if downsample else 1, padding=1),
            norm,
            nn.SiLU(),
        )


class SimVPv2(PrecipitationModel):
    architecture_name = "simvpv2"

    def __init__(self, config: ModelConfig) -> None:
        spatial = int(config.simvpv2_hidden_spatial)
        temporal = int(config.simvpv2_hidden_temporal)
        stages = int(config.simvpv2_spatial_layers)
        blocks = int(config.simvpv2_temporal_layers)
        if spatial <= 0 or temporal <= 0 or stages < 2 or stages % 2 or blocks < 2:
            raise ValueError("SimVPv2 requires positive widths, even spatial layers >= 2, and temporal layers >= 2")
        super().__init__(config, decoded_channels=spatial, feature_channels=spatial)

        self.use_groupnorm = bool(config.simvpv2_use_groupnorm)
        self.physics_features = bool(config.simvpv2_physics_features)
        self.flow_skip = bool(config.simvpv2_flow_skip)
        self.flow_max_displacement = float(config.simvpv2_flow_max_displacement)
        flow_caps = getattr(config, "simvpv2_flow_max_displacement_by_lead", None)
        if flow_caps is not None:
            if len(flow_caps) != self.forecast_leads:
                raise ValueError("simvpv2_flow_max_displacement_by_lead length must equal forecast_leads")
            self.flow_max_displacement_by_lead: tuple[float, ...] | None = tuple(float(v) for v in flow_caps)
            self.register_buffer(
                "flow_max_displacement_leads",
                torch.tensor(self.flow_max_displacement_by_lead, dtype=torch.float32).view(1, self.forecast_leads, 1, 1, 1),
                persistent=False,
            )
        else:
            self.flow_max_displacement_by_lead = None
            self.flow_max_displacement_leads = None
        self.skip_dropout_p = float(getattr(config, "simvpv2_skip_dropout", 0.0))
        self.lead_embedding_enabled = bool(config.simvpv2_lead_embedding)
        enc_in_channels = self.input_channels + (7 if self.physics_features else 0)

        downsample = [stage % 2 == 1 for stage in range(stages)]
        self.encoder = nn.ModuleList(
            SpatialBlock(
                enc_in_channels if stage == 0 else spatial,
                spatial,
                downsample[stage],
                use_groupnorm=self.use_groupnorm,
            )
            for stage in range(stages)
        )
        self.temporal_in = nn.Conv2d(self.input_steps * spatial, temporal, 1)
        self.temporal_blocks = nn.Sequential(*[
            GatedSpatialBlock(
                temporal,
                config.simvpv2_mlp_ratio,
                config.simvpv2_drop_path * stage / max(1, blocks - 1),
                use_groupnorm=self.use_groupnorm,
            )
            for stage in range(blocks)
        ])
        self.temporal_out = nn.Conv2d(temporal, self.input_steps * spatial, 1)
        if self.multi_lead:
            self.skip_fusion = nn.Conv2d(self.input_steps * spatial, self.forecast_leads * spatial, 1, bias=False)
        if self.flow_skip:
            self.flow_predictor = nn.Sequential(
                nn.Conv2d(spatial, spatial, 3, padding=1),
                _make_norm(spatial, self.use_groupnorm),
                nn.SiLU(),
                nn.Conv2d(spatial, 2, 3, padding=1),
            )
            nn.init.zeros_(self.flow_predictor[-1].weight)
            nn.init.zeros_(self.flow_predictor[-1].bias)
            skip_merge_layers: list[nn.Module] = [
                nn.Conv2d(spatial * 2, spatial, 3, padding=1),
                _make_norm(spatial, self.use_groupnorm),
                nn.SiLU(),
            ]
            if self.skip_dropout_p > 0:
                skip_merge_layers.append(nn.Dropout2d(self.skip_dropout_p))
            self.skip_merge = nn.Sequential(*skip_merge_layers)
            if stages >= 4:
                self.mid_skip_fusion = nn.Conv2d(
                    self.input_steps * spatial, self.forecast_leads * spatial, 1, bias=False
                )
                mid_skip_merge_layers: list[nn.Module] = [
                    nn.Conv2d(spatial * 2, spatial, 3, padding=1),
                    _make_norm(spatial, self.use_groupnorm),
                    nn.SiLU(),
                ]
                if self.skip_dropout_p > 0:
                    mid_skip_merge_layers.append(nn.Dropout2d(self.skip_dropout_p))
                self.mid_skip_merge = nn.Sequential(*mid_skip_merge_layers)
        if self.lead_embedding_enabled:
            self.lead_scale = nn.Parameter(torch.zeros(stages, self.forecast_leads, spatial, 1, 1))
            self.lead_shift = nn.Parameter(torch.zeros(stages, self.forecast_leads, spatial, 1, 1))
        self.decoder = nn.ModuleList(
            SpatialBlock(spatial, spatial, use_groupnorm=self.use_groupnorm) for _ in range(stages)
        )
        self.decoder_dropout = nn.Dropout2d(self.skip_dropout_p) if self.skip_dropout_p > 0 else nn.Identity()
        self.upsample = list(reversed(downsample))
        self.spectral_ap = SpectralAPBlock(temporal) if config.simvpv2_spectral_ap else None
        self.dual_upsample = None
        if config.simvpv2_dual_upsample:
            self.dual_upsample = nn.ModuleDict({
                str(i): DualUpsample2x(spatial, self.use_groupnorm) for i, up in enumerate(self.upsample) if up
            })
        self.contrast_gate = None
        if config.simvpv2_contrast_refine:
            self.contrast_gate = nn.Conv2d(spatial, spatial, 1)
            self.contrast_scale = nn.Parameter(torch.full((spatial, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        expected = (self.input_steps, self.input_channels, PATCH_SIZE, PATCH_SIZE)
        if x.ndim != 5 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"SimVPv2 input must be [B,{','.join(map(str, expected))}], got {tuple(x.shape)}")
        batch, steps, _, height, width = x.shape
        x_in = _compute_physics_features(x) if self.physics_features else x
        in_channels = x_in.shape[2]
        encoded = x_in.reshape(batch * steps, in_channels, height, width)
        observed_full = x[:, :, 20:40].bool().any(dim=2, keepdim=True)
        skip = None
        skip_mid = None
        for stage, layer in enumerate(self.encoder):
            encoded = layer(encoded)
            if stage == 0:
                frames = encoded.reshape(batch, steps, *encoded.shape[1:])
                if self.multi_lead:
                    skip = self.skip_fusion((frames * observed_full).reshape(batch, -1, height, width))
                    skip = skip.reshape(batch * self.forecast_leads, *frames.shape[2:])
                else:
                    skip = frames[:, -1]
            elif self.flow_skip and stage == 2 and hasattr(self, "mid_skip_fusion"):
                frames_mid = encoded.reshape(batch, steps, *encoded.shape[1:])
                obs_mid = F.max_pool2d(
                    observed_full.float().reshape(batch * steps, 1, height, width), 2, stride=2
                ).reshape(batch, steps, 1, *encoded.shape[-2:])
                skip_mid = self.mid_skip_fusion(
                    (frames_mid * obs_mid).reshape(batch, -1, *encoded.shape[-2:])
                )
                skip_mid = skip_mid.reshape(batch * self.forecast_leads, *frames_mid.shape[2:])

        latent_shape = encoded.shape[1:]
        stacked = encoded.reshape(batch, steps * latent_shape[0], *latent_shape[1:])
        latent = self.temporal_blocks(self.temporal_in(stacked))
        if self.spectral_ap is not None:
            latent = self.spectral_ap(latent)
        translated = self.temporal_out(latent)
        features = translated.reshape(batch, self.forecast_leads, *latent_shape)
        feature = features if self.multi_lead else features[:, -1]

        decoded = feature.reshape(batch * self.forecast_leads, *latent_shape) if self.multi_lead else feature
        predicted_flow = None
        if self.flow_skip:
            raw_flow = torch.tanh(self.flow_predictor(decoded))
            if self.flow_max_displacement_leads is not None and self.multi_lead:
                caps = self.flow_max_displacement_leads.to(device=raw_flow.device, dtype=raw_flow.dtype)
                predicted_flow = (
                    raw_flow.reshape(batch, self.forecast_leads, 2, *raw_flow.shape[-2:]) * caps
                ).reshape_as(raw_flow)
            else:
                predicted_flow = self.flow_max_displacement * raw_flow
            skip = _warp_feature(skip, predicted_flow)
            if skip_mid is not None:
                skip_mid = _warp_feature(skip_mid, predicted_flow * 0.5)

        mid_merge_stage = len(self.decoder) - 3 if skip_mid is not None else -1
        for stage, layer in enumerate(self.decoder):
            if self.upsample[stage]:
                if self.dual_upsample is not None:
                    decoded = self.dual_upsample[str(stage)](decoded)
                else:
                    decoded = F.interpolate(decoded, scale_factor=2, mode="bilinear", align_corners=False)
            if stage == mid_merge_stage and skip_mid is not None:
                decoded = self.mid_skip_merge(torch.cat((decoded, skip_mid), dim=1))
            if stage == len(self.decoder) - 1:
                if self.flow_skip:
                    decoded = self.skip_merge(torch.cat((decoded, skip), dim=1))
                else:
                    decoded = decoded + skip
            decoded = layer(decoded)
            if self.lead_embedding_enabled and self.multi_lead:
                planes = decoded.reshape(batch, self.forecast_leads, *decoded.shape[1:])
                planes = planes * (1.0 + self.lead_scale[stage]) + self.lead_shift[stage]
                decoded = planes.reshape(batch * self.forecast_leads, *decoded.shape[1:])
        decoded = self.decoder_dropout(decoded)
        if self.contrast_gate is not None:
            contrast = decoded - F.avg_pool2d(decoded, 3, stride=1, padding=1)
            decoded = decoded + self.contrast_scale * self.contrast_gate(decoded).sigmoid() * contrast
        if self.multi_lead:
            decoded = decoded.reshape(batch, self.forecast_leads, *decoded.shape[1:])
        outputs = self._forecast_outputs(x, decoded, feature)
        if predicted_flow is not None:
            outputs["predicted_flow"] = predicted_flow.reshape(batch, self.forecast_leads, 2, *latent_shape[-2:])
        return outputs
