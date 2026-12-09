"""Masked V6 composite loss for 3-hour GPM surface precipitation."""
from __future__ import annotations

import math
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F

from utils.target_transform import EXCEEDANCE_THRESHOLDS_MM_H, StrongRainTargetTransform, threshold_positive_counts


class ThreeHourStrongRainLoss(nn.Module):
    def __init__(
        self,
        statistics: dict[str, Any],
        rain_threshold: float = 0.1,
        focal_gamma: float = 2.0,
        positive_weight_cap: float = 20.0,
        focal_weight: float = 1.0,
        soft_csi_weight: float = 0.25,
        rain_amount_weight: float = 1.0,
        dry_amount_weight: float = 0.05,
        neighborhood_fss_weight: float = 0.10,
        calibration_bce_weight: float = 0.02,
        exceedance_weight: float = 0.20,
        exceedance_threshold_weights: tuple[float, ...] = (0.4, 0.35, 0.25),
        strong_fss_weight: float = 0.0,
        power_cap: float = 2.0,
        lead_weights: tuple[float, ...] = (1.0, 1.0, 1.0),
        hard_negative_fraction: float = 0.02,
        hard_negative_weight: float = 0.02,
        zone_loss_weights: tuple[float, ...] = (1.0, 1.0, 1.0),
        expected_amount_weight: float = 0.0,
        dry_probability_weighted: bool = False,
        exceedance_positive_weighting: bool = False,
        exceedance_positive_weight_cap: float = 25.0,
        **_: Any,
    ) -> None:
        super().__init__()
        self.transform = StrongRainTargetTransform(statistics, enabled=True)
        self.targets = self.transform.targets
        valid_count = torch.as_tensor(statistics["valid_count"], dtype=torch.float32).reshape(-1)
        rain_count = torch.as_tensor(statistics["rain_count"], dtype=torch.float32).reshape(-1)
        if valid_count.numel() != self.targets or len(lead_weights) == 0 or self.targets % len(lead_weights):
            raise ValueError("statistics / lead weights do not match output targets")

        self.register_buffer(
            "positive_weight",
            torch.sqrt((valid_count - rain_count).clamp_min(1) / rain_count.clamp_min(1)).clamp(1, positive_weight_cap),
        )
        self.register_buffer("supported", rain_count >= 100)
        self.register_buffer("edges", torch.as_tensor(statistics["intensity_edges_mm_h"], dtype=torch.float32))
        self.register_buffer("group_weight", torch.as_tensor(statistics["group_weight"], dtype=torch.float32).reshape(self.targets, -1))
        self.register_buffer("strong_supported", torch.as_tensor(threshold_positive_counts(statistics), dtype=torch.bool).reshape(self.targets, 3))
        positive = torch.as_tensor(threshold_positive_counts(statistics), dtype=torch.float32).reshape(self.targets, 3)
        exceed_weight = torch.sqrt((valid_count[:, None] - positive).clamp_min(1) / positive.clamp_min(1))
        self.register_buffer("exceed_pos_weight", exceed_weight.clamp(1, exceedance_positive_weight_cap)
                             if exceedance_positive_weighting else torch.ones_like(exceed_weight))
        self.register_buffer("zone_loss_weights", torch.as_tensor(zone_loss_weights, dtype=torch.float32))
        self.expected_amount_weight = float(expected_amount_weight)
        self.dry_probability_weighted = bool(dry_probability_weighted)
        self.register_buffer("exceedance_thresholds", torch.as_tensor(EXCEEDANCE_THRESHOLDS_MM_H, dtype=torch.float32))
        weights = torch.as_tensor(lead_weights, dtype=torch.float32)
        self.register_buffer("channel_weight", (weights / weights.mean()).repeat_interleave(self.targets // len(weights)))
        threshold_weights = torch.as_tensor(exceedance_threshold_weights, dtype=torch.float32)
        self.register_buffer("exceedance_weight_by_threshold", threshold_weights / threshold_weights.sum())

        self.rain_threshold = float(rain_threshold)
        self.focal_gamma = float(focal_gamma)
        self.focal_weight = float(focal_weight)
        self.soft_csi_weight = float(soft_csi_weight)
        self.rain_amount_weight = float(rain_amount_weight)
        self.dry_amount_weight = float(dry_amount_weight)
        self.neighborhood_fss_weight = float(neighborhood_fss_weight)
        self.calibration_bce_weight = float(calibration_bce_weight)
        self.exceedance_weight = float(exceedance_weight)
        self.strong_fss_weight = float(strong_fss_weight)
        self.power_cap = float(power_cap)
        self.hard_negative_fraction = float(hard_negative_fraction)
        self.hard_negative_weight = float(hard_negative_weight)

    def _flat(self, value: torch.Tensor) -> torch.Tensor:
        return value.float().reshape(value.shape[0], self.targets, *value.shape[-2:])

    def _mean(self, value: torch.Tensor, mask: torch.Tensor, spatial_weight: torch.Tensor | None = None) -> torch.Tensor:
        weight = mask.float() * self.channel_weight.view(1, -1, 1, 1)
        total = weight.sum((0, 2, 3))
        # Normalize by valid counts, not zone-weight sums: an all-uncovered
        # batch must still have its gradients attenuated by the configured weight.
        if spatial_weight is not None:
            weight = weight * spatial_weight
        terms = (value * weight).sum((0, 2, 3)) / total.clamp_min(1)
        active = total > 0
        channel = self.channel_weight * active
        return (terms * channel).sum() / channel.sum().clamp_min(1)

    def _channel_mean(self, value: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        weight = self.channel_weight * active.float()
        return (value * weight).sum() / weight.sum().clamp_min(1)

    @staticmethod
    def _pool(value: torch.Tensor, valid: torch.Tensor, scale: int) -> tuple[torch.Tensor, torch.Tensor]:
        if scale == 1:
            return value, valid
        fraction = F.avg_pool2d(valid.float(), scale, stride=scale)
        pooled = F.avg_pool2d(value * valid.float(), scale, stride=scale) / fraction.clamp_min(1e-6)
        return pooled, fraction >= 0.5

    def _soft_csi(self, probability: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor,
                  spatial_weight: torch.Tensor | None = None) -> torch.Tensor:
        terms = []
        for scale, weight in ((1, 0.60), (2, 0.25), (4, 0.15)):
            prediction, mask = self._pool(probability, valid, scale)
            observed, _ = self._pool(truth.float(), valid, scale)
            maskf = mask.float()
            attenuation = 1.0
            if spatial_weight is not None:
                pooled_weight, _ = self._pool(spatial_weight.expand_as(probability), valid, scale)
                weighted_mask = maskf * pooled_weight
                attenuation = weighted_mask.sum((0, 2, 3)) / maskf.sum((0, 2, 3)).clamp_min(1)
                maskf = weighted_mask
            intersection = (prediction * observed * maskf).sum((0, 2, 3))
            union = ((prediction + observed - prediction * observed) * maskf).sum((0, 2, 3))
            active = mask.any((0, 2, 3)) & self.supported
            terms.append(weight * self._channel_mean((1.0 - (intersection + 1) / (union + 1)) * attenuation, active))
        return torch.stack(terms).sum()

    def _fss(self, probability: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor,
             spatial_weight: torch.Tensor | None = None) -> torch.Tensor:
        terms = []
        for window in (3, 5):
            fraction = F.avg_pool2d(valid.float(), window, 1, window // 2)
            mask = fraction > 0
            prediction = F.avg_pool2d(probability * valid.float(), window, 1, window // 2) / fraction.clamp_min(1e-6)
            observed = F.avg_pool2d(truth.float() * valid.float(), window, 1, window // 2) / fraction.clamp_min(1e-6)
            error = (prediction - observed).square()
            reference = prediction.square() + observed.square()
            terms.append(self._mean(error / reference.clamp_min(1e-6), mask & self.supported.view(1, -1, 1, 1), spatial_weight))
        return torch.stack(terms).mean()

    def _regression_weights(self, target: torch.Tensor, rainy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups = torch.bucketize(target.contiguous(), self.edges[1:-1], right=True).clamp(0, self.group_weight.shape[1] - 1)
        lookup = self.group_weight.view(1, self.targets, -1, 1, 1).expand(target.shape[0], -1, -1, *target.shape[-2:])
        weight = torch.gather(lookup, 2, groups.unsqueeze(2)).squeeze(2)
        active = rainy & self.supported.view(1, -1, 1, 1)
        weight = weight * (1 + (target / self.transform.q90.view(1, -1, 1, 1)).square()).clamp_max(self.power_cap)
        # Adjusted clamp: allow computed weights down to 0.1, up to 10.0
        return torch.where(active, weight.clamp(0.1, 10.0), torch.zeros_like(weight)), active

    def _hard_negative(self, logits: torch.Tensor, rainy: torch.Tensor, valid: torch.Tensor,
                       spatial_weight: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dry = valid & ~rainy
        bce = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")
        if spatial_weight is not None:
            bce = bce * spatial_weight
        selected = torch.zeros(self.targets, device=logits.device, dtype=torch.int64)
        available = dry.sum((0, 2, 3))
        terms = []
        for channel in range(self.targets):
            count = int(available[channel].item())
            if count:
                k = max(1, math.ceil(self.hard_negative_fraction * count))
                selected[channel] = k
                terms.append(bce[:, channel][dry[:, channel]].topk(k).values.mean())
        return (torch.stack(terms).mean() if terms else logits.sum() * 0), selected, available

    def forward(self, outputs: dict[str, torch.Tensor], target: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self._flat(outputs["occurrence_logits"])
        normalized = self._flat(outputs["amount_normalized"])
        amount_log = self._flat(outputs["amount_log"])
        target = self._flat(target).clamp(0.0, 300.0)
        valid = self._flat(valid).bool()
        rainy = valid & (target >= self.rain_threshold)
        probability = logits.sigmoid()
        spatial_weight = None
        if not torch.all(self.zone_loss_weights == 1):
            if "coverage_zone" not in outputs:
                raise ValueError("Zone-aware loss requires outputs['coverage_zone']")
            zone = outputs["coverage_zone"].long()
            spatial_weight = self.zone_loss_weights[zone].unsqueeze(1)

        bce = F.binary_cross_entropy_with_logits(logits, rainy.float(), pos_weight=self.positive_weight.view(1, -1, 1, 1), reduction="none")
        focal = (1 - torch.where(rainy, probability, 1 - probability)).pow(self.focal_gamma) * bce
        focal_loss = self._mean(focal, valid, spatial_weight)
        csi_loss = self._soft_csi(probability, rainy, valid, spatial_weight)
        fss_loss = self._fss(probability, rainy, valid, spatial_weight)
        calibration = self._mean(F.binary_cross_entropy_with_logits(logits, rainy.float(), reduction="none"), valid, spatial_weight)

        if self.hard_negative_weight:
            hard_loss, hard_selected, hard_available = self._hard_negative(logits, rainy, valid, spatial_weight)
        else:
            hard_loss = logits.sum() * 0
            hard_selected = torch.zeros(self.targets, device=logits.device, dtype=torch.int64)
            hard_available = (valid & ~rainy).sum((0, 2, 3))

        occurrence = (
            self.focal_weight * focal_loss
            + self.soft_csi_weight * csi_loss
            + self.neighborhood_fss_weight * fss_loss
            + self.calibration_bce_weight * calibration
            + self.hard_negative_weight * hard_loss
        )

        target_normalized = self._flat(self.transform.normalize_layer(target.reshape_as(outputs["amount_log"])))
        regression = F.smooth_l1_loss(normalized, target_normalized, reduction="none")
        weight, rain_mask = self._regression_weights(target, rainy)
        rain_amount = self._mean(regression * weight, rain_mask, spatial_weight)
        dry_penalty = amount_log.clamp_min(0).square()
        if self.dry_probability_weighted:
            dry_penalty = probability.detach() * dry_penalty
        dry = self._mean(dry_penalty, valid & ~rainy, spatial_weight)
        amount = self.rain_amount_weight * rain_amount + self.dry_amount_weight * dry
        expected = self._mean(F.smooth_l1_loss(probability * amount_log, torch.log1p(target), reduction="none"),
                              valid, spatial_weight) if self.expected_amount_weight else logits.sum() * 0

        exceed_logits = outputs["intensity_exceedance_logits"].float().reshape(target.shape[0], self.targets, 3, *target.shape[-2:])
        exceed_truth = target.unsqueeze(2) >= self.exceedance_thresholds.view(1, 1, 3, 1, 1)
        exceed_mask = valid.unsqueeze(2) & self.strong_supported.view(1, self.targets, 3, 1, 1)
        exceed_bce = F.binary_cross_entropy_with_logits(
            exceed_logits, exceed_truth.float(), reduction="none",
            pos_weight=self.exceed_pos_weight.view(1, self.targets, 3, 1, 1))
        exceed = sum(self.exceedance_weight_by_threshold[i] * self._mean(exceed_bce[:, :, i], exceed_mask[:, :, i], spatial_weight) for i in range(3))

        total = occurrence + amount + self.exceedance_weight * exceed + self.expected_amount_weight * expected
        return {
            "loss": total,
            "occurrence_loss": occurrence,
            "amount_loss": amount,
            "focal_loss": focal_loss,
            "soft_csi_loss": csi_loss,
            "neighborhood_fss_loss": fss_loss,
            "calibration_bce_loss": calibration,
            "rain_amount_loss": rain_amount,
            "dry_amount_loss": dry,
            "exceedance_loss": exceed,
            "expected_amount_loss": expected,
            "hard_negative_loss": hard_loss,
            "hard_negative_selected": hard_selected.sum().detach(),
            "hard_negative_available": hard_available.sum().detach(),
            "valid_voxels": valid.sum().detach(),
            "rainy_voxels": rainy.sum().detach(),
        }


def _gaussian_kernel_2d(window_size: int, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    kernel = torch.outer(g, g)
    return kernel.view(1, 1, window_size, window_size)


class V5PrecipitationLoss(nn.Module):
    """Streamlined 4-term V5 loss:
    1. Occurrence (Focal BCE + Multi-scale Soft CSI)
    2. Regression (Asymmetric intensity-weighted Huber + tiny dry-drift guard)
    3. Structure (Masked Multi-Scale SSIM in normalized log1p space with saturated soft gate)
    4. Heavy Rain (Exceedance BCE + Fixed global-ratio neighborhood Strong FSS)
    """

    def __init__(
        self,
        statistics: dict[str, Any],
        rain_threshold: float = 0.1,
        focal_gamma: float = 2.0,
        positive_weight_cap: float = 6.0,
        occ_weight: float = 1.0,
        focal_share: float = 0.70,
        reg_weight: float = 1.0,
        huber_beta: float = 0.50,
        asym_boost: float = 0.60,
        asym_threshold_mm_h: float = 2.0,
        dry_drift_weight: float = 0.02,
        power_cap: float = 2.0,
        ssim_weight: float = 0.45,
        ssim_max_mm_h: float = 50.0,
        ssim_window: int = 7,
        strong_weight: float = 0.30,
        strong_fss_share: float = 1.0 / 3.0,
        exceedance_thresholds: tuple[float, ...] = (2.0, 5.0, 10.0),
        exceedance_threshold_weights: tuple[float, ...] = (0.40, 0.35, 0.25),
        exceedance_positive_weighting: bool = True,
        exceedance_positive_weight_cap: float = 15.0,
        lead_weights: tuple[float, ...] = (0.85, 1.0, 1.15),
        zone_loss_weights: tuple[float, ...] = (1.0, 0.7, 0.05),
        flow_tv_weight: float = 0.0,
        flow_mag_weight: float = 0.0,
        flow_norm_scale: float | tuple[float, ...] = 16.0,
        freq_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.transform = StrongRainTargetTransform(statistics, enabled=True)
        self.targets = self.transform.targets
        valid_count = torch.as_tensor(statistics["valid_count"], dtype=torch.float32).reshape(-1)
        rain_count = torch.as_tensor(statistics["rain_count"], dtype=torch.float32).reshape(-1)
        if valid_count.numel() != self.targets or len(lead_weights) == 0 or self.targets % len(lead_weights):
            raise ValueError("statistics / lead weights do not match output targets")

        self.register_buffer(
            "positive_weight",
            torch.sqrt((valid_count - rain_count).clamp_min(1) / rain_count.clamp_min(1)).clamp(1, positive_weight_cap),
        )
        self.register_buffer("supported", rain_count >= 100)
        self.register_buffer("edges", torch.as_tensor(statistics["intensity_edges_mm_h"], dtype=torch.float32))
        self.register_buffer(
            "group_weight",
            torch.as_tensor(statistics["group_weight"], dtype=torch.float32).reshape(self.targets, -1),
        )
        self.register_buffer("exceedance_thresholds", torch.as_tensor(exceedance_thresholds, dtype=torch.float32))
        pos_counts = threshold_positive_counts(statistics, exceedance_thresholds)
        self.register_buffer("strong_supported", torch.as_tensor(pos_counts > 0, dtype=torch.bool).reshape(self.targets, 3))
        positive = torch.as_tensor(pos_counts, dtype=torch.float32).reshape(self.targets, 3)
        exceed_weight = torch.sqrt((valid_count[:, None] - positive).clamp_min(1) / positive.clamp_min(1))
        self.register_buffer(
            "exceed_pos_weight",
            exceed_weight.clamp(1, exceedance_positive_weight_cap)
            if exceedance_positive_weighting else torch.ones_like(exceed_weight),
        )
        self.register_buffer("zone_loss_weights", torch.as_tensor(zone_loss_weights, dtype=torch.float32))
        weights = torch.as_tensor(lead_weights, dtype=torch.float32)
        self.register_buffer(
            "channel_weight", (weights / weights.mean()).repeat_interleave(self.targets // len(weights))
        )
        threshold_weights = torch.as_tensor(exceedance_threshold_weights, dtype=torch.float32)
        self.register_buffer("exceedance_weight_by_threshold", threshold_weights / threshold_weights.sum())
        self.register_buffer("ssim_kernel", _gaussian_kernel_2d(int(ssim_window), sigma=1.5))

        self.rain_threshold = float(rain_threshold)
        self.focal_gamma = float(focal_gamma)
        self.occ_weight = float(occ_weight)
        self.focal_share = float(focal_share)
        self.reg_weight = float(reg_weight)
        self.huber_beta = float(huber_beta)
        self.asym_boost = float(asym_boost)
        self.asym_threshold_mm_h = float(asym_threshold_mm_h)
        self.dry_drift_weight = float(dry_drift_weight)
        self.power_cap = float(power_cap)
        self.ssim_weight = float(ssim_weight)
        self.ssim_log_scale = float(math.log1p(ssim_max_mm_h))
        self.ssim_window = int(ssim_window)
        self.strong_weight = float(strong_weight)
        self.strong_fss_share = float(strong_fss_share)
        self.freq_weight = float(freq_weight)
        self.flow_tv_weight = float(flow_tv_weight)
        self.flow_mag_weight = float(flow_mag_weight)
        if isinstance(flow_norm_scale, (tuple, list)):
            scale_tensor = torch.as_tensor(flow_norm_scale, dtype=torch.float32).clamp_min(1e-6).view(1, -1, 1, 1, 1)
        else:
            scale_tensor = torch.tensor([float(flow_norm_scale)], dtype=torch.float32).clamp_min(1e-6).view(1, 1, 1, 1, 1)
        self.register_buffer("flow_norm_scale", scale_tensor)
        # Keep attribute for trainer compatibility when hard-negative ramp is inspected
        self.hard_negative_weight = 0.0

    def _flat(self, value: torch.Tensor) -> torch.Tensor:
        return value.float().reshape(value.shape[0], self.targets, *value.shape[-2:])

    def _mean(self, value: torch.Tensor, mask: torch.Tensor, spatial_weight: torch.Tensor | None = None) -> torch.Tensor:
        weight = mask.float() * self.channel_weight.view(1, -1, 1, 1)
        total = weight.sum((0, 2, 3))
        if spatial_weight is not None:
            weight = weight * spatial_weight
        terms = (value * weight).sum((0, 2, 3)) / total.clamp_min(1)
        active = total > 0
        channel = self.channel_weight * active
        return (terms * channel).sum() / channel.sum().clamp_min(1)

    def _channel_mean(self, value: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        weight = self.channel_weight * active.float()
        return (value * weight).sum() / weight.sum().clamp_min(1)

    @staticmethod
    def _pool(value: torch.Tensor, valid: torch.Tensor, scale: int) -> tuple[torch.Tensor, torch.Tensor]:
        if scale == 1:
            return value, valid
        fraction = F.avg_pool2d(valid.float(), scale, stride=scale)
        pooled = F.avg_pool2d(value * valid.float(), scale, stride=scale) / fraction.clamp_min(1e-6)
        return pooled, fraction >= 0.5

    def _soft_csi(
        self,
        probability: torch.Tensor,
        truth: torch.Tensor,
        valid: torch.Tensor,
        spatial_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        terms = []
        for scale, weight in ((1, 0.60), (2, 0.25), (4, 0.15)):
            if min(probability.shape[-2:]) < scale:
                continue
            prediction, mask = self._pool(probability, valid, scale)
            observed, _ = self._pool(truth.float(), valid, scale)
            maskf = mask.float()
            attenuation = 1.0
            if spatial_weight is not None:
                pooled_weight, _ = self._pool(spatial_weight.expand_as(probability), valid, scale)
                weighted_mask = maskf * pooled_weight
                attenuation = weighted_mask.sum((0, 2, 3)) / maskf.sum((0, 2, 3)).clamp_min(1)
                maskf = weighted_mask
            intersection = (prediction * observed * maskf).sum((0, 2, 3))
            union = ((prediction + observed - prediction * observed) * maskf).sum((0, 2, 3))
            active = mask.any((0, 2, 3)) & self.supported
            terms.append(weight * self._channel_mean((1.0 - (intersection + 1.0) / (union + 1.0)) * attenuation, active))
        return torch.stack(terms).sum() if terms else probability.sum() * 0

    def _global_fss(
        self,
        probability: torch.Tensor,
        truth: torch.Tensor,
        valid: torch.Tensor,
        active_channels: torch.Tensor,
        spatial_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """True global-ratio Fractions Skill Score loss (sum-of-errors / sum-of-references)."""
        terms = []
        for window in (3, 5):
            if min(probability.shape[-2:]) < window:
                continue
            pad = window // 2
            fraction = F.avg_pool2d(valid.float(), window, stride=1, padding=pad)
            mask = fraction >= 0.5
            maskf = mask.float()
            prediction = F.avg_pool2d(probability * valid.float(), window, stride=1, padding=pad) / fraction.clamp_min(1e-6)
            observed = F.avg_pool2d(truth.float() * valid.float(), window, stride=1, padding=pad) / fraction.clamp_min(1e-6)
            attenuation = 1.0
            if spatial_weight is not None:
                sw = F.avg_pool2d(spatial_weight.expand_as(probability) * valid.float(), window, stride=1, padding=pad) / fraction.clamp_min(1e-6)
                weighted_mask = maskf * sw
                attenuation = weighted_mask.sum((0, 2, 3)) / maskf.sum((0, 2, 3)).clamp_min(1)
                maskf = weighted_mask
            err_sum = ((prediction - observed).square() * maskf).sum((0, 2, 3))
            ref_sum = ((prediction.square() + observed.square()) * maskf).sum((0, 2, 3))
            active = mask.any((0, 2, 3)) & active_channels & (ref_sum > 1e-6)
            terms.append(self._channel_mean((err_sum / ref_sum.clamp_min(1e-4)) * attenuation, active))
        return torch.stack(terms).mean() if terms else probability.sum() * 0

    def _masked_ssim_single(
        self,
        pred: torch.Tensor,
        truth: torch.Tensor,
        valid: torch.Tensor,
        spatial_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, channels, height, width = pred.shape
        k = min(self.ssim_window, height, width)
        if k % 2 == 0:
            k = max(1, k - 1)
        if k == self.ssim_window:
            kernel = self.ssim_kernel.to(device=pred.device, dtype=pred.dtype)
        else:
            kernel = _gaussian_kernel_2d(k, sigma=max(0.5, k / 4.0)).to(device=pred.device, dtype=pred.dtype)
        pad = k // 2

        n = batch * channels
        x = pred.reshape(n, 1, height, width)
        y = truth.reshape(n, 1, height, width)
        m = valid.float().reshape(n, 1, height, width)

        w_sum = F.conv2d(m, kernel, padding=pad)
        valid_win = (w_sum >= 0.5).reshape(batch, channels, height, width)
        denom = w_sum.clamp_min(1e-6)

        xm = x * m
        ym = y * m
        mu_x = F.conv2d(xm, kernel, padding=pad) / denom
        mu_y = F.conv2d(ym, kernel, padding=pad) / denom
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = (F.conv2d(xm * x, kernel, padding=pad) / denom - mu_x2).clamp_min(0.0)
        sigma_y2 = (F.conv2d(ym * y, kernel, padding=pad) / denom - mu_y2).clamp_min(0.0)
        sigma_xy = F.conv2d(xm * y, kernel, padding=pad) / denom - mu_xy

        c1 = 1e-4
        c2 = 9e-4
        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)).clamp_min(1e-12)
        ssim_map = (numerator / denominator).clamp(-1.0, 1.0)
        dissim = ((1.0 - ssim_map) * 0.5).reshape(batch, channels, height, width)
        return self._mean(dissim, valid_win, spatial_weight)

    def _masked_ms_ssim(
        self,
        probability: torch.Tensor,
        amount_log: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        spatial_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Saturated soft gate: zero in dry area (p <= 0.25), exact 1.0 in core rain (p >= 0.60)
        soft_gate = ((probability - 0.25) / 0.35).clamp(0.0, 1.0)
        x_norm = soft_gate * (amount_log.clamp_min(0.0) / self.ssim_log_scale).clamp(0.0, 1.0)
        y_norm = (torch.log1p(target) / self.ssim_log_scale).clamp(0.0, 1.0)

        loss_s1 = self._masked_ssim_single(x_norm, y_norm, valid, spatial_weight)
        if min(x_norm.shape[-2:]) >= 16:
            x_s2, valid_s2 = self._pool(x_norm, valid, 2)
            y_s2, _ = self._pool(y_norm, valid, 2)
            sw_s2 = None
            if spatial_weight is not None:
                sw_s2, _ = self._pool(spatial_weight.expand_as(x_norm), valid, 2)
            loss_s2 = self._masked_ssim_single(x_s2, y_s2, valid_s2, sw_s2)
            return 0.65 * loss_s1 + 0.35 * loss_s2
        return loss_s1

    def _regression_weights(self, target: torch.Tensor, rainy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups = torch.bucketize(target.contiguous(), self.edges[1:-1], right=True).clamp(0, self.group_weight.shape[1] - 1)
        lookup = self.group_weight.view(1, self.targets, -1, 1, 1).expand(target.shape[0], -1, -1, *target.shape[-2:])
        weight = torch.gather(lookup, 2, groups.unsqueeze(2)).squeeze(2)
        active = rainy & self.supported.view(1, -1, 1, 1)
        weight = weight * (1.0 + (target / self.transform.q90.view(1, -1, 1, 1)).square()).clamp_max(self.power_cap)
        return torch.where(active, weight.clamp(0.1, 10.0), torch.zeros_like(weight)), active

    def _flow_regularization(
        self,
        predicted_flow: torch.Tensor | None,
        has_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if predicted_flow is None or (self.flow_tv_weight <= 0.0 and self.flow_mag_weight <= 0.0):
            zero = has_valid.new_zeros((), dtype=torch.float32)
            return zero, zero
        flow = predicted_flow.float()
        if flow.ndim == 5:
            scale = self.flow_norm_scale.to(device=flow.device, dtype=flow.dtype)
            if scale.shape[1] not in (1, flow.shape[1]):
                scale = scale.mean(dim=1, keepdim=True)
        else:
            scale = self.flow_norm_scale.mean().to(device=flow.device, dtype=flow.dtype)
        flow_norm = flow / scale
        dx = (
            (flow_norm[..., :, 1:] - flow_norm[..., :, :-1]).abs().mean()
            if flow_norm.shape[-1] > 1 else flow_norm.sum() * 0
        )
        dy = (
            (flow_norm[..., 1:, :] - flow_norm[..., :-1, :]).abs().mean()
            if flow_norm.shape[-2] > 1 else flow_norm.sum() * 0
        )
        tv = dx + dy
        mag = flow_norm.square().mean()
        gate = has_valid.to(flow_norm.dtype)
        return tv * gate, mag * gate

    def forward(self, outputs: dict[str, torch.Tensor], target: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self._flat(outputs["occurrence_logits"])
        normalized = self._flat(outputs["amount_normalized"])
        amount_log = self._flat(outputs["amount_log"])
        target = self._flat(target).clamp(0.0, 300.0)
        valid = self._flat(valid).bool()
        rainy = valid & (target >= self.rain_threshold)
        probability = logits.sigmoid()

        spatial_weight = None
        if not torch.all(self.zone_loss_weights == 1):
            if "coverage_zone" not in outputs:
                raise ValueError("Zone-aware loss requires outputs['coverage_zone']")
            zone = outputs["coverage_zone"].long()
            spatial_weight = self.zone_loss_weights[zone].unsqueeze(1)

        # 1. Occurrence loss: Focal BCE + Multi-scale Soft CSI
        bce = F.binary_cross_entropy_with_logits(
            logits, rainy.float(), pos_weight=self.positive_weight.view(1, -1, 1, 1), reduction="none"
        )
        focal = (1.0 - torch.where(rainy, probability, 1.0 - probability)).pow(self.focal_gamma) * bce
        focal_loss = self._mean(focal, valid, spatial_weight)
        csi_loss = self._soft_csi(probability, rainy, valid, spatial_weight)
        occ_loss = self.focal_share * focal_loss + (1.0 - self.focal_share) * csi_loss

        # 2. Asymmetric intensity regression loss + tiny dry-drift guard
        target_normalized = self._flat(self.transform.normalize_layer(target.reshape_as(outputs["amount_log"])))
        regression = F.smooth_l1_loss(normalized, target_normalized, beta=self.huber_beta, reduction="none")
        weight, rain_mask = self._regression_weights(target, rainy)
        under = (normalized < target_normalized) & (target >= self.asym_threshold_mm_h)
        asym = torch.where(under, torch.full_like(regression, 1.0 + self.asym_boost), torch.ones_like(regression))
        rain_amount = self._mean(regression * weight * asym, rain_mask, spatial_weight)
        dry_drift = self._mean(probability.detach() * amount_log.clamp_min(0).square(), valid & ~rainy, spatial_weight)
        reg_loss = rain_amount + self.dry_drift_weight * dry_drift

        # 3. Masked Multi-Scale SSIM loss (structural morphology + CC + dry cleanliness)
        ssim_loss = (
            self._masked_ms_ssim(probability, amount_log, target, valid, spatial_weight)
            if self.ssim_weight > 0 else logits.sum() * 0
        )

        # 4. Strong rain loss: Exceedance BCE + Fixed global-ratio neighborhood Strong FSS
        exceed_logits = outputs["intensity_exceedance_logits"].float().reshape(
            target.shape[0], self.targets, 3, *target.shape[-2:]
        )
        exceed_truth = target.unsqueeze(2) >= self.exceedance_thresholds.view(1, 1, 3, 1, 1)
        exceed_mask = valid.unsqueeze(2) & self.strong_supported.view(1, self.targets, 3, 1, 1)
        exceed_bce_raw = F.binary_cross_entropy_with_logits(
            exceed_logits, exceed_truth.float(), reduction="none",
            pos_weight=self.exceed_pos_weight.view(1, self.targets, 3, 1, 1),
        )
        exceed_bce = sum(
            self.exceedance_weight_by_threshold[i]
            * self._mean(exceed_bce_raw[:, :, i], exceed_mask[:, :, i], spatial_weight)
            for i in range(3)
        )
        exceed_probs = exceed_logits.sigmoid()
        strong_fss_terms = [
            self._global_fss(
                exceed_probs[:, :, i], exceed_truth[:, :, i], valid, self.strong_supported[:, i], spatial_weight
            )
            for i in range(2)
        ]
        strong_fss = torch.stack(strong_fss_terms).mean()
        strong_loss = (1.0 - self.strong_fss_share) * exceed_bce + self.strong_fss_share * strong_fss

        # 5. Optional optical-flow spatial smoothness (TV) and magnitude regularization
        flow_tv, flow_mag = self._flow_regularization(outputs.get("predicted_flow"), valid.any())
        flow_reg = self.flow_tv_weight * flow_tv + self.flow_mag_weight * flow_mag

        total = (
            self.occ_weight * occ_loss
            + self.reg_weight * reg_loss
            + self.ssim_weight * ssim_loss
            + self.strong_weight * strong_loss
            + flow_reg
        )
        metrics = {}
        if self.freq_weight > 0:
            pred_amp = torch.fft.rfft2(amount_log * valid, norm="ortho").abs()
            target_amp = torch.fft.rfft2(target.log1p() * valid, norm="ortho").abs()
            spectral_error = F.smooth_l1_loss(pred_amp.log1p(), target_amp.log1p(), beta=0.25, reduction="none")
            freq_loss = (spectral_error.mean((0, 2, 3)) * self.channel_weight).mean()
            total = total + self.freq_weight * freq_loss
            metrics["freq_loss"] = freq_loss.detach()
        return {
            **metrics,
            "loss": total,
            "occurrence_loss": occ_loss,
            "amount_loss": reg_loss,
            "ssim_loss": ssim_loss,
            "strong_loss": strong_loss,
            "flow_tv_loss": flow_tv,
            "flow_mag_loss": flow_mag,
            "flow_reg_loss": flow_reg,
            "focal_loss": focal_loss,
            "soft_csi_loss": csi_loss,
            "rain_amount_loss": rain_amount,
            "dry_amount_loss": dry_drift,
            "exceedance_loss": exceed_bce,
            "strong_fss_loss": strong_fss,
            "valid_voxels": valid.sum().detach(),
            "rainy_voxels": rainy.sum().detach(),
        }


def build_loss(
    statistics: dict[str, Any],
    config: Any,
    model_config: Any = None,
) -> nn.Module:
    """Use identical configured losses in training and CPU preflight."""
    if getattr(config, "loss_version", "v4") == "v5":
        thresholds = tuple(
            getattr(model_config, "exceedance_thresholds_mm_h", (2.0, 5.0, 10.0))
            if model_config is not None else (2.0, 5.0, 10.0)
        )
        flow_caps = (
            getattr(model_config, "simvpv2_flow_max_displacement_by_lead", None)
            if model_config is not None else None
        )
        flow_scale: float | tuple[float, ...] = (
            tuple(float(v) for v in flow_caps)
            if flow_caps is not None
            else float(getattr(model_config, "simvpv2_flow_max_displacement", 16.0))
            if model_config is not None else 16.0
        )
        return V5PrecipitationLoss(
            statistics,
            rain_threshold=config.rain_threshold_mm_h,
            focal_gamma=config.focal_gamma,
            positive_weight_cap=config.positive_weight_cap,
            occ_weight=config.v5_occ_weight,
            focal_share=config.v5_focal_share,
            reg_weight=config.v5_reg_weight,
            huber_beta=config.v5_reg_huber_beta,
            asym_boost=config.v5_reg_asym_boost,
            asym_threshold_mm_h=config.v5_reg_asym_threshold_mm_h,
            dry_drift_weight=config.v5_reg_dry_drift_weight,
            ssim_weight=config.v5_ssim_weight,
            ssim_max_mm_h=config.v5_ssim_max_mm_h,
            ssim_window=config.v5_ssim_window,
            strong_weight=config.v5_strong_weight,
            strong_fss_share=config.v5_strong_fss_share,
            exceedance_thresholds=thresholds,
            exceedance_threshold_weights=tuple(config.exceedance_threshold_weights),
            exceedance_positive_weighting=config.exceedance_positive_weighting,
            exceedance_positive_weight_cap=config.exceedance_positive_weight_cap,
            lead_weights=tuple(config.lead_weights),
            zone_loss_weights=tuple(config.zone_loss_weights),
            freq_weight=float(getattr(config, "v5_freq_weight", 0.0)),
            flow_tv_weight=float(getattr(config, "v5_flow_tv_weight", 0.0)),
            flow_mag_weight=float(getattr(config, "v5_flow_mag_weight", 0.0)),
            flow_norm_scale=flow_scale,
        )
    return ThreeHourStrongRainLoss(
        statistics, rain_threshold=config.rain_threshold_mm_h,
        focal_gamma=config.focal_gamma, positive_weight_cap=config.positive_weight_cap,
        focal_weight=config.focal_weight, soft_csi_weight=config.soft_csi_weight,
        rain_amount_weight=config.rain_amount_weight, dry_amount_weight=config.dry_amount_weight,
        neighborhood_fss_weight=config.neighborhood_fss_weight,
        calibration_bce_weight=config.calibration_bce_weight,
        exceedance_weight=config.exceedance_weight,
        exceedance_threshold_weights=tuple(config.exceedance_threshold_weights),
        lead_weights=tuple(config.lead_weights), hard_negative_fraction=config.hard_negative_fraction,
        hard_negative_weight=0.0, zone_loss_weights=tuple(config.zone_loss_weights),
        expected_amount_weight=config.expected_amount_weight,
        dry_probability_weighted=config.dry_probability_weighted,
        exceedance_positive_weighting=config.exceedance_positive_weighting,
        exceedance_positive_weight_cap=config.exceedance_positive_weight_cap,
    )
