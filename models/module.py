"""Core modules for PACR-Net.

PACR-Net = Presence-Aware Counterfactual Relation Network for cross-domain
few-shot medical image segmentation.

Performance-recovery revision
-----------------------------
The paper idea remains unchanged:
  A) support-conditioned target-presence reasoning + presence calibration;
  B) lightweight counterfactual episodic consistency during training only.

This revision makes the segmentation path deliberately *presence-safe*:
  * dense matching operates in the original ResNet-50 feature space instead of
    compressing the backbone features before matching;
  * raw, instance-centred and locally smoothed correspondences are fused;
  * presence calibration is one-sided: confident/ordinary positive episodes
    are never penalised merely because p(present) < 1;
  * pseudo-absent episodes are used to train the presence branch without
    forcing the main localisation representation to fit synthetic negatives.

Only PyTorch is required.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


_EPS = 1e-6


def _group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(max_groups, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


def masked_average(feature: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked average pooling for feature=(B,C,H,W), mask=(B,1,H,W)."""
    numerator = (feature * mask).sum(dim=(-2, -1))
    denominator = mask.sum(dim=(-2, -1)).clamp_min(_EPS)
    return numerator / denominator


def image_edge_map(image: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
    """Sobel edge magnitude normalized independently for every image."""
    if image.shape[1] > 1:
        image = image.mean(dim=1, keepdim=True)
    image = F.interpolate(image, size=out_size, mode="bilinear", align_corners=False)

    sobel_x = image.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3)
    sobel_y = image.new_tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
    ).view(1, 1, 3, 3)

    gx = F.conv2d(image, sobel_x, padding=1)
    gy = F.conv2d(image, sobel_y, padding=1)
    edge = torch.sqrt(gx.square() + gy.square() + _EPS)
    maximum = edge.flatten(1).amax(dim=1).view(-1, 1, 1, 1).clamp_min(_EPS)
    return (edge / maximum).clamp(0.0, 1.0)


class EpisodicStyleIntervention(nn.Module):
    """Independent feature-statistic interventions for support and query.

    This is the lightweight B component.  It is used only during training.
    Support and query receive independent feature styles while anatomy remains
    unchanged.  The consistency loss is intentionally small and delayed by the
    training script, so it improves robustness without dominating localisation.
    """

    def __init__(self, strength: float = 0.20) -> None:
        super().__init__()
        self.strength = float(strength)

    def _intervene(self, feature: torch.Tensor) -> torch.Tensor:
        mean = feature.mean(dim=(-2, -1), keepdim=True)
        std = torch.sqrt(
            feature.var(dim=(-2, -1), keepdim=True, unbiased=False) + 1e-5
        )
        normalized = (feature - mean) / std

        mean_noise = torch.randn_like(mean) * self.strength
        log_scale_noise = torch.randn_like(std) * self.strength
        target_mean = mean.detach() + mean_noise * std.detach()
        target_std = std.detach() * torch.exp(log_scale_noise.clamp(-0.6, 0.6))
        return normalized * target_std + target_mean

    def forward(
        self,
        support_feature: torch.Tensor,
        query_feature: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._intervene(support_feature), self._intervene(query_feature)


class PrototypeRelationMatcher(nn.Module):
    """Strong but conventional dense support-query localisation path.

    The previous revision first projected 256-D ResNet features to 128-D and
    then matched them.  In a low-data episodic setting that projection can
    discard useful pretrained directions.  Here matching is performed in the
    original backbone space.  A zero-initialised residual adapter is available,
    so the module starts as an exact identity and can learn only if useful.

    Three complementary similarities are fused:
      raw cosine       : retains discriminative source/backbone information;
      centred cosine   : suppresses image-specific channel bias;
      smoothed cosine  : reduces local CT/MR texture noise.

    Local top-k correspondence is then combined with global FG/BG prototypes.
    This branch is intentionally treated as a performance backbone; the paper's
    principal novelty remains target-presence reasoning.
    """

    def __init__(
        self,
        feat_dim: int = 256,
        relation_dim: int = 256,  # retained for config/checkpoint compatibility
        topk: int = 8,
        mask_threshold: float = 0.35,
        adapter_strength: float = 0.15,
    ) -> None:
        super().__init__()
        del relation_dim
        self.feat_dim = int(feat_dim)
        self.topk = int(topk)
        self.mask_threshold = float(mask_threshold)
        self.adapter_strength = float(adapter_strength)

        self.adapter = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, 1, bias=False),
            _group_norm(feat_dim),
            nn.GELU(),
            nn.Conv2d(feat_dim, feat_dim, 1, bias=False),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        self.adapter_gate_raw = nn.Parameter(torch.tensor(-1.5))

        # raw / centred / locally smoothed cosine similarity
        self.similarity_logits = nn.Parameter(
            torch.log(torch.tensor([0.45, 0.35, 0.20], dtype=torch.float32))
        )
        # local correspondence / global prototype evidence
        self.evidence_logits = nn.Parameter(
            torch.log(torch.tensor([0.72, 0.28], dtype=torch.float32))
        )
        # top-k mean / strongest point; a small peak term helps tiny organs.
        self.local_pool_logits = nn.Parameter(
            torch.log(torch.tensor([0.85, 0.15], dtype=torch.float32))
        )
        self.temperature_raw = nn.Parameter(torch.tensor(-0.69))

    def _adapt(self, feature: torch.Tensor) -> torch.Tensor:
        gate = self.adapter_strength * torch.sigmoid(self.adapter_gate_raw)
        return feature + gate * self.adapter(feature)

    @staticmethod
    def _flatten_normalized(feature: torch.Tensor) -> torch.Tensor:
        return F.normalize(feature, dim=1, eps=1e-6).flatten(2).transpose(1, 2)

    @staticmethod
    def _masked_global_prototype(
        support_feature: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        numerator = (support_feature * mask).sum(dim=(0, 2, 3))
        denominator = mask.sum().clamp_min(_EPS)
        return F.normalize(numerator / denominator, dim=0, eps=1e-6)

    def _valid_mask(self, mask: torch.Tensor) -> torch.Tensor:
        flat = mask.reshape(-1)
        valid = flat > self.mask_threshold
        if valid.sum() == 0:
            valid = flat > 0.05
        if valid.sum() == 0:
            valid = torch.ones_like(flat, dtype=torch.bool)
        return valid

    def _topk_score(
        self,
        similarity: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        selected = similarity[:, :, valid]
        k = max(1, min(self.topk, selected.shape[-1]))
        values = selected.topk(k=k, dim=-1).values
        pool_weights = F.softmax(self.local_pool_logits, dim=0)
        return pool_weights[0] * values.mean(dim=-1) + pool_weights[1] * values[..., 0]

    def forward(
        self,
        support_feature: torch.Tensor,
        foreground_mask: torch.Tensor,
        background_mask: torch.Tensor,
        query_feature: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if query_feature.shape[0] != 1:
            raise ValueError("PACR-Net expects episodic query batch size one")

        support = self._adapt(support_feature)
        query = self._adapt(query_feature)
        shots, channels, height, width = support.shape

        # 1) Raw cosine correspondence.
        support_raw = self._flatten_normalized(support).reshape(
            1, shots * height * width, channels
        )
        query_raw = self._flatten_normalized(query)
        sim_raw = torch.bmm(query_raw, support_raw.transpose(1, 2))

        # 2) Per-image centring removes a large part of modality-dependent bias.
        support_centered_map = support - support.mean(dim=(-2, -1), keepdim=True)
        query_centered_map = query - query.mean(dim=(-2, -1), keepdim=True)
        support_centered = self._flatten_normalized(support_centered_map).reshape(
            1, shots * height * width, channels
        )
        query_centered = self._flatten_normalized(query_centered_map)
        sim_centered = torch.bmm(query_centered, support_centered.transpose(1, 2))

        # 3) Local smoothing is weak enough to retain boundaries at 32x32 while
        #    suppressing isolated modality-specific texture fluctuations.
        support_smooth_map = F.avg_pool2d(support, 3, stride=1, padding=1)
        query_smooth_map = F.avg_pool2d(query, 3, stride=1, padding=1)
        support_smooth = self._flatten_normalized(support_smooth_map).reshape(
            1, shots * height * width, channels
        )
        query_smooth = self._flatten_normalized(query_smooth_map)
        sim_smooth = torch.bmm(query_smooth, support_smooth.transpose(1, 2))

        similarity_weights = F.softmax(self.similarity_logits, dim=0)
        similarity = (
            similarity_weights[0] * sim_raw
            + similarity_weights[1] * sim_centered
            + similarity_weights[2] * sim_smooth
        )

        foreground_valid = self._valid_mask(foreground_mask)
        background_valid = self._valid_mask(background_mask)
        local_fg = self._topk_score(similarity, foreground_valid)
        local_bg = self._topk_score(similarity, background_valid)
        local_margin = local_fg - local_bg

        fg_proto = self._masked_global_prototype(support, foreground_mask)
        bg_proto = self._masked_global_prototype(support, background_mask)
        query_norm = F.normalize(query, dim=1, eps=1e-6)
        global_fg = (query_norm * fg_proto.view(1, channels, 1, 1)).sum(
            dim=1, keepdim=True
        )
        global_bg = (query_norm * bg_proto.view(1, channels, 1, 1)).sum(
            dim=1, keepdim=True
        )
        global_margin_map = global_fg - global_bg
        global_margin = global_margin_map.flatten(1)

        evidence_weights = F.softmax(self.evidence_logits, dim=0)
        temperature = 5.0 + 15.0 * torch.sigmoid(self.temperature_raw)
        relation_flat = temperature * (
            evidence_weights[0] * local_margin
            + evidence_weights[1] * global_margin
        )
        relation_logit = relation_flat.view(1, 1, height, width).clamp(-12.0, 12.0)

        return relation_logit, {
            "projected_support": support,
            "projected_query": query,
            "foreground_prototype": fg_proto,
            "background_prototype": bg_proto,
            "local_margin": local_margin.view(1, 1, height, width),
            "global_margin": global_margin_map,
            "mix_weights": evidence_weights,
            "style_weights": similarity_weights,
            "local_pool_weights": F.softmax(self.local_pool_logits, dim=0),
            "temperature": temperature,
        }


class SupportConditionedPresenceEstimator(nn.Module):
    """Predict whether the support target is present in the query.

    Presence is inferred from *support-conditioned relation evidence* rather
    than from query appearance alone.  Strong evidence, spatial coverage and
    local coherence are combined, which helps distinguish a tiny real target
    from one or two isolated false-positive peaks.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        top_fraction: float = 0.02,
        positive_bias: float = 2.0,
    ) -> None:
        super().__init__()
        self.top_fraction = float(top_fraction)
        encoded_dim = max(hidden_dim // 2, 16)
        self.evidence_encoder = nn.Sequential(
            nn.Conv2d(1, encoded_dim, 3, padding=1, bias=False),
            _group_norm(encoded_dim),
            nn.GELU(),
            nn.Conv2d(encoded_dim, encoded_dim, 3, padding=1, bias=False),
            _group_norm(encoded_dim),
            nn.GELU(),
        )
        # 8 explicit evidence statistics + learned global relation descriptor.
        self.classifier = nn.Sequential(
            nn.Linear(8 + encoded_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.classifier[-1].weight)
        nn.init.constant_(self.classifier[-1].bias, float(positive_bias))

    def forward(
        self,
        relation_logit: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        flat = relation_logit.flatten(1)
        count = flat.shape[1]
        k = max(1, min(count, int(round(count * self.top_fraction))))
        top = flat.topk(k=k, dim=1).values.mean(dim=1, keepdim=True)
        maximum = flat.amax(dim=1, keepdim=True)
        mean = flat.mean(dim=1, keepdim=True)
        std = flat.std(dim=1, keepdim=True, unbiased=False)

        probability = torch.sigmoid(relation_logit)
        coverage = probability.mean(dim=(-2, -1))
        confident_coverage = torch.sigmoid((relation_logit - 1.0) / 0.5).mean(
            dim=(-2, -1)
        )
        positive_mean = (
            relation_logit * probability
        ).sum(dim=(-2, -1)) / probability.sum(dim=(-2, -1)).clamp_min(_EPS)
        smooth_probability = F.avg_pool2d(probability, 3, stride=1, padding=1)
        coherence = (
            (probability * smooth_probability).mean(dim=(-2, -1))
            / coverage.clamp_min(_EPS)
        )

        encoded = self.evidence_encoder(relation_logit)
        encoded_global = F.adaptive_avg_pool2d(encoded, 1).flatten(1)

        explicit = torch.cat(
            (
                top,
                maximum,
                mean,
                std,
                coverage,
                confident_coverage,
                positive_mean,
                coherence,
            ),
            dim=1,
        )
        explicit = torch.nan_to_num(explicit, nan=0.0, posinf=12.0, neginf=-12.0)
        explicit = torch.cat(
            (explicit[:, :4].clamp(-12.0, 12.0), explicit[:, 4:]), dim=1
        )
        features = torch.cat((explicit, encoded_global), dim=1)
        presence_logit = self.classifier(features).squeeze(1).clamp(-12.0, 12.0)
        return presence_logit, {
            "top_evidence": top,
            "max_evidence": maximum,
            "mean_evidence": mean,
            "evidence_std": std,
            "coverage": coverage,
            "confident_coverage": confident_coverage,
            "positive_mean": positive_mean,
            "coherence": coherence,
        }


class PresenceCalibrator(nn.Module):
    """One-sided presence calibration.

    The old rule added ``alpha * log(p_present)`` to every foreground logit.
    Because log(p) is negative for every p<1, even a correctly recognised
    positive query was always suppressed.  This revision uses a dead-zone:

        suppression = -alpha * ReLU(logit(tau) - presence_logit)

    Therefore p_present >= tau leaves the segmentation *exactly unchanged*.
    Only explicit absent evidence activates suppression.
    """

    def __init__(
        self,
        initial_scale: float = 1.5,
        neutral_threshold: float = 0.45,
        max_suppression: float = 6.0,
    ) -> None:
        super().__init__()
        # alpha = 0.25 + 2.75 * sigmoid(raw), bounded for training stability.
        ratio = (float(initial_scale) - 0.25) / 2.75
        ratio = min(max(ratio, 1e-4), 1.0 - 1e-4)
        raw = math.log(ratio / (1.0 - ratio))
        self.scale_raw = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        tau = min(max(float(neutral_threshold), 1e-4), 1.0 - 1e-4)
        self.neutral_logit = float(math.log(tau / (1.0 - tau)))
        self.max_suppression = float(max_suppression)

    def forward(
        self,
        segmentation_logit: torch.Tensor,
        presence_logit: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        presence_probability = torch.sigmoid(presence_logit).view(-1, 1, 1, 1)
        scale = 0.25 + 2.75 * torch.sigmoid(self.scale_raw)
        deficit = F.relu(self.neutral_logit - presence_logit).view(-1, 1, 1, 1)
        suppression = -(scale * deficit).clamp(max=self.max_suppression)
        calibrated = (segmentation_logit + suppression).clamp(-15.0, 15.0)
        return calibrated, presence_probability, scale


class TargetEvidenceEraser(nn.Module):
    """Create a feature-level pseudo target-absent query during training.

    The erased foreground is inpainted from *local background statistics* rather
    than replaced with random Gaussian noise.  This produces a less trivial
    negative for the presence head.  In PACR-Net's main model this synthetic
    branch is detached from the localisation backbone/matcher.
    """

    def __init__(self, dilation_kernel: int = 3) -> None:
        super().__init__()
        self.dilation_kernel = int(dilation_kernel)

    @staticmethod
    def _normalized_local_fill(
        feature: torch.Tensor,
        background: torch.Tensor,
        kernel_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        area = float(kernel_size * kernel_size)
        weighted_sum = F.avg_pool2d(
            feature * background,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
        ) * area
        weight_sum = F.avg_pool2d(
            background,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
        ) * area
        fill = weighted_sum / weight_sum.clamp_min(_EPS)
        return fill, weight_sum

    def forward(
        self,
        query_feature: torch.Tensor,
        foreground_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = foreground_mask.float().clamp(0.0, 1.0)
        if self.dilation_kernel > 1:
            pad = self.dilation_kernel // 2
            mask = F.max_pool2d(
                mask,
                kernel_size=self.dilation_kernel,
                stride=1,
                padding=pad,
            )

        background = 1.0 - mask
        bg_count = background.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        bg_mean = (query_feature * background).sum(
            dim=(-2, -1), keepdim=True
        ) / bg_count

        near_fill, near_weight = self._normalized_local_fill(
            query_feature, background, 5
        )
        far_fill, far_weight = self._normalized_local_fill(
            query_feature, background, 11
        )
        global_fill = bg_mean.expand_as(query_feature)
        replacement = torch.where(
            near_weight > 0.5,
            near_fill,
            torch.where(far_weight > 0.5, far_fill, global_fill),
        )
        replacement = 0.85 * replacement + 0.15 * global_fill
        return query_feature * (1.0 - mask) + replacement * mask


class LowLevelRelationMap(nn.Module):
    """Cheap low-level foreground/background prototype margin."""

    def __init__(self, feat_dim: int = 64) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, 1, bias=False),
            _group_norm(feat_dim),
            nn.GELU(),
        )
        self.temperature_raw = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        support_feature: torch.Tensor,
        foreground_mask: torch.Tensor,
        background_mask: torch.Tensor,
        query_feature: torch.Tensor,
    ) -> torch.Tensor:
        support = self.project(support_feature)
        query = self.project(query_feature)
        fg = masked_average(support, foreground_mask).mean(dim=0, keepdim=True)
        bg = masked_average(support, background_mask).mean(dim=0, keepdim=True)
        fg = F.normalize(fg, dim=1, eps=1e-6)
        bg = F.normalize(bg, dim=1, eps=1e-6)
        query = F.normalize(query, dim=1, eps=1e-6)
        margin = (
            query * fg[:, :, None, None]
        ).sum(dim=1, keepdim=True) - (
            query * bg[:, :, None, None]
        ).sum(dim=1, keepdim=True)
        temperature = 3.0 + 7.0 * torch.sigmoid(self.temperature_raw)
        return (temperature * margin).clamp(-10.0, 10.0)


class BoundaryResidualRefiner(nn.Module):
    """Non-novel performance head for recovering fine image boundaries."""

    def __init__(
        self,
        low_dim: int = 64,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.low_proj = nn.Sequential(
            nn.Conv2d(low_dim, hidden_dim, 3, padding=1, bias=False),
            _group_norm(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            _group_norm(hidden_dim),
            nn.GELU(),
        )
        # low feature + high relation + low relation + edge + presence
        self.refine = nn.Sequential(
            nn.Conv2d(hidden_dim + 4, hidden_dim, 3, padding=1, bias=False),
            _group_norm(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            _group_norm(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 2, 1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.residual_scale_raw = nn.Parameter(torch.tensor(-0.5))

    def forward(
        self,
        query_low: torch.Tensor,
        high_logit: torch.Tensor,
        low_relation: torch.Tensor,
        edge: torch.Tensor,
        presence_probability: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        size = query_low.shape[-2:]
        high = F.interpolate(
            high_logit, size=size, mode="bilinear", align_corners=False
        )
        low = self.low_proj(query_low)
        presence_map = presence_probability.expand(-1, 1, *size)
        refine_input = torch.cat((low, high, low_relation, edge, presence_map), dim=1)
        delta_gate = self.refine(refine_input)
        delta = torch.tanh(delta_gate[:, 0:1])
        gate = torch.sigmoid(delta_gate[:, 1:2])
        scale = 2.0 * torch.sigmoid(self.residual_scale_raw)
        refined = high + scale * gate * delta
        return refined.clamp(-15.0, 15.0), gate


def relation_consistency_loss(
    reference_logit: torch.Tensor,
    intervened_logit: torch.Tensor,
) -> torch.Tensor:
    """Counterfactual support-query relation consistency."""
    reference = torch.tanh(reference_logit.detach() / 4.0)
    intervened = torch.tanh(intervened_logit / 4.0)
    return F.smooth_l1_loss(intervened, reference)


def probability_consistency_loss(
    reference_logit: torch.Tensor,
    intervened_logit: torch.Tensor,
) -> torch.Tensor:
    reference = torch.sigmoid(reference_logit.detach())
    intervened = torch.sigmoid(intervened_logit)
    return F.smooth_l1_loss(intervened, reference)
