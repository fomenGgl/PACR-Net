"""PACR-Net: Presence-Aware Counterfactual Relation Network.

Main innovation (A):
    Support-Conditioned Presence Estimation (SCPE)
    + Presence-Calibrated Segmentation (PCS)
    + feature-level pseudo-absent episodic training.

Lightweight training-only robustness mechanism (B):
    independent support/query feature-style interventions
    + counterfactual relation consistency.

Performance-recovery revision:
    * ResNet-50 feature matching is kept in the original 256-D space;
    * presence gradients are decoupled from the main localisation path;
    * one-sided calibration leaves normal positive episodes unchanged;
    * pseudo-absent negatives train presence, not the backbone.

The public FewShotSeg constructor and three-return-value forward interface remain
compatible with the surrounding GeoProto-style training code.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from .backbone.torchvision_backbones import TVDeeplabRes50Encoder
from .module import (
    BoundaryResidualRefiner,
    EpisodicStyleIntervention,
    LowLevelRelationMap,
    PresenceCalibrator,
    PrototypeRelationMatcher,
    SupportConditionedPresenceEstimator,
    TargetEvidenceEraser,
    image_edge_map,
    probability_consistency_loss,
    relation_consistency_loss,
)


class FewShotSeg(nn.Module):
    """PACR-Net with a ResNet-50-only encoder."""

    def __init__(
        self,
        in_channels: int = 3,
        pretrained_path: str = None,
        cfg: Dict = None,
        sdf_criterion=None,
    ) -> None:
        super().__init__()
        del in_channels, sdf_criterion
        self.pretrained_path = pretrained_path
        self.config = cfg or {}
        self.get_encoder()

        relation_cfg = self.config.get("relation", {})
        presence_cfg = self.config.get("presence", {})
        counterfactual_cfg = self.config.get("counterfactual", {})

        feat_dim = int(relation_cfg.get("feat_dim", 256))
        low_dim = int(relation_cfg.get("low_dim", 64))

        self.relation_matcher = PrototypeRelationMatcher(
            feat_dim=feat_dim,
            relation_dim=int(relation_cfg.get("relation_dim", feat_dim)),
            topk=int(relation_cfg.get("topk", 8)),
            mask_threshold=float(relation_cfg.get("mask_threshold", 0.35)),
            adapter_strength=float(relation_cfg.get("adapter_strength", 0.15)),
        )
        self.presence_estimator = SupportConditionedPresenceEstimator(
            hidden_dim=int(presence_cfg.get("hidden_dim", 64)),
            top_fraction=float(presence_cfg.get("top_fraction", 0.02)),
            positive_bias=float(presence_cfg.get("positive_bias", 2.0)),
        )
        self.presence_calibrator = PresenceCalibrator(
            initial_scale=float(presence_cfg.get("calibration_scale", 1.5)),
            neutral_threshold=float(presence_cfg.get("neutral_threshold", 0.45)),
            max_suppression=float(presence_cfg.get("max_suppression", 6.0)),
        )
        self.low_relation = LowLevelRelationMap(feat_dim=low_dim)
        self.boundary_refiner = BoundaryResidualRefiner(
            low_dim=low_dim,
            hidden_dim=int(relation_cfg.get("refine_hidden", 64)),
        )

        self.target_eraser = TargetEvidenceEraser(
            dilation_kernel=int(presence_cfg.get("negative_dilation_kernel", 3))
        )
        self.style_intervention = EpisodicStyleIntervention(
            strength=float(counterfactual_cfg.get("style_strength", 0.20))
        )

        self.detach_presence_relation = bool(
            presence_cfg.get("detach_relation", True)
        )
        self.negative_presence_weight = float(
            presence_cfg.get("negative_presence_weight", 0.75)
        )
        self.negative_suppression_weight = float(
            presence_cfg.get("negative_suppression_weight", 0.25)
        )
        self.negative_top_fraction = float(
            presence_cfg.get("negative_top_fraction", 0.05)
        )

        self.cf_relation_weight = float(
            counterfactual_cfg.get("relation_weight", 1.0)
        )
        self.cf_prediction_weight = float(
            counterfactual_cfg.get("prediction_weight", 0.25)
        )
        self.cf_presence_weight = float(
            counterfactual_cfg.get("presence_weight", 0.25)
        )
        self.counterfactual_enabled = bool(
            counterfactual_cfg.get("enabled", True)
        )
        self.counterfactual_detach_features = bool(
            counterfactual_cfg.get("detach_features", True)
        )

        self._last_aux_logits = {}
        self._last_presence_prob = None
        self._last_diagnostics = {}
        # train.py toggles these after the corresponding warm-up point.
        self.presence_aux_enabled = True
        self.counterfactual_aux_enabled = True

        if self.pretrained_path:
            self._load_checkpoint(self.pretrained_path)

    def get_encoder(self) -> None:
        """Instantiate ResNet-50 only."""
        model_name = str(self.config.get("which_model", "dlfcn_res50")).lower()
        res50_aliases = {"dlfcn_res50", "resnet50", "res50", "r50"}
        if model_name not in res50_aliases:
            raise ValueError(
                "PACR-Net is configured for ResNet-50 only; received %s" % model_name
            )
        use_coco_init = bool(self.config.get("use_coco_init", True))
        self.encoder = TVDeeplabRes50Encoder(use_coco_init, aux_dim_keep=64)
        self.backbone_name = "dlfcn_res50"

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
                checkpoint = checkpoint["model"]

        current = self.state_dict()
        cleaned = {}
        skipped = []
        for key, value in checkpoint.items():
            key = key[7:] if key.startswith("module.") else key
            if key in current and current[key].shape != value.shape:
                skipped.append((key, tuple(value.shape), tuple(current[key].shape)))
                continue
            cleaned[key] = value

        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        if skipped:
            print("[warn] shape-mismatched keys skipped (%d): %s" % (len(skipped), skipped[:8]))
        if missing:
            print("[warn] missing checkpoint keys (%d): %s" % (len(missing), missing[:12]))
        if unexpected:
            print("[warn] unexpected checkpoint keys (%d): %s" % (len(unexpected), unexpected[:12]))
        print("###### Checkpoint loaded: %s ######" % checkpoint_path)

    @staticmethod
    def _two_class(logit: torch.Tensor) -> torch.Tensor:
        return torch.cat((-0.5 * logit, 0.5 * logit), dim=1)

    @staticmethod
    def _prepare_query_target(target, size, device) -> torch.Tensor:
        if target is None or not torch.is_tensor(target):
            return None
        target = target.to(device=device)
        if target.dim() == 2:
            target = target.unsqueeze(0)
        if target.dim() == 3:
            target = target.unsqueeze(1)
        foreground = (target == 1).float()
        return F.interpolate(foreground, size=size, mode="nearest")

    def _presence_training_losses(
        self,
        support_high: torch.Tensor,
        foreground_high: torch.Tensor,
        background_high: torch.Tensor,
        query_high: torch.Tensor,
        presence_logit: torch.Tensor,
        query_target_high: torch.Tensor,
    ):
        zero = presence_logit.new_tensor(0.0)
        if (not self.presence_aux_enabled) or query_target_high is None:
            return zero, zero, {}

        real_present = (
            query_target_high.flatten(1).sum(dim=1) > 0
        ).float()
        real_presence_loss = F.binary_cross_entropy_with_logits(
            presence_logit, real_present
        )

        negative_presence_loss = zero
        negative_suppression = zero
        negative_probability = None

        # Pseudo-absent synthesis is explicitly detached from localisation.
        # Synthetic negatives therefore teach only SCPE/PCS and cannot force
        # the ResNet/matcher to sacrifice positive-slice segmentation quality.
        if bool((real_present > 0.5).any()):
            with torch.no_grad():
                negative_query = self.target_eraser(
                    query_high.detach(), query_target_high.detach()
                )
                negative_relation, _ = self.relation_matcher(
                    support_high.detach(),
                    foreground_high.detach(),
                    background_high.detach(),
                    negative_query,
                )

            negative_presence_logit, _ = self.presence_estimator(
                negative_relation.detach()
            )
            negative_calibrated, negative_probability, _ = self.presence_calibrator(
                negative_relation.detach(), negative_presence_logit
            )
            negative_presence_loss = F.binary_cross_entropy_with_logits(
                negative_presence_logit,
                torch.zeros_like(negative_presence_logit),
            )

            # Penalise the strongest residual false-positive region instead of
            # only the image-wide mean, which can hide a compact hallucination.
            neg_prob_map = torch.sigmoid(negative_calibrated).flatten(1)
            k = max(
                1,
                min(
                    neg_prob_map.shape[1],
                    int(round(neg_prob_map.shape[1] * self.negative_top_fraction)),
                ),
            )
            negative_suppression = neg_prob_map.topk(k=k, dim=1).values.mean()

        presence_loss = (
            real_presence_loss
            + self.negative_presence_weight * negative_presence_loss
            + self.negative_suppression_weight * negative_suppression
        )
        diagnostics = {
            "real_presence_loss": real_presence_loss.detach(),
            "negative_presence_loss": negative_presence_loss.detach(),
            "negative_suppression": negative_suppression.detach(),
        }
        if negative_probability is not None:
            diagnostics["negative_presence_probability"] = negative_probability.detach()
        return presence_loss, real_present.mean(), diagnostics

    def _counterfactual_loss(
        self,
        support_high: torch.Tensor,
        foreground_high: torch.Tensor,
        background_high: torch.Tensor,
        query_high: torch.Tensor,
        reference_relation: torch.Tensor,
        reference_presence_logit: torch.Tensor,
        reference_calibrated: torch.Tensor,
    ):
        zero = reference_relation.new_tensor(0.0)
        if (not self.counterfactual_enabled) or (not self.counterfactual_aux_enabled):
            return zero, {}

        if self.counterfactual_detach_features:
            support_base = support_high.detach()
            query_base = query_high.detach()
        else:
            support_base = support_high
            query_base = query_high

        support_cf, query_cf = self.style_intervention(support_base, query_base)
        relation_cf, _ = self.relation_matcher(
            support_cf,
            foreground_high.detach() if self.counterfactual_detach_features else foreground_high,
            background_high.detach() if self.counterfactual_detach_features else background_high,
            query_cf,
        )
        presence_input_cf = (
            relation_cf.detach() if self.detach_presence_relation else relation_cf
        )
        presence_cf, _ = self.presence_estimator(presence_input_cf)
        calibrated_cf, _, _ = self.presence_calibrator(relation_cf, presence_cf)

        l_relation = relation_consistency_loss(reference_relation, relation_cf)
        l_prediction = probability_consistency_loss(
            reference_calibrated, calibrated_cf
        )
        l_presence = probability_consistency_loss(
            reference_presence_logit.view(-1, 1, 1, 1),
            presence_cf.view(-1, 1, 1, 1),
        )
        total = (
            self.cf_relation_weight * l_relation
            + self.cf_prediction_weight * l_prediction
            + self.cf_presence_weight * l_presence
        )
        return total, {
            "cf_relation": l_relation.detach(),
            "cf_prediction": l_prediction.detach(),
            "cf_presence": l_presence.detach(),
        }

    def forward(
        self,
        supp_imgs,
        fore_mask,
        back_mask,
        qry_imgs,
        isval=False,
        val_wsize=None,
        sdf_gt=None,
    ):
        del isval, val_wsize

        n_ways = len(supp_imgs)
        n_shots = len(supp_imgs[0])
        n_queries = len(qry_imgs)
        if n_ways != 1:
            raise NotImplementedError("PACR-Net currently supports 1-way episodes")
        if n_queries != 1:
            raise NotImplementedError("PACR-Net currently supports one query per episode")

        support_batch = supp_imgs[0][0].shape[0]
        query_batch = qry_imgs[0].shape[0]
        if support_batch != 1 or query_batch != 1:
            raise ValueError("PACR-Net expects episodic batch size one")

        image_size = supp_imgs[0][0].shape[-2:]
        all_images = torch.cat(
            [torch.cat(way, dim=0) for way in supp_imgs]
            + [torch.cat(qry_imgs, dim=0)],
            dim=0,
        )
        all_high, all_low = self.encoder(all_images, low_level=True)
        high_size = all_high.shape[-2:]
        low_size = all_low.shape[-2:]

        support_count = n_ways * n_shots * support_batch
        support_high = all_high[:support_count].view(
            n_ways, n_shots, support_batch, -1, *high_size
        )[0, :, 0]
        query_high = all_high[support_count:].view(
            n_queries, query_batch, -1, *high_size
        )[0]
        support_low = all_low[:support_count].view(
            n_ways, n_shots, support_batch, -1, *low_size
        )[0, :, 0]
        query_low = all_low[support_count:].view(
            n_queries, query_batch, -1, *low_size
        )[0]

        foreground_raw = torch.stack(
            [torch.stack(way, dim=0) for way in fore_mask], dim=0
        )[0, :, 0].unsqueeze(1).float()
        background_raw = torch.stack(
            [torch.stack(way, dim=0) for way in back_mask], dim=0
        )[0, :, 0].unsqueeze(1).float()

        def resize_masks(size):
            fg = F.interpolate(
                foreground_raw, size=size, mode="bilinear", align_corners=False
            ).clamp(0.0, 1.0)
            bg = F.interpolate(
                background_raw, size=size, mode="bilinear", align_corners=False
            ).clamp(0.0, 1.0)
            denominator = (fg + bg).clamp_min(1e-6)
            return fg / denominator, bg / denominator

        foreground_high, background_high = resize_masks(high_size)
        foreground_low, background_low = resize_masks(low_size)

        # A1: strong support-conditioned relation localisation.
        relation_logit, relation_diag = self.relation_matcher(
            support_high,
            foreground_high,
            background_high,
            query_high,
        )

        # A2: explicit target-presence reasoning.  Presence reads the relation
        # map but, by default, does not backpropagate through it. This prevents a
        # global existence objective from blurring the dense localisation map.
        presence_input = (
            relation_logit.detach() if self.detach_presence_relation else relation_logit
        )
        presence_logit, presence_diag = self.presence_estimator(presence_input)
        calibrated_high, presence_probability, calibration_scale = (
            self.presence_calibrator(relation_logit, presence_logit)
        )

        # Non-novel high-resolution performance head.
        low_relation = self.low_relation(
            support_low,
            foreground_low,
            background_low,
            query_low,
        )
        query_edge_low = image_edge_map(qry_imgs[0], low_size)
        refined_raw, refine_gate = self.boundary_refiner(
            query_low=query_low,
            high_logit=relation_logit,
            low_relation=low_relation,
            edge=query_edge_low,
            presence_probability=presence_probability,
        )

        # One-sided PCS: for p_present >= neutral_threshold, final_logit equals
        # refined_raw exactly; absent confidence alone activates suppression.
        final_logit, _, _ = self.presence_calibrator(
            refined_raw, presence_logit
        )

        output = F.interpolate(
            self._two_class(final_logit),
            size=image_size,
            mode="bilinear",
            align_corners=False,
        )
        output = torch.nan_to_num(output, nan=0.0, posinf=15.0, neginf=-15.0)

        self._last_presence_prob = presence_probability.detach().view(-1)
        self._last_aux_logits = {
            "relation": F.interpolate(
                self._two_class(relation_logit),
                size=image_size,
                mode="bilinear",
                align_corners=False,
            ),
            "calibrated": F.interpolate(
                self._two_class(calibrated_high),
                size=image_size,
                mode="bilinear",
                align_corners=False,
            ),
            "refined": F.interpolate(
                self._two_class(refined_raw),
                size=image_size,
                mode="bilinear",
                align_corners=False,
            ),
        }

        zero = output.new_tensor(0.0)
        presence_loss = zero
        counterfactual_loss = zero
        extra_diag = {}

        if self.training:
            query_target_high = self._prepare_query_target(
                sdf_gt, high_size, query_high.device
            )
            presence_loss, _, negative_diag = self._presence_training_losses(
                support_high=support_high,
                foreground_high=foreground_high,
                background_high=background_high,
                query_high=query_high,
                presence_logit=presence_logit,
                query_target_high=query_target_high,
            )
            counterfactual_loss, cf_diag = self._counterfactual_loss(
                support_high=support_high,
                foreground_high=foreground_high,
                background_high=background_high,
                query_high=query_high,
                reference_relation=relation_logit,
                reference_presence_logit=presence_logit,
                reference_calibrated=calibrated_high,
            )
            extra_diag.update(negative_diag)
            extra_diag.update(cf_diag)

        self._last_diagnostics = {
            "presence_probability": presence_probability.detach(),
            "presence_logit": presence_logit.detach(),
            "calibration_scale": calibration_scale.detach(),
            "relation_mix": relation_diag["mix_weights"].detach(),
            "relation_style_weights": relation_diag["style_weights"].detach(),
            "relation_local_pool_weights": relation_diag["local_pool_weights"].detach(),
            "refine_gate": refine_gate.detach(),
            **{k: v.detach() if torch.is_tensor(v) else v for k, v in presence_diag.items()},
            **extra_diag,
        }

        return output, counterfactual_loss, presence_loss
