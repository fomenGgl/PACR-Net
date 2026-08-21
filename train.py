"""Training entry point for PACR-Net (ResNet-50 only)."""

import math
import os

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from pacr_config_train import ex
from dataloaders.datasets import TrainDataset
from models.shapeproto import FewShotSeg
from util.utils import compose_wt_simple, set_seed


os.environ["TORCH_HOME"] = "./pretrained_model"

_DATASET_NAME_MAP = {
    "CHAOST2": "ABDOMEN_MR",
    "SABS": "ABDOMEN_CT",
    "CARDIAC_bssFP": "CARDIAC_bssFP",
    "CARDIAC_LGE": "CARDIAC_LGE",
    "Prostate_NCI": "Prostate_NCI",
    "Prostate_UCLH": "Prostate_UCLH",
}

_TRAIN_NORMALIZED_SUBDIRS = {
    "ABDOMEN_MR": "chaos_MR_T2_normalized",
    "ABDOMEN_CT": "sabs_CT_normalized",
    "CARDIAC_bssFP": "cmr_bssFP_normalized",
    "CARDIAC_LGE": "cmr_LGE_normalized",
    "Prostate_NCI": "NCI_normalized",
    "Prostate_UCLH": "UCLH_normalized",
}


def _adnet_dataset_and_dir(config_dataset, config_data_dir):
    adnet_name = _DATASET_NAME_MAP.get(config_dataset, config_dataset)
    data_dir = os.path.normpath(config_data_dir)
    if adnet_name not in _TRAIN_NORMALIZED_SUBDIRS:
        raise ValueError("Unsupported training dataset: %s" % config_dataset)

    normalized_name = _TRAIN_NORMALIZED_SUBDIRS[adnet_name]
    if os.path.basename(data_dir) == normalized_name:
        data_root = os.path.dirname(data_dir)
    elif os.path.isdir(os.path.join(data_dir, normalized_name)):
        data_root = data_dir
    else:
        data_root = data_dir
    return adnet_name, data_root


def _checkpoint_dir(config):
    return os.path.join(
        os.path.normpath(str(config.get("checkpoint_root", "./checkpoints"))),
        "PACRNetPRL_R50_{}_{}shot".format(
            config["dataset"], int(config["task"]["n_shots"])
        ),
        str(config.get("experiment_direction", "custom")),
    )


def soft_dice_loss(logits, target, ignore_index=255, eps=1e-6):
    probability = torch.softmax(logits, dim=1)[:, 1]
    valid = target != ignore_index
    foreground = (target == 1).float()
    probability = probability * valid.float()
    foreground = foreground * valid.float()
    intersection = (probability * foreground).sum(dim=(-2, -1))
    denominator = probability.sum(dim=(-2, -1)) + foreground.sum(dim=(-2, -1))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def focal_tversky_loss(
    logits,
    target,
    ignore_index=255,
    alpha=0.30,
    beta=0.70,
    gamma=1.0,
    eps=1e-6,
):
    probability = torch.softmax(logits, dim=1)[:, 1]
    valid = (target != ignore_index).float()
    foreground = (target == 1).float()
    probability = probability * valid
    foreground = foreground * valid

    true_positive = (probability * foreground).sum(dim=(-2, -1))
    false_positive = (probability * (1.0 - foreground) * valid).sum(dim=(-2, -1))
    false_negative = ((1.0 - probability) * foreground).sum(dim=(-2, -1))
    tversky = (true_positive + eps) / (
        true_positive + alpha * false_positive + beta * false_negative + eps
    )
    return torch.pow(1.0 - tversky, gamma).mean()


def boundary_dice_loss(logits, target, ignore_index=255, eps=1e-6):
    probability = torch.softmax(logits, dim=1)[:, 1:2]
    valid = (target != ignore_index).float().unsqueeze(1)
    foreground = (target == 1).float().unsqueeze(1)

    def boundary(tensor):
        dilated = F.max_pool2d(tensor, 3, stride=1, padding=1)
        eroded = -F.max_pool2d(-tensor, 3, stride=1, padding=1)
        return (dilated - eroded).clamp(0.0, 1.0)

    pred_boundary = boundary(probability) * valid
    gt_boundary = boundary(foreground) * valid
    intersection = (pred_boundary * gt_boundary).sum(dim=(-2, -1))
    denominator = pred_boundary.sum(dim=(-2, -1)) + gt_boundary.sum(dim=(-2, -1))
    score = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - score.mean()


def build_optimizer(model, optim_cfg, warm_start=False):
    name = str(optim_cfg.get("name", "adamw")).lower()
    base_lr = float(optim_cfg.get("lr", 2e-4))
    weight_decay = float(optim_cfg.get("weight_decay", 1e-4))

    if warm_start:
        backbone_mult = float(optim_cfg.get("warm_start_backbone_lr_mult", 0.05))
        head_mult = float(optim_cfg.get("warm_start_head_lr_mult", 0.50))
    else:
        backbone_mult = float(optim_cfg.get("backbone_lr_mult", 0.10))
        head_mult = float(optim_cfg.get("head_lr_mult", 1.00))

    buckets = {
        "backbone_decay": [],
        "backbone_no_decay": [],
        "head_decay": [],
        "head_no_decay": [],
    }

    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        family = "backbone" if parameter_name.startswith("encoder.backbone.") else "head"
        no_decay = parameter.ndim <= 1 or parameter_name.endswith(".bias")
        buckets["{}_{}".format(family, "no_decay" if no_decay else "decay")].append(parameter)

    groups = []
    for family, lr_mult in (("backbone", backbone_mult), ("head", head_mult)):
        for decay_kind in ("decay", "no_decay"):
            key = "{}_{}".format(family, decay_kind)
            if not buckets[key]:
                continue
            groups.append({
                "params": buckets[key],
                "lr": base_lr * lr_mult,
                "weight_decay": weight_decay if decay_kind == "decay" else 0.0,
                "group_name": key,
            })

    print("###### Optimizer parameter groups ######")
    for group in groups:
        count = sum(p.numel() for p in group["params"])
        print("%-20s params=%10d lr=%.2e wd=%.2e" % (
            group["group_name"], count, group["lr"], group["weight_decay"]
        ))

    if name == "adamw":
        return torch.optim.AdamW(
            groups,
            betas=tuple(optim_cfg.get("betas", (0.9, 0.999))),
            eps=float(optim_cfg.get("eps", 1e-8)),
        )
    if name == "sgd":
        return torch.optim.SGD(
            groups,
            momentum=float(optim_cfg.get("momentum", 0.9)),
            nesterov=bool(optim_cfg.get("nesterov", False)),
        )
    raise ValueError("Unsupported optimizer: %s" % name)


def build_scheduler(optimizer, n_steps, warmup_steps=1000, min_lr_ratio=0.05):
    warmup_steps = max(int(warmup_steps), 1)
    n_steps = max(int(n_steps), warmup_steps + 1)
    min_lr_ratio = float(min_lr_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(n_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def freeze_backbone_batchnorm(model):
    for module in model.encoder.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def branch_supervision_loss(logits, target, criterion, ignore_index):
    return criterion(logits, target) + soft_dice_loss(
        logits, target, ignore_index=ignore_index
    )


def linear_ramp(step, start_step, full_step):
    """0 -> 1 linear ramp used for auxiliary paper objectives."""
    step = int(step)
    start_step = int(start_step)
    full_step = max(int(full_step), start_step + 1)
    if step <= start_step:
        return 0.0
    if step >= full_step:
        return 1.0
    return float(step - start_step) / float(full_step - start_step)


def _validate_training_config(config):
    """Fail early if a non-training Sacred config is imported."""
    required = (
        "seed", "gpu_id", "dataset", "task", "model", "path",
        "n_steps", "optim", "test_label",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise RuntimeError(
            "PACR-Net training configuration is incomplete; missing keys: %s. "
            "train.py must import pacr_config_train.py, not a test config."
            % ", ".join(missing)
        )


@ex.automain
def main(_run, _config, _log):
    del _run

    _validate_training_config(_config)
    set_seed(_config["seed"])
    cudnn.enabled = True
    cudnn.benchmark = True
    torch.cuda.set_device(device=_config["gpu_id"])
    torch.set_num_threads(1)

    warm_start_path = str(_config.get("warm_start_path", "")).strip()
    if warm_start_path and not os.path.isfile(warm_start_path):
        raise FileNotFoundError("warm_start_path not found: %s" % warm_start_path)

    checkpoint_dir = _checkpoint_dir(_config)
    os.makedirs(checkpoint_dir, exist_ok=True)

    _log.info("###### Create PACR-Net (ResNet-50 only) ######")
    _log.info(
        "direction=%s, dataset=%s, backbone=R50",
        _config.get("experiment_direction", "custom"),
        _config["dataset"],
    )
    model = FewShotSeg(
        pretrained_path=warm_start_path if warm_start_path else None,
        cfg=_config["model"],
    ).cuda()
    model.train()
    if bool(_config.get("freeze_backbone_bn", True)):
        freeze_backbone_batchnorm(model)

    adnet_dataset, adnet_dir = _adnet_dataset_and_dir(
        _config["dataset"], _config["path"][_config["dataset"]]["data_dir"]
    )
    data_config = {
        "data_dir": adnet_dir,
        "dataset": adnet_dataset,
        "n_shot": _config["task"]["n_shots"],
        "n_way": _config["task"]["n_ways"],
        "n_query": _config["task"]["n_queries"],
        "n_sv": _config["n_sv"],
        "max_iter": _config["max_iters_per_load"],
        "min_size": _config["min_size"],
        "test_label": _config["test_label"],
        "exclude_label": _config["exclude_label"],
        "use_gt": _config["use_gt"],
    }
    train_dataset = TrainDataset(data_config)
    trainloader = DataLoader(
        train_dataset,
        batch_size=_config["batch_size"],
        shuffle=True,
        num_workers=_config["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    optimizer = build_optimizer(
        model, _config["optim"], warm_start=bool(warm_start_path)
    )
    scheduler = build_scheduler(
        optimizer,
        n_steps=_config["n_steps"],
        warmup_steps=_config.get("warmup_steps", 1000),
        min_lr_ratio=_config.get("min_lr_ratio", 0.05),
    )

    if _config["dataset"] in ("Prostate_NCI", "Prostate_UCLH"):
        class_weight = torch.FloatTensor(
            [0.05, 1.0] if bool(_config["use_wce"]) else [1.0, 1.0]
        ).cuda()
    else:
        class_weight = compose_wt_simple(_config["use_wce"], _config["dataset"])

    criterion = nn.CrossEntropyLoss(
        ignore_index=_config["ignore_label"], weight=class_weight
    )

    deep_weights = dict(_config.get("deep_supervision_weights", {}))
    deep_sum = sum(float(v) for v in deep_weights.values())
    if deep_sum <= 0:
        raise ValueError("deep_supervision_weights must have a positive sum")
    deep_weights = {k: float(v) / deep_sum for k, v in deep_weights.items()}

    iteration = 0
    num_sub_epochs = _config["n_steps"] // _config["max_iters_per_load"] + 1
    running = {
        "ce": 0.0,
        "dice": 0.0,
        "tversky": 0.0,
        "boundary": 0.0,
        "deep": 0.0,
        "counterfactual": 0.0,
        "presence": 0.0,
        "total": 0.0,
    }

    _log.info("###### Training ######")
    for sub_epoch in range(num_sub_epochs):
        _log.info("###### Epoch %d/%d ######", sub_epoch, num_sub_epochs)
        for sample_batched in trainloader:
            iteration += 1

            support_image_list = sample_batched["support_images"][0]
            support_mask_list = sample_batched["support_fg_labels"][0]
            support_images_raw = torch.cat(
                [image[:, 0:1, :, :] for image in support_image_list], dim=0
            ).unsqueeze(0).float().cuda(non_blocking=True)
            support_masks_raw = torch.cat(
                list(support_mask_list), dim=0
            ).unsqueeze(0).float().cuda(non_blocking=True)
            query_image_raw = (
                sample_batched["query_images"][0][:, 0:1, :, :]
                .float().cuda(non_blocking=True)
            )
            query_labels = sample_batched["query_labels"][0].long().cuda(
                non_blocking=True
            )
            if query_labels.dim() == 2:
                query_labels = query_labels.unsqueeze(0)

            _, num_shots, _, _, _ = support_images_raw.shape
            support_images_3ch = support_images_raw.repeat(1, 1, 3, 1, 1)
            query_image_3ch = query_image_raw.repeat(1, 3, 1, 1)
            support_images = [[
                support_images_3ch[0, shot].unsqueeze(0)
                for shot in range(num_shots)
            ]]
            support_fg_mask = [[
                support_masks_raw[0, shot].unsqueeze(0)
                for shot in range(num_shots)
            ]]
            support_bg_mask = [[
                (1.0 - support_masks_raw[0, shot]).unsqueeze(0)
                for shot in range(num_shots)
            ]]

            # Delay the two auxiliary paper objectives so the dense
            # localisation path is learned first. This also avoids unnecessary
            # pseudo-negative/counterfactual forward passes during warm-up.
            model.presence_aux_enabled = iteration > int(
                _config.get("presence_start_step", 1500)
            )
            model.counterfactual_aux_enabled = iteration > int(
                _config.get("counterfactual_start_step", 8000)
            )

            optimizer.zero_grad(set_to_none=True)
            try:
                prediction, counterfactual_loss, presence_loss = model(
                    support_images,
                    support_fg_mask,
                    support_bg_mask,
                    [query_image_3ch],
                    isval=False,
                    val_wsize=None,
                    # Reuse the legacy sdf_gt argument to avoid changing the
                    # public model call signature. PACR-Net interprets it as the
                    # training query mask only for pseudo-absent generation.
                    sdf_gt=query_labels,
                )
            except Exception as error:
                print("Faulty batch, skipped: %s: %s" % (
                    type(error).__name__, error
                ))
                optimizer.zero_grad(set_to_none=True)
                continue

            ce_loss = criterion(prediction, query_labels)
            dice_loss = soft_dice_loss(
                prediction, query_labels, _config["ignore_label"]
            )
            tversky_loss = focal_tversky_loss(
                prediction,
                query_labels,
                ignore_index=_config["ignore_label"],
                alpha=float(_config.get("tversky_alpha", 0.30)),
                beta=float(_config.get("tversky_beta", 0.70)),
                gamma=float(_config.get("tversky_gamma", 1.0)),
            )
            contour_loss = boundary_dice_loss(
                prediction, query_labels, _config["ignore_label"]
            )

            deep_loss = prediction.new_tensor(0.0)
            auxiliary_logits = getattr(model, "_last_aux_logits", {})
            for branch_name, branch_weight in deep_weights.items():
                if branch_name in auxiliary_logits:
                    deep_loss = deep_loss + branch_weight * branch_supervision_loss(
                        auxiliary_logits[branch_name],
                        query_labels,
                        criterion,
                        _config["ignore_label"],
                    )

            presence_ramp = linear_ramp(
                iteration,
                _config.get("presence_start_step", 1500),
                _config.get("presence_full_step", 8000),
            )
            counterfactual_ramp = linear_ramp(
                iteration,
                _config.get("counterfactual_start_step", 8000),
                _config.get("counterfactual_full_step", 16000),
            )
            effective_presence_weight = (
                float(_config.get("lambda_presence", 0.25)) * presence_ramp
            )
            effective_counterfactual_weight = (
                float(_config.get("lambda_counterfactual", 0.08))
                * counterfactual_ramp
            )

            total_loss = (
                ce_loss
                + float(_config.get("lambda_dice", 0.80)) * dice_loss
                + float(_config.get("lambda_tversky", 0.25)) * tversky_loss
                + float(_config.get("lambda_boundary", 0.08)) * contour_loss
                + float(_config.get("lambda_deep_supervision", 0.20)) * deep_loss
                + effective_counterfactual_weight * counterfactual_loss
                + effective_presence_weight * presence_loss
            )

            if not torch.isfinite(total_loss):
                print("Non-finite loss at step %d; batch skipped." % iteration)
                optimizer.zero_grad(set_to_none=True)
                continue

            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(_config.get("gradient_clip_norm", 1.0)),
                error_if_nonfinite=False,
            )
            if not torch.isfinite(grad_norm):
                print("Non-finite gradient at step %d; update skipped." % iteration)
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.step()
            scheduler.step()
            if bool(_config.get("freeze_backbone_bn", True)):
                freeze_backbone_batchnorm(model)

            values = {
                "ce": float(ce_loss.detach()),
                "dice": float(dice_loss.detach()),
                "tversky": float(tversky_loss.detach()),
                "boundary": float(contour_loss.detach()),
                "deep": float(deep_loss.detach()),
                "counterfactual": float(counterfactual_loss.detach()),
                "presence": float(presence_loss.detach()),
                "total": float(total_loss.detach()),
            }
            for key, value in values.items():
                running[key] += value

            if iteration % _config["print_interval"] == 0:
                interval = float(_config["print_interval"])
                print(
                    "step %d: total=%.4f ce=%.4f dice=%.4f tv=%.4f "
                    "bd=%.4f deep=%.4f cf=%.4f presence=%.4f "
                    "w_cf=%.3f w_pr=%.3f lr=%.2e"
                    % (
                        iteration,
                        running["total"] / interval,
                        running["ce"] / interval,
                        running["dice"] / interval,
                        running["tversky"] / interval,
                        running["boundary"] / interval,
                        running["deep"] / interval,
                        running["counterfactual"] / interval,
                        running["presence"] / interval,
                        effective_counterfactual_weight,
                        effective_presence_weight,
                        max(group["lr"] for group in optimizer.param_groups),
                    )
                )
                running = {key: 0.0 for key in running}

            if iteration % _config["save_snapshot_every"] == 0:
                checkpoint_path = os.path.join(
                    checkpoint_dir, "%d.pth" % iteration
                )
                torch.save(model.state_dict(), checkpoint_path)
                print("###### Checkpoint saved: %s ######" % checkpoint_path)

            if iteration % _config["max_iters_per_load"] == 0:
                if hasattr(trainloader.dataset, "reload_buffer"):
                    trainloader.dataset.reload_buffer()
                    print("###### Dataset reloaded ######")

            if iteration >= _config["n_steps"]:
                final_path = os.path.join(checkpoint_dir, "%d.pth" % iteration)
                if not os.path.isfile(final_path):
                    torch.save(model.state_dict(), final_path)
                    print("###### Final checkpoint saved: %s ######" % final_path)
                return 1
    return 1
