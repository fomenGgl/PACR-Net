"""PACR-Net evaluation.

For 3-D medical domains this script reports two views simultaneously:

1. Standard CD-FSMIS DSC on target-positive query slices (fair comparison with
   the conventional protocol).
2. Presence-aware reliability on *all* query slices except the support slice:
   presence AUROC/accuracy/sensitivity/specificity and false-positive area on
   target-absent slices.

The script prints only to stdout.  ``run_train_test.sh`` is responsible for
saving stdout to a per-direction TXT file.
"""

import glob
import os
import re

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pacr_config_test import ex
from dataloaders.dataset_specifics import get_label_names
from dataloaders.isic import DatasetISIC
from dataloaders.lung import DatasetLung
from models.shapeproto import FewShotSeg


_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["TORCH_HOME"] = os.path.join(_PROJECT_ROOT, "pretrained_model")

_DATASET_NAME_MAP = {
    "CHAOST2": "ABDOMEN_MR",
    "SABS": "ABDOMEN_CT",
    "CARDIAC_bssFP": "CARDIAC_bssFP",
    "CARDIAC_LGE": "CARDIAC_LGE",
    "Prostate_NCI": "Prostate_NCI",
    "Prostate_UCLH": "Prostate_UCLH",
}

_EVAL_NORMALIZED_SUBDIRS = {
    "Prostate_NCI": "NCI_normalized",
    "Prostate_UCLH": "UCLH_normalized",
}

_2D_DOMAINS = {"ISIC", "Lung"}

_DEFAULT_TARGET_SIZE_BY_DOMAIN = {
    "SABS": 256,
    "CHAOST2": 257,
    "CARDIAC_bssFP": 192,
    "CARDIAC_LGE": 192,
    "Prostate_NCI": 192,
    "Prostate_UCLH": 192,
}
_DEFAULT_TARGET_SIZE = 192


def _snapshot_number(path):
    match = re.search(r"(\d+)\.pth$", os.path.basename(path))
    return int(match.group(1)) if match else -1


def _resolve_checkpoint(config):
    explicit = str(config.get("reload_model_path", "")).strip()
    if explicit:
        explicit = os.path.normpath(explicit)
        if not os.path.isfile(explicit):
            raise FileNotFoundError("Checkpoint not found: %s" % explicit)
        return explicit

    source_dataset = str(config.get("source_dataset", "")).strip()
    direction = str(config.get("experiment_direction", "custom"))
    n_shots = int(config.get("task", {}).get("n_shots", 1))
    root = os.path.normpath(str(config.get("checkpoint_root", "./checkpoints")))
    base_dir = os.path.join(
        root,
        "PACRNetPRL_R50_{}_{}shot".format(source_dataset, n_shots),
        direction,
    )

    requested_step = int(config.get("snapshot_step", 0) or 0)
    if requested_step > 0:
        exact = os.path.join(base_dir, "%d.pth" % requested_step)
        if os.path.isfile(exact):
            return os.path.normpath(exact)

    candidates = glob.glob(os.path.join(base_dir, "*.pth"))
    if not candidates:
        raise FileNotFoundError(
            "No PACR-Net checkpoint found for direction={} source={}. Expected under {}"
            .format(direction, source_dataset, base_dir)
        )
    candidates.sort(key=lambda p: (_snapshot_number(p), os.path.getmtime(p)))
    return os.path.normpath(candidates[-1])


def _adnet_dataset_and_dir(config_dataset, config_data_dir):
    adnet_name = _DATASET_NAME_MAP.get(config_dataset, config_dataset)
    data_dir = os.path.normpath(config_data_dir)

    normalized_subdir = _EVAL_NORMALIZED_SUBDIRS.get(adnet_name)
    if normalized_subdir is not None:
        direct_pattern = os.path.join(data_dir, "image*.nii.gz")
        nested_pattern = os.path.join(data_dir, normalized_subdir, "image*.nii.gz")
        if glob.glob(direct_pattern):
            image_pattern = direct_pattern
        elif glob.glob(nested_pattern):
            image_pattern = nested_pattern
        else:
            raise FileNotFoundError(
                "No normalized images found for {}. Checked {} and {}".format(
                    config_dataset, direct_pattern, nested_pattern
                )
            )
    else:
        image_pattern = os.path.join(data_dir, "image*.nii.gz")
    return adnet_name, image_pattern


def _scan_sort_key(path):
    filename = os.path.basename(path)
    scan_id = filename.replace("image_", "").replace(".nii.gz", "")
    try:
        return 0, int(scan_id)
    except ValueError:
        return 1, scan_id


def _resolve_target_size(domain_name, domain_config):
    configured_size = domain_config.get("target_size")
    if configured_size is not None:
        return int(configured_size)
    return int(_DEFAULT_TARGET_SIZE_BY_DOMAIN.get(domain_name, _DEFAULT_TARGET_SIZE))


def resize_volume(volume, target, is_label=False):
    if volume.ndim != 3:
        raise ValueError("Expected [D,H,W], got %s" % (volume.shape,))
    target = int(target)
    if volume.shape[1:] == (target, target):
        return volume
    tensor = torch.from_numpy(volume.astype(np.float32)).unsqueeze(1)
    if is_label:
        tensor = F.interpolate(tensor, size=(target, target), mode="nearest")
    else:
        tensor = F.interpolate(
            tensor, size=(target, target), mode="bilinear", align_corners=False
        )
    return tensor[:, 0].cpu().numpy()


def dice_score_2d(pred_mask, gt_mask):
    pred_bool = np.asarray(pred_mask).astype(bool)
    gt_bool = np.asarray(gt_mask).astype(bool)
    intersection = np.logical_and(pred_bool, gt_bool).sum()
    denominator = pred_bool.sum() + gt_bool.sum()
    if denominator == 0:
        return 1.0
    return float(2.0 * intersection / denominator)


def _binary_auroc(labels, scores):
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    # Probability that a random positive is ranked above a random negative.
    greater = (positive[:, None] > negative[None, :]).mean()
    equal = (positive[:, None] == negative[None, :]).mean()
    return float(greater + 0.5 * equal)


def _presence_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    if len(labels) == 0:
        return {
            "auroc": float("nan"),
            "accuracy": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "brier": float("nan"),
        }
    pred = (scores >= float(threshold)).astype(np.int32)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    return {
        "auroc": _binary_auroc(labels, scores),
        "accuracy": float((tp + tn) / max(len(labels), 1)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "brier": float(np.mean((scores - labels) ** 2)),
    }


def _flip_nested_episode(tensors):
    return [[torch.flip(tensor, dims=(-1,)) for tensor in way] for way in tensors]


@torch.no_grad()
def predict_episode(
    model,
    support_images,
    support_fg_mask,
    support_bg_mask,
    query_images,
    use_horizontal_flip_tta=True,
):
    logits, _, _ = model(
        support_images,
        support_fg_mask,
        support_bg_mask,
        query_images,
        isval=True,
        val_wsize=2,
    )
    presence = float(model._last_presence_prob[0].detach().cpu())

    if not use_horizontal_flip_tta:
        return logits, presence

    flipped_support = _flip_nested_episode(support_images)
    flipped_fg = _flip_nested_episode(support_fg_mask)
    flipped_bg = _flip_nested_episode(support_bg_mask)
    flipped_query = [torch.flip(tensor, dims=(-1,)) for tensor in query_images]

    flipped_logits, _, _ = model(
        flipped_support,
        flipped_fg,
        flipped_bg,
        flipped_query,
        isval=True,
        val_wsize=2,
    )
    flipped_presence = float(model._last_presence_prob[0].detach().cpu())
    flipped_logits = torch.flip(flipped_logits, dims=(-1,))
    return 0.5 * (logits + flipped_logits), 0.5 * (presence + flipped_presence)


@torch.no_grad()
def eval_domain(
    model,
    data_dir,
    device,
    domain_name,
    test_label,
    target_size,
    presence_threshold=0.5,
    evaluate_absent_slices=True,
    use_horizontal_flip_tta=True,
):
    adnet_name, image_pattern = _adnet_dataset_and_dir(domain_name, data_dir)
    image_files = sorted(glob.glob(image_pattern), key=_scan_sort_key)

    print("  image pattern          : {}".format(image_pattern))
    print("  scans found            : {}".format(len(image_files)))
    print("  network input          : {}x{}".format(target_size, target_size))
    print("  test labels            : {}".format(list(test_label)))
    print("  absent-slice evaluation: {}".format(bool(evaluate_absent_slices)))
    print("  presence threshold     : {:.2f}".format(float(presence_threshold)))

    if not image_files:
        raise RuntimeError("No image_*.nii.gz found using %s" % image_pattern)

    label_names = get_label_names(adnet_name)
    if not label_names:
        raise ValueError("No label mapping configured for %s" % adnet_name)

    valid_names = [
        name for value, name in label_names.items()
        if value in test_label and name != "BG"
    ]
    class_dice = {name: [] for name in valid_names}
    class_presence_labels = {name: [] for name in valid_names}
    class_presence_scores = {name: [] for name in valid_names}
    class_absent_fp_area = {name: [] for name in valid_names}
    class_absent_fp_slice = {name: [] for name in valid_names}

    for scan_index, image_path in enumerate(image_files, start=1):
        label_path = image_path.replace("image_", "label_")
        if not os.path.isfile(label_path):
            print("[warn] label not found: {}".format(label_path))
            continue

        scan_id = os.path.basename(image_path).replace("image_", "").replace(".nii.gz", "")
        image_volume = sitk.GetArrayFromImage(sitk.ReadImage(image_path)).astype(np.float32)
        label_volume = sitk.GetArrayFromImage(sitk.ReadImage(label_path)).astype(np.int32)
        if image_volume.shape != label_volume.shape:
            raise ValueError(
                "Image/label shape mismatch scan {}: {} vs {}".format(
                    scan_id, image_volume.shape, label_volume.shape
                )
            )

        image_volume = resize_volume(image_volume, target_size, is_label=False)
        label_volume = resize_volume(label_volume, target_size, is_label=True).astype(np.int32)
        image_volume = (image_volume - image_volume.mean()) / (image_volume.std() + 1e-8)

        for label_value, label_name in label_names.items():
            if label_name == "BG" or label_value not in test_label:
                continue

            binary_label = (label_volume == label_value).astype(np.uint8)
            foreground_slices = np.where(binary_label.sum(axis=(1, 2)) > 0)[0]
            if len(foreground_slices) < 2:
                print("[warn] scan {} {} has fewer than two positive slices; skipped.".format(
                    scan_id, label_name
                ))
                continue

            support_z = int(foreground_slices[len(foreground_slices) // 2])
            support_image = torch.from_numpy(image_volume[support_z]).unsqueeze(0).unsqueeze(0).float().to(device)
            support_image = support_image.repeat(1, 3, 1, 1)
            support_mask = torch.from_numpy(binary_label[support_z].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

            support_images = [[support_image]]
            support_fg_mask = [[support_mask[0]]]
            support_bg_mask = [[1.0 - support_mask[0]]]

            if evaluate_absent_slices:
                query_slices = [z for z in range(binary_label.shape[0]) if z != support_z]
            else:
                query_slices = [int(z) for z in foreground_slices if int(z) != support_z]

            positive_dices = []
            local_absent_count = 0
            local_positive_count = 0

            for query_z in query_slices:
                query_image = torch.from_numpy(image_volume[query_z]).unsqueeze(0).unsqueeze(0).float().to(device)
                query_image = query_image.repeat(1, 3, 1, 1)

                query_logits, presence_score = predict_episode(
                    model,
                    support_images,
                    support_fg_mask,
                    support_bg_mask,
                    [query_image],
                    use_horizontal_flip_tta=use_horizontal_flip_tta,
                )
                prediction = query_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
                target = binary_label[query_z]
                is_present = int(target.sum() > 0)

                class_presence_labels[label_name].append(is_present)
                class_presence_scores[label_name].append(presence_score)

                if is_present:
                    local_positive_count += 1
                    positive_dices.append(dice_score_2d(prediction, target))
                else:
                    local_absent_count += 1
                    fp_area = float(prediction.mean())
                    class_absent_fp_area[label_name].append(fp_area)
                    class_absent_fp_slice[label_name].append(float(prediction.sum() > 0))

            if positive_dices:
                scan_dsc = float(np.mean(positive_dices))
                class_dice[label_name].append(scan_dsc)
                print(
                    "    [{:>3d}/{:<3d}] scan {} {:20s} DSC={:.4f} "
                    "positive_q={} absent_q={} support_z={}".format(
                        scan_index,
                        len(image_files),
                        scan_id,
                        label_name,
                        scan_dsc,
                        local_positive_count,
                        local_absent_count,
                        support_z,
                    )
                )

    result = {}
    all_scan_scores = []
    pooled_presence_labels = []
    pooled_presence_scores = []
    pooled_absent_fp_area = []
    pooled_absent_fp_slice = []

    print("\n  ---------- Standard positive-slice DSC ----------")
    for label_name in valid_names:
        scores = class_dice[label_name]
        if scores:
            mean_value = float(np.mean(scores))
            std_value = float(np.std(scores))
            result[label_name] = mean_value
            all_scan_scores.extend(scores)
            print("  {:20s}: mean DSC = {:.4f}, std = {:.4f} ({} scans)".format(
                label_name, mean_value, std_value, len(scores)
            ))
        else:
            result[label_name] = float("nan")
            print("  {:20s}: no valid scans".format(label_name))

    overall_dsc = float(np.mean(all_scan_scores)) if all_scan_scores else float("nan")
    print("  {:20s}: mean DSC = {:.4f}".format("Overall", overall_dsc))

    print("\n  ---------- Presence-aware reliability ----------")
    for label_name in valid_names:
        labels = class_presence_labels[label_name]
        scores = class_presence_scores[label_name]
        metrics = _presence_metrics(labels, scores, presence_threshold)
        fp_area = class_absent_fp_area[label_name]
        fp_slice = class_absent_fp_slice[label_name]
        pooled_presence_labels.extend(labels)
        pooled_presence_scores.extend(scores)
        pooled_absent_fp_area.extend(fp_area)
        pooled_absent_fp_slice.extend(fp_slice)

        print(
            "  {:20s}: AUROC={:.4f} Acc={:.4f} Sen={:.4f} Spe={:.4f} "
            "Brier={:.4f} absent-FP-area={:.6f} absent-FP-slice={:.4f} ({} slices)".format(
                label_name,
                metrics["auroc"],
                metrics["accuracy"],
                metrics["sensitivity"],
                metrics["specificity"],
                metrics["brier"],
                float(np.mean(fp_area)) if fp_area else float("nan"),
                float(np.mean(fp_slice)) if fp_slice else float("nan"),
                len(labels),
            )
        )

    pooled_metrics = _presence_metrics(
        pooled_presence_labels, pooled_presence_scores, presence_threshold
    )
    print(
        "  {:20s}: AUROC={:.4f} Acc={:.4f} Sen={:.4f} Spe={:.4f} "
        "Brier={:.4f} absent-FP-area={:.6f} absent-FP-slice={:.4f}".format(
            "Overall",
            pooled_metrics["auroc"],
            pooled_metrics["accuracy"],
            pooled_metrics["sensitivity"],
            pooled_metrics["specificity"],
            pooled_metrics["brier"],
            float(np.mean(pooled_absent_fp_area)) if pooled_absent_fp_area else float("nan"),
            float(np.mean(pooled_absent_fp_slice)) if pooled_absent_fp_slice else float("nan"),
        )
    )

    return result, overall_dsc, pooled_metrics


@torch.no_grad()
def eval_domain_2d(model, domain_name, data_dir, device, use_horizontal_flip_tta=True):
    if domain_name == "ISIC":
        dataset = DatasetISIC(datapath=data_dir, split="val")
        category_names = {0: "nevus", 1: "melanoma", 2: "seborrheic_keratosis"}
    elif domain_name == "Lung":
        dataset = DatasetLung(datapath=data_dir, split="val")
        category_names = {0: "lung"}
    else:
        raise ValueError("Unknown 2-D domain: %s" % domain_name)

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    class_dice = {name: [] for name in category_names.values()}

    for episode_index, batch in enumerate(loader, start=1):
        support_images_raw = batch["support_imgs"].to(device)
        support_masks_raw = batch["support_masks"].to(device)
        query_image = batch["query_img"].to(device)
        query_mask = batch["query_mask"].to(device)
        class_id = int(batch["class_id"].item())

        if support_images_raw.dim() == 4:
            support_images_raw = support_images_raw.unsqueeze(1)
        if support_masks_raw.dim() == 3:
            support_masks_raw = support_masks_raw.unsqueeze(1)
        elif support_masks_raw.dim() == 5 and support_masks_raw.shape[2] == 1:
            support_masks_raw = support_masks_raw[:, :, 0]

        shots = support_images_raw.shape[1]
        support_images = [[support_images_raw[:, shot] for shot in range(shots)]]
        support_fg = [[support_masks_raw[:, shot] for shot in range(shots)]]
        support_bg = [[1.0 - support_masks_raw[:, shot] for shot in range(shots)]]

        logits, _ = predict_episode(
            model,
            support_images,
            support_fg,
            support_bg,
            [query_image],
            use_horizontal_flip_tta=use_horizontal_flip_tta,
        )
        prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(bool)
        target = query_mask[0].cpu().numpy().astype(bool)
        score = dice_score_2d(prediction, target)
        class_dice[category_names.get(class_id, str(class_id))].append(score)

        if episode_index == 1 or episode_index % 50 == 0:
            print("    episode {:>4d}/{:<4d} latest DSC={:.4f}".format(
                episode_index, len(loader), score
            ))

    all_scores = []
    print("\n  ---------- Class summary ----------")
    for name, scores in class_dice.items():
        if scores:
            mean = float(np.mean(scores))
            std = float(np.std(scores))
            all_scores.extend(scores)
            print("  {:20s}: mean DSC = {:.4f}, std = {:.4f} ({} episodes)".format(
                name, mean, std, len(scores)
            ))
        else:
            print("  {:20s}: no valid episodes".format(name))
    overall = float(np.mean(all_scores)) if all_scores else float("nan")
    print("  {:20s}: mean DSC = {:.4f}".format("Overall", overall))
    return overall


@ex.automain
def main(_run, _config, _log):
    del _run, _log

    device = torch.device(
        "cuda:{}".format(_config["gpu_id"]) if torch.cuda.is_available() else "cpu"
    )
    checkpoint_path = _resolve_checkpoint(_config)

    print("========== PACR-Net Evaluation ==========")
    print("direction             : {}".format(_config.get("experiment_direction", "custom")))
    print("backbone              : ResNet-50 only")
    print("source                : {}".format(_config.get("source_dataset", "custom")))
    print("device                : {}".format(device))
    print("checkpoint            : {}".format(checkpoint_path))
    print("horizontal flip TTA   : {}".format(bool(_config.get("use_horizontal_flip_tta", True))))
    print("presence threshold    : {:.2f}".format(float(_config.get("presence_threshold", 0.5))))

    model = FewShotSeg(pretrained_path=checkpoint_path, cfg=_config["model"]).to(device)
    model.eval()

    summary = {}
    for domain_name in _config["eval_domains"]:
        domain_config = _config["path"][domain_name]
        data_dir = domain_config["data_dir"]
        print("\n============================================")
        print("Evaluating domain : {}".format(domain_name))
        print("Data directory    : {}".format(data_dir))

        if not data_dir or not os.path.exists(data_dir):
            print("[warn] data_dir not found; domain skipped.")
            continue

        if domain_name in _2D_DOMAINS:
            mean_dsc = eval_domain_2d(
                model,
                domain_name,
                data_dir,
                device,
                use_horizontal_flip_tta=bool(_config.get("use_horizontal_flip_tta", True)),
            )
        else:
            _, mean_dsc, _ = eval_domain(
                model=model,
                data_dir=data_dir,
                device=device,
                domain_name=domain_name,
                test_label=domain_config["test_label"],
                target_size=_resolve_target_size(domain_name, domain_config),
                presence_threshold=float(_config.get("presence_threshold", 0.5)),
                evaluate_absent_slices=bool(_config.get("evaluate_absent_slices", True)),
                use_horizontal_flip_tta=bool(_config.get("use_horizontal_flip_tta", True)),
            )
        summary[domain_name] = mean_dsc

    print("\n========== Final Standard-Protocol Summary ==========")
    if not summary:
        print("No domain was evaluated successfully.")
    else:
        for domain_name, score in summary.items():
            print("{:20s} mean DSC = {:.4f}".format(domain_name, score))
    return summary
