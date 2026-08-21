"""Sacred configuration for PACR-Net training (ResNet-50 only).

Examples:
    python train.py with CT2MRI
    python train.py with MRI2CT
    python train.py with LGE2BSSFP
    python train.py with BSSFP2LGE
    python train.py with NCI2UCLH
    python train.py with UCLH2NCI

No FileStorageObserver is attached: training metrics are printed to the terminal
but no Sacred training log directory is created.  Checkpoints are written under
``checkpoint_root`` only.
"""

import glob
import itertools

import sacred
from sacred import Experiment
from sacred.utils import apply_backspaces_and_linefeeds


sacred.SETTINGS["CONFIG"]["READ_ONLY_CONFIG"] = False
sacred.SETTINGS.CAPTURE_MODE = "no"

ex = Experiment("PACRNetPRL_train")
ex.captured_out_filter = apply_backspaces_and_linefeeds

source_folders = [".", "./dataloaders", "./models", "./util"]
sources_to_save = list(
    itertools.chain.from_iterable(
        [glob.glob("%s/*.py" % folder) for folder in source_folders]
    )
)
for source_file in sources_to_save:
    ex.add_source_file(source_file)


@ex.config
def cfg():
    n_sv = 5000
    min_size = 200
    use_gt = False
    test_label = [6, 2, 3, 1]
    exclude_label = None

    seed = 1234
    gpu_id = 0
    num_workers = 6

    dataset = "SABS"
    experiment_direction = "CT2MRI"
    use_coco_init = True

    # Fixed by design. PACR-Net does not instantiate ResNet-101.
    modelname = "dlfcn_res50"
    warm_start_path = ""

    n_steps = 40000
    batch_size = 1
    ignore_label = 255
    print_interval = 100
    save_snapshot_every = 40000
    max_iters_per_load = 1000
    use_wce = True
    freeze_backbone_bn = True

    checkpoint_root = "./checkpoints"

    warmup_steps = 1000
    min_lr_ratio = 0.05
    gradient_clip_norm = 1.0

    # Segmentation losses.
    lambda_dice = 0.80
    lambda_tversky = 0.25
    lambda_boundary = 0.08
    lambda_deep_supervision = 0.20

    # Paper losses.
    lambda_counterfactual = 0.08
    lambda_presence = 0.25

    tversky_alpha = 0.30
    tversky_beta = 0.70
    tversky_gamma = 1.0

    # Do not directly supervise the calibrated branch: the main output already
    # contains PCS. Raw relation/refined supervision protects localisation.
    deep_supervision_weights = {
        "relation": 0.35,
        "refined": 0.65,
    }

    # Delayed auxiliary objectives: segmentation learns a stable localisation
    # map first, then presence and counterfactual robustness are introduced.
    presence_start_step = 1500
    presence_full_step = 8000
    counterfactual_start_step = 8000
    counterfactual_full_step = 16000

    model = {
        "use_coco_init": use_coco_init,
        "which_model": modelname,
        "relation": {
            "feat_dim": 256,
            "low_dim": 64,
            "relation_dim": 256,
            "topk": 8,
            "mask_threshold": 0.35,
            "adapter_strength": 0.15,
            "refine_hidden": 64,
        },
        "presence": {
            "hidden_dim": 64,
            "top_fraction": 0.02,
            "positive_bias": 2.0,
            "calibration_scale": 1.5,
            "neutral_threshold": 0.45,
            "max_suppression": 6.0,
            "detach_relation": True,
            "negative_dilation_kernel": 3,
            "negative_presence_weight": 0.75,
            "negative_suppression_weight": 0.25,
            "negative_top_fraction": 0.05,
        },
        "counterfactual": {
            "enabled": True,
            "style_strength": 0.20,
            "relation_weight": 1.0,
            "prediction_weight": 0.25,
            "presence_weight": 0.25,
            "detach_features": True,
        },
    }

    task = {"n_ways": 1, "n_shots": 1, "n_queries": 1}

    optim = {
        "name": "adamw",
        "lr": 2e-4,
        "backbone_lr_mult": 0.10,
        "head_lr_mult": 1.00,
        "warm_start_backbone_lr_mult": 0.05,
        "warm_start_head_lr_mult": 0.50,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 1e-4,
    }

    path = {
        "SABS": {
            "data_dir": "/root/rivermind-data/Geoproto-main/data/ABD/ABDOMEN_CT/sabs_CT_normalized"
        },
        "CHAOST2": {
            "data_dir": "/root/rivermind-data/Geoproto-main/data/ABD/ABDOMEN_MR/chaos_MR_T2_normalized"
        },
        "CARDIAC_bssFP": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Cardiac/bSSFP/cmr_bssFP_normalized"
        },
        "CARDIAC_LGE": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Cardiac/LGE/cmr_LGE_normalized"
        },
        "Prostate_NCI": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Prostate/NCI/NCI_normalized"
        },
        "Prostate_UCLH": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Prostate/UCLH/UCLH_normalized"
        },
    }


@ex.named_config
def CT2MRI():
    experiment_direction = "CT2MRI"
    dataset = "SABS"
    test_label = [6, 2, 3, 1]


@ex.named_config
def MRI2CT():
    experiment_direction = "MRI2CT"
    dataset = "CHAOST2"
    test_label = [1, 2, 3, 4]


@ex.named_config
def LGE2BSSFP():
    experiment_direction = "LGE2BSSFP"
    dataset = "CARDIAC_LGE"
    test_label = [1, 2, 3]


@ex.named_config
def BSSFP2LGE():
    experiment_direction = "BSSFP2LGE"
    dataset = "CARDIAC_bssFP"
    test_label = [1, 2, 3]


@ex.named_config
def NCI2UCLH():
    experiment_direction = "NCI2UCLH"
    dataset = "Prostate_NCI"
    test_label = [1, 5, 6]


@ex.named_config
def UCLH2NCI():
    experiment_direction = "UCLH2NCI"
    dataset = "Prostate_UCLH"
    test_label = [1, 5, 6]


@ex.config_hook
def force_resnet50(config, command_name, logger):
    del command_name, logger
    config["modelname"] = "dlfcn_res50"
    config["model"]["which_model"] = "dlfcn_res50"
    config["model"]["use_coco_init"] = config["use_coco_init"]
    return config
