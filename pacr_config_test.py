"""Sacred configuration for PACR-Net evaluation (ResNet-50 only)."""

import glob
import itertools

import sacred
from sacred import Experiment
from sacred.utils import apply_backspaces_and_linefeeds


sacred.SETTINGS["CONFIG"]["READ_ONLY_CONFIG"] = False
sacred.SETTINGS.CAPTURE_MODE = "no"

ex = Experiment("PACRNetPRL_test")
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
    gpu_id = 0
    experiment_direction = "CT2MRI"
    source_dataset = "SABS"
    eval_domains = ["CHAOST2"]

    use_coco_init = True
    modelname = "dlfcn_res50"

    reload_model_path = ""
    checkpoint_root = "./checkpoints"
    snapshot_step = 40000

    # Presence-aware evaluation settings.
    presence_threshold = 0.50
    evaluate_absent_slices = True
    use_horizontal_flip_tta = True

    task = {"n_ways": 1, "n_shots": 1, "n_queries": 1}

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

    path = {
        "SABS": {
            "data_dir": "/root/rivermind-data/Geoproto-main/data/ABD/ABDOMEN_CT/sabs_CT_normalized",
            "test_label": [6, 2, 3, 1],
        },
        "CHAOST2": {
            "data_dir": "/root/rivermind-data/Geoproto-main/data/ABD/ABDOMEN_MR/chaos_MR_T2_normalized",
            "test_label": [1, 2, 3, 4],
        },
        "CARDIAC_bssFP": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Cardiac/bSSFP/cmr_bssFP_normalized",
            "test_label": [1, 2, 3],
        },
        "CARDIAC_LGE": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Cardiac/LGE/cmr_LGE_normalized",
            "test_label": [1, 2, 3],
        },
        "Prostate_NCI": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Prostate/NCI/NCI_normalized",
            "test_label": [1, 5, 6],
        },
        "Prostate_UCLH": {
            "data_dir": "/root/rivermind-data/SMT-Net/data/Prostate/UCLH/UCLH_normalized",
            "test_label": [1, 5, 6],
        },
        "ISIC": {"data_dir": "./Geoproto/data"},
        "Lung": {"data_dir": "/root/rivermind-data/SMT-Net/data"},
    }


@ex.named_config
def CT2MRI():
    experiment_direction = "CT2MRI"
    source_dataset = "SABS"
    eval_domains = ["CHAOST2"]


@ex.named_config
def MRI2CT():
    experiment_direction = "MRI2CT"
    source_dataset = "CHAOST2"
    eval_domains = ["SABS"]


@ex.named_config
def LGE2BSSFP():
    experiment_direction = "LGE2BSSFP"
    source_dataset = "CARDIAC_LGE"
    eval_domains = ["CARDIAC_bssFP"]


@ex.named_config
def BSSFP2LGE():
    experiment_direction = "BSSFP2LGE"
    source_dataset = "CARDIAC_bssFP"
    eval_domains = ["CARDIAC_LGE"]


@ex.named_config
def NCI2UCLH():
    experiment_direction = "NCI2UCLH"
    source_dataset = "Prostate_NCI"
    eval_domains = ["Prostate_UCLH"]


@ex.named_config
def UCLH2NCI():
    experiment_direction = "UCLH2NCI"
    source_dataset = "Prostate_UCLH"
    eval_domains = ["Prostate_NCI"]


@ex.config_hook
def force_resnet50(config, command_name, logger):
    del command_name, logger
    config["modelname"] = "dlfcn_res50"
    config["model"]["which_model"] = "dlfcn_res50"
    config["model"]["use_coco_init"] = config["use_coco_init"]
    return config
