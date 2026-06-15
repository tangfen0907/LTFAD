import argparse
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
from torch.backends import cudnn

from solver import Solver
from utils.config import (
)
from utils.score import normalize_variable_score_reduction


warnings.filterwarnings("ignore")


BASE_CONFIG = {'seed': 42,
 'mode': 'train',
 'device': 'cuda',
 'use_gpu': True,
 'enable_tf32': False,
 'cudnn_benchmark': False,
 'num_workers': 0,
 'pin_memory': True,
 'log_to_file': True,
 'dataset': 'PUMP',
 'data_path': '',
 'index': 0,
 'input_c': 0,
 'win_size': 20,
 'step': 1,
 'batch_size': 128,
 'num_epochs': 10,
 'pretrain_encoder_epochs': 5,
 'lr': 0.0002,
 'anormly_ratio': 0.95,
 'threshold_sweep': None,
 'threshold_source': 'train',
 'embed_dim': 128,
 'dropout': 0.1,
 'activation': 'relu',
 'recon_hidden_dim': 0,
 'prototype_k': 60,
'prototype_top_k': 1,
'flatten_conv_channels': 0,
'prototype_mode': 'flatten',
'prototype_init_mode': 'random',
 'flatten_use_half_context': False,
 'local_loss_weight': 1.0,
 'prototype_loss_weight': 1.0,
 'prototype_consistency_weight': 1.0,
 'ap_loss_weight': 1.0,
 'ap_temperature': 1.0,
 'variable_score_reduction': 'max',
 'model_save_path': 'checkpoints',
 'checkpoint_name': '',
 'result_root': 'result',
 'collapse_eps': 1e-06,
 'train_only': False}


COMMON_PROFILE = {
    "batch_size": 128,
    "step": 1,
    "prototype_top_k": 3,
    "flatten_conv_channels": 64,
    "pretrain_encoder_epochs": 0,
}


def profile(dataset, data_path=None, **overrides):
    cfg = dict(COMMON_PROFILE)
    cfg.update({"dataset": dataset, "data_path": data_path or dataset})
    cfg.update(overrides)
    return cfg


DATASET_PROFILES = {
    "SVDB": profile("SVDB", win_size=10, batch_size=256, anormly_ratio=0.991, prototype_k=50, num_epochs=5),
    "WADI": profile("WaDi", win_size=10, anormly_ratio=0.997, prototype_k=80, num_epochs=10),
    "PUMP": profile(
        "PUMP",
        win_size=10,
        anormly_ratio=0.999,
        prototype_k=120,
        prototype_top_k=3,
        num_epochs=10,
        pretrain_encoder_epochs=2,
        flatten_conv_channels=64,
        prototype_consistency_weight=1.0,
        ap_loss_weight=0.0,
        variable_score_reduction="top3_mean",
    ),
    "MSL": profile("MSL", win_size=10, anormly_ratio=0.987, prototype_k=100, num_epochs=10),
    "HAI": profile("HAI", win_size=10, anormly_ratio=0.994, prototype_k=50, num_epochs=5, pretrain_encoder_epochs=3),
    "GECCO": profile("GECCO", win_size=10, anormly_ratio=0.995, prototype_k=50, num_epochs=10),
    "SMAP": profile("SMAP", win_size=20, anormly_ratio=0.975, prototype_k=100, num_epochs=5),
    "SKAB": profile("SKAB", win_size=30, batch_size=256, anormly_ratio=0.998, prototype_k=120, prototype_top_k=1, flatten_conv_channels=64, num_epochs=15, pretrain_encoder_epochs=5, ap_loss_weight=0.003, variable_score_reduction="max"),
    "SMD": profile("SMD", win_size=20, anormly_ratio=0.998, prototype_k=50, num_epochs=5),
    "PSM": profile("PSM", win_size=20, anormly_ratio=0.979, prototype_k=80, num_epochs=10, flatten_conv_channels=96),
    "SWAT": profile("SWaT", data_path="SWAT", win_size=10, anormly_ratio=0.999, prototype_k=50, num_epochs=5),
}

def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"invalid bool value: {value}")


class SummaryLogger:
    SUMMARY_PREFIXES = (
        "train score min/max/mean/std:",
        "test score min/max/mean/std:",
        "normal score mean/median:",
        "abnormal score mean/median:",
        "z_local std:",
        "z_proto std:",
        "threshold_sweep:",
        "anormly_ratio:",
        "Threshold:",
        "PA F-score:",
        "Raw Accuracy",
        "PA  Accuracy",
        "pa_accuracy",
        "pa_precision",
        "pa_recall",
        "pa_f_score",
        "MCC_score",
        "Affiliation precision",
        "Affiliation recall",
        "R_AUC_ROC",
        "R_AUC_PR",
        "VUS_ROC",
        "VUS_PR",
        "[Result]",
        "Scoring train:",
        "Scoring test:",
    )

    def __init__(self, filename, stream):
        self.terminal = stream
        self.filename = filename
        self.buffer = ""
        self.in_hyperparameters = False

    def write(self, message):
        self.terminal.write(message)
        for char in message or "":
            if char in "\r\n":
                self._write_summary_line(self.buffer)
                self.buffer = ""
            else:
                self.buffer += char

    def _write_summary_line(self, line):
        text = line.strip()
        if not text:
            return

        should_write = False
        if len(text) == 19 and text[4] == "-" and text[7] == "-" and text[10] == " ":
            should_write = True
        elif text == "================ Pointwise Prototype Hyperparameters ===============":
            self.in_hyperparameters = True
            should_write = True
        elif text.startswith("========== Pointwise ") and " reconstruction evaluation" in text:
            self.in_hyperparameters = False
            should_write = True
        elif text.startswith("================"):
            self.in_hyperparameters = False
        elif self.in_hyperparameters and ":" in text:
            should_write = True
        elif text.startswith(("Scoring train:", "Scoring test:")):
            should_write = "100%" in text
        elif text.startswith(self.SUMMARY_PREFIXES):
            should_write = True

        if should_write:
            with open(self.filename, "a+", encoding="utf-8") as log:
                log.write(text + "\n")

    def flush(self):
        self.terminal.flush()


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Pointwise flatten prototype last-point reconstruction."
    )

    parser.add_argument("--dataset", type=str, default=BASE_CONFIG["dataset"])
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--input_c", type=int, default=None)
    parser.add_argument("--mode", type=str, default=None, choices=["train", "test"])

    parser.add_argument("--win_size", type=int, default=None)
    parser.add_argument("--step", type=int, default=None)

    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_epochs", "--pretrain_max_epochs", dest="num_epochs", type=int, default=None)
    parser.add_argument("--pretrain_encoder_epochs", type=int, default=None)
    parser.add_argument("--lr", "--learning_rate", dest="lr", type=float, default=None)
    parser.add_argument("--anormly_ratio", type=float, default=None)
    parser.add_argument("--threshold_sweep", type=str, default=None)
    parser.add_argument("--threshold_source", type=str, default=None, choices=["train", "train_test", "combined"])

    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--activation", type=str, default=None, choices=["relu", "gelu"])
    parser.add_argument("--recon_hidden_dim", type=int, default=None)
    parser.add_argument("--prototype_k", type=int, default=None)
    parser.add_argument("--prototype_top_k", type=int, default=None)
    parser.add_argument("--prototype_mode", type=str, default=None, choices=["flatten", "per_variable", "joint"])
    parser.add_argument("--flatten_conv_channels", type=int, default=None)
    parser.add_argument("--flatten_use_half_context", type=str2bool, default=None)
    parser.add_argument("--prototype_init_mode", type=str, default=None, choices=["random", "kmeans"])

    parser.add_argument("--local_loss_weight", type=float, default=None)
    parser.add_argument("--prototype_loss_weight", type=float, default=None)
    parser.add_argument("--prototype_consistency_weight", type=float, default=None)
    parser.add_argument("--ap_loss_weight", type=float, default=None)
    parser.add_argument("--ap_temperature", type=float, default=None)
    parser.add_argument(
        "--variable_score_reduction",
        type=str,
        default=None,
        choices=["max", "top1", "top1_mean", "top2_mean", "top3_mean", "top5_mean", "mean"],
    )

    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--pin_memory", type=str2bool, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--use_gpu", type=str2bool, default=None)
    parser.add_argument("--enable_tf32", type=str2bool, default=None)
    parser.add_argument("--cudnn_benchmark", type=str2bool, default=None)
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--model_save_path", type=str, default=None)
    parser.add_argument("--checkpoint_name", type=str, default=None)
    parser.add_argument("--result_root", type=str, default=None)
    parser.add_argument("--collapse_eps", type=float, default=None)
    parser.add_argument("--log_to_file", type=str2bool, default=None)
    parser.add_argument("--train_only", type=str2bool, default=None)
    return parser


def _dataset_profile(dataset):
    key = str(dataset).strip().upper()
    return dict(DATASET_PROFILES.get(key, {}))


def _default_checkpoint_name(config, include_timestamp=False):
    dataset = str(config["dataset"])
    prototype_k = int(config["prototype_k"])
    prototype_top_k = int(config.get("prototype_top_k", 3))
    topk_suffix = "" if prototype_top_k == 3 else f"_top{prototype_top_k}"
    channels = int(config.get("flatten_conv_channels", 0) or 0)
    stem = (
        f"pointwise_{dataset}_proto_flatten_last_shared_"
        f"c{channels}_k{prototype_k}{topk_suffix}"
    )
    if include_timestamp:
        stem = f"{stem}_{time.strftime('%Y%m%d_%H%M%S', time.localtime())}"
    return f"{stem}.pt"


def _validate_mainline_legacy_args(config):
    threshold_source = str(config.get("threshold_source", "train")).strip().lower()
    if threshold_source == "combined":
        threshold_source = "train_test"
    if threshold_source != "train":
        raise ValueError("clear mainline computes thresholds from train scores only; use threshold_source=train.")
    config["threshold_source"] = "train"

    prototype_mode = str(config.get("prototype_mode", "flatten")).strip().lower()
    if prototype_mode != "flatten":
        raise ValueError("clear mainline supports only prototype_mode=flatten.")
    config["prototype_mode"] = "flatten"

    prototype_init_mode = str(config.get("prototype_init_mode", "random")).strip().lower()
    if prototype_init_mode != "random":
        raise ValueError("clear mainline supports only prototype_init_mode=random.")
    config["prototype_init_mode"] = "random"

    if bool(config.get("flatten_use_half_context", False)):
        raise ValueError("clear mainline supports only flatten_use_half_context=False.")
    config["flatten_use_half_context"] = False


def parse_threshold_sweep(value):
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        values = value
    else:
        values = str(value).split(",")
    ratios = []
    for raw in values:
        text = str(raw).strip()
        if not text:
            continue
        ratio = float(text)
        if ratio < 0.0 or ratio > 1.0:
            raise ValueError(f"threshold_sweep ratio must be between 0 and 1: {ratio}")
        ratios.append(round(ratio, 3))
    if not ratios:
        return None
    return sorted(dict.fromkeys(ratios))


def build_runtime_config(args):
    config = dict(BASE_CONFIG)
    profile = _dataset_profile(args.dataset)
    config.update(profile)
    if "dataset" not in profile:
        config["dataset"] = args.dataset

    for key in [
        "data_path",
        "index",
        "input_c",
        "mode",
        "win_size",
        "step",
        "batch_size",
        "num_epochs",
        "pretrain_encoder_epochs",
        "lr",
        "anormly_ratio",
        "threshold_sweep",
        "threshold_source",
        "embed_dim",
        "dropout",
        "activation",
        "recon_hidden_dim",
        "prototype_k",
        "prototype_top_k",
        "prototype_mode",
        "flatten_conv_channels",
        "prototype_init_mode",
        "local_loss_weight",
        "prototype_loss_weight",
        "prototype_consistency_weight",
        "ap_loss_weight",
        "ap_temperature",
        "variable_score_reduction",
        "num_workers",
        "pin_memory",
        "device",
        "use_gpu",
        "enable_tf32",
        "cudnn_benchmark",
        "seed",
        "model_save_path",
        "checkpoint_name",
        "result_root",
        "collapse_eps",
        "log_to_file",
        "train_only",
    ]:
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    config["threshold_sweep"] = parse_threshold_sweep(config.get("threshold_sweep"))
    _validate_mainline_legacy_args(config)

    if not config["data_path"]:
        config["data_path"] = config["dataset"]
    if not bool(config["use_gpu"]):
        config["device"] = "cpu"

    config["local_loss_weight"] = max(0.0, float(config.get("local_loss_weight", 1.0) or 0.0))
    config["prototype_loss_weight"] = max(0.0, float(config.get("prototype_loss_weight", 1.0) or 0.0))
    config["prototype_consistency_weight"] = max(
        0.0,
        float(config.get("prototype_consistency_weight", 1.0) or 0.0),
    )
    config["ap_loss_weight"] = max(0.0, float(config.get("ap_loss_weight", 1.0) or 0.0))
    config["ap_temperature"] = max(1e-6, float(config.get("ap_temperature", 1.0) or 1.0))
    config["variable_score_reduction"] = normalize_variable_score_reduction(
        config.get("variable_score_reduction", "max")
    )

    configured_flatten_channels = int(config.get("flatten_conv_channels", 0) or 0)
    config["flatten_conv_channels"] = (
        configured_flatten_channels
        if configured_flatten_channels > 0
        else max(1, int(config["embed_dim"]) // 2)
    )
    config["prototype_top_k"] = min(
        max(1, int(config.get("prototype_top_k", 3) or 3)),
        int(config["prototype_k"]),
    )
    config["batch_size"] = int(config["batch_size"])
    config["result_dir"] = os.path.join(config["result_root"], str(config["data_path"]))
    config["log_path"] = os.path.join(config["result_dir"], f"{config['data_path']}.log")
    config["result_csv_path"] = os.path.join(config["result_dir"], f"{config['data_path']}.csv")
    config["threshold_quantile"] = config["anormly_ratio"]
    config["threshold"] = "computed from train scores"
    if args.model_save_path is None:
        config["model_save_path"] = os.path.join(config["result_dir"], "checkpoints")
    if not config.get("checkpoint_name") and config["mode"] == "train":
        config["checkpoint_name"] = _default_checkpoint_name(config, include_timestamp=True)

    return config


def run(config):
    cudnn.benchmark = bool(config["cudnn_benchmark"])
    os.makedirs(config["model_save_path"], exist_ok=True)

    solver = Solver(config)
    if config["mode"] == "train":
        solver.train()
        if not bool(config.get("train_only", False)):
            solver.test(load_model=False)
    else:
        solver.test(load_model=True)
    return solver


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    config = build_runtime_config(args)
    set_seed(config["seed"])

    if config["log_to_file"]:
        os.makedirs(config["result_dir"], exist_ok=True)
        sys.stdout = SummaryLogger(config["log_path"], stream=sys.stdout)
        sys.stderr = SummaryLogger(config["log_path"], stream=sys.stderr)

    print("\n\n")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    print("================ Pointwise Prototype Hyperparameters ===============")
    for key, value in sorted(config.items()):
        print(f"{key}: {value}")

    return run(config)


if __name__ == "__main__":
    main()
