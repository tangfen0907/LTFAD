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
from utils.config import build_solver_config, normalize_threshold_sweep
from utils.score import (
    normalize_horizon_score_reduction,
    normalize_variable_score_reduction,
)


warnings.filterwarnings("ignore")


BASE_CONFIG = {
    "seed": 42,
    "mode": "train",
    "device": "cuda",
    "use_gpu": True,
    "enable_tf32": False,
    "cudnn_benchmark": True,
    "deterministic": False,
    "num_workers": 0,
    "pin_memory": True,
    "log_to_file": True,
    "dataset": "Genesis",
    "data_path": "",
    "index": 0,
    "input_c": 0,
    "win_size": 20,
    "pred_len": 1,
    "step": 1,
    "batch_size": 256,
    "num_epochs": 10,
    "lr": 0.0002,
    "anormly_ratio": 0.995,
    "threshold_sweep": None,
    "threshold_source": "train",
    "dense_channels": 64,
    "dilated_channels": 64,
    "dense_kernel_t": 0,
    "dilated_kernel_t": 0,
    "dilation_t": 2,
    "mask_ratio": 0.05,
    "agreement_weight": 1,
    "horizon_score_reduction": "mean",
    "variable_score_reduction": "max",
    "dropout": 0.1,
    "activation": "relu",
    "model_save_path": "checkpoints",
    "checkpoint_name": "",
    "result_root": "result",
    "train_only": False,
}


COMMON_PROFILE = {
    "batch_size": 256,
    "step": 1,
    "pred_len": 1,
    "dense_channels": 64,
    "dilated_channels": 64,
    "dense_kernel_t": 0,
    "dilated_kernel_t": 0,
    "mask_ratio": 0.0,
    "agreement_weight": 1,
    "horizon_score_reduction": "mean",
    "variable_score_reduction": "top3_mean",
}


def profile(dataset, data_path=None, **overrides):
    cfg = dict(COMMON_PROFILE)
    cfg.update({"dataset": dataset, "data_path": data_path or dataset})
    cfg.update(overrides)
    return cfg


DATASET_PROFILES = {
    "SVDB": profile("SVDB", win_size=10, anormly_ratio=0.991, num_epochs=5, dilation_t=2),
    "WADI": profile("WaDi", win_size=10, anormly_ratio=0.997, num_epochs=10, dilation_t=2),
    "PUMP": profile(
        "PUMP",
        win_size=10,
        anormly_ratio=0.999,
        num_epochs=10,
        dilation_t=2,
        variable_score_reduction="top3_mean",
    ),
    "MSL": profile("MSL", win_size=10, anormly_ratio=0.987, num_epochs=10, dilation_t=2),
    "HAI": profile("HAI", win_size=10, anormly_ratio=0.994, num_epochs=5, dilation_t=2),
    "GECCO": profile("GECCO", win_size=20, anormly_ratio=0.995, num_epochs=10, dilation_t=4),
    "GENESIS": profile("Genesis", win_size=10, anormly_ratio=0.95, num_epochs=20, dilation_t=4),
    "SMAP": profile("SMAP", win_size=20, anormly_ratio=0.975, num_epochs=20, dilation_t=4),
    "SKAB": profile(
        "SKAB",
        win_size=30,
        batch_size=256,
        anormly_ratio=0.998,
        num_epochs=15,
        dilation_t=6,
        variable_score_reduction="max",
    ),
    "SMD": profile("SMD", win_size=20, anormly_ratio=0.998, num_epochs=5, dilation_t=4),
    "PSM": profile("PSM", win_size=20, anormly_ratio=0.979, num_epochs=10, dilation_t=4),
    "SWAT": profile("SWaT", data_path="SWAT", win_size=10, anormly_ratio=0.999, num_epochs=5, dilation_t=2),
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
        elif text == "================ RFPD-AD Hyperparameters ===============":
            self.in_hyperparameters = True
            should_write = True
        elif text.startswith("========== RFPD-AD prediction-discrepancy evaluation"):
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


def set_seed(seed, deterministic=False):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(bool(deterministic))
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="RFPD-AD: Receptive-Field Prediction Discrepancy for Anomaly Detection."
    )

    parser.add_argument("--dataset", type=str, default=BASE_CONFIG["dataset"])
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--input_c", type=int, default=None)
    parser.add_argument("--mode", type=str, default=None, choices=["train", "test"])

    parser.add_argument("--win_size", type=int, default=None)
    parser.add_argument("--pred_len", type=int, default=None)
    parser.add_argument("--step", type=int, default=None)

    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--lr", "--learning_rate", dest="lr", type=float, default=None)
    parser.add_argument("--anormly_ratio", type=float, default=None)
    parser.add_argument("--threshold_sweep", type=str, default=None)
    parser.add_argument("--threshold_source", type=str, default=None, choices=["train"])

    parser.add_argument("--dense_channels", "--dense_kernels", dest="dense_channels", type=int, default=None)
    parser.add_argument("--dilated_channels", "--dilated_kernels", dest="dilated_channels", type=int, default=None)
    parser.add_argument("--dense_kernel_t", type=int, default=None)
    parser.add_argument("--dilated_kernel_t", type=int, default=None)
    parser.add_argument("--dilation_t", type=int, default=None)
    parser.add_argument("--mask_ratio", type=float, default=None)
    parser.add_argument("--agreement_weight", type=float, default=None)
    parser.add_argument("--horizon_score_reduction", type=str, default=None, choices=["last", "mean", "max"])
    parser.add_argument(
        "--variable_score_reduction",
        type=str,
        default=None,
        choices=["max", "top1", "top1_mean", "mean", "top3_mean", "top5_mean"],
    )

    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--activation", type=str, default=None, choices=["relu", "gelu"])

    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--pin_memory", type=str2bool, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--use_gpu", type=str2bool, default=None)
    parser.add_argument("--enable_tf32", type=str2bool, default=None)
    parser.add_argument("--cudnn_benchmark", type=str2bool, default=None)
    parser.add_argument("--deterministic", type=str2bool, default=None)
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--model_save_path", type=str, default=None)
    parser.add_argument("--checkpoint_name", type=str, default=None)
    parser.add_argument("--result_root", type=str, default=None)
    parser.add_argument("--result_csv_path", type=str, default=None)
    parser.add_argument("--log_to_file", type=str2bool, default=None)
    parser.add_argument("--train_only", type=str2bool, default=None)
    return parser


def _dataset_profile(dataset):
    key = str(dataset).strip().upper()
    return dict(DATASET_PROFILES.get(key, {}))


def _effective_dense_kernel(config):
    return int(config["win_size"])


def _default_checkpoint_name(config, include_timestamp=False):
    dataset = str(config["dataset"])
    stem = (
        f"rfpd_{dataset}_N{int(config['win_size'])}_H{int(config['pred_len'])}_"
        f"m{int(config['dense_channels'])}_n{int(config['dilated_channels'])}_"
        f"dil{int(config['dilation_t'])}_mask{float(config['mask_ratio']):g}"
    )
    if include_timestamp:
        stem = f"{stem}_{time.strftime('%Y%m%d_%H%M%S', time.localtime())}"
    return f"{stem}.pt"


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
        "pred_len",
        "step",
        "batch_size",
        "num_epochs",
        "lr",
        "anormly_ratio",
        "threshold_sweep",
        "threshold_source",
        "dense_channels",
        "dilated_channels",
        "dense_kernel_t",
        "dilated_kernel_t",
        "dilation_t",
        "mask_ratio",
        "agreement_weight",
        "horizon_score_reduction",
        "variable_score_reduction",
        "dropout",
        "activation",
        "num_workers",
        "pin_memory",
        "device",
        "use_gpu",
        "enable_tf32",
        "cudnn_benchmark",
        "deterministic",
        "seed",
        "model_save_path",
        "checkpoint_name",
        "result_root",
        "result_csv_path",
        "log_to_file",
        "train_only",
    ]:
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    config["threshold_sweep"] = normalize_threshold_sweep(config.get("threshold_sweep"))
    config["horizon_score_reduction"] = normalize_horizon_score_reduction(
        config.get("horizon_score_reduction", "mean")
    )
    config["variable_score_reduction"] = normalize_variable_score_reduction(
        config.get("variable_score_reduction", "max")
    )

    if not config["data_path"]:
        config["data_path"] = config["dataset"]
    if not bool(config["use_gpu"]):
        config["device"] = "cpu"

    config["result_dir"] = os.path.join(config["result_root"], str(config["data_path"]))
    config["log_path"] = os.path.join(config["result_dir"], f"{config['data_path']}.log")
    if not config.get("result_csv_path"):
        config["result_csv_path"] = os.path.join(config["result_dir"], f"{config['data_path']}.csv")
    config["threshold_quantile"] = config["anormly_ratio"]
    config["threshold"] = "computed from train scores"
    config["effective_dense_kernel_t"] = _effective_dense_kernel(config)

    if args.model_save_path is None:
        config["model_save_path"] = os.path.join(config["result_dir"], "checkpoints")
    if not config.get("checkpoint_name") and config["mode"] == "train":
        config["checkpoint_name"] = _default_checkpoint_name(config, include_timestamp=True)

    return build_solver_config(config)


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
    set_seed(config["seed"], deterministic=config.get("deterministic", False))

    if config["log_to_file"]:
        os.makedirs(config["result_dir"], exist_ok=True)
        sys.stdout = SummaryLogger(config["log_path"], stream=sys.stdout)
        sys.stderr = SummaryLogger(config["log_path"], stream=sys.stderr)

    print("\n\n")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    print("================ RFPD-AD Hyperparameters ===============")
    for key, value in sorted(config.items()):
        print(f"{key}: {value}")

    return run(config)


if __name__ == "__main__":
    main()
