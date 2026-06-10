import argparse
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
from torch.backends import cudnn

from algorithm import Algorithm


warnings.filterwarnings("ignore")


BASE_CONFIG = {
    # Runtime
    "seed": 42,
    "mode": "train",
    "device": "cuda",
    "use_gpu": True,
    "enable_tf32": False,
    "cudnn_benchmark": False,
    "num_workers": 0,
    "pin_memory": True,
    "log_to_file": True,

    # Data
    "dataset": "PUMP",
    "data_path": "",
    "index": 0,
    "input_c": 0,

    # Window length used by both the data loader and the prototype encoder.
    "win_size": 20,
    "step": 1,

    # Training
    "batch_size": 256,
    "num_epochs":10,
    "pretrain_encoder_epochs": 5,
    "lr": 2e-4,
    "anormly_ratio": 0.95,
    "threshold_source": "train",
    "train_test_anormly_ratio": 0.95,

    # Pointwise encoder
    "embed_dim": 128,
    "dropout": 0.1,
    "activation": "relu",
    "recon_hidden_dim": 0,
    "prototype_k":60,
     # yaunxingxuanze
    "prototype_top_k": 3,
    "prototype_mode": "flatten",
    # 0 derives C from embed_dim // 2, so embed_dim=128 gives C=64 and 2C=128.
    "flatten_conv_channels": 0,
    "flatten_use_half_context": False,
    "prototype_weight_mode": "temperature", #"learned_linear" "temperature"
    "prototype_weight_temperature": 0.05,
    "prototype_init_mode": "random",
    # optional kmeans initialization settings
    "prototype_kmeans_n_init": 5,
    "prototype_kmeans_max_iter": 100,
    "prototype_kmeans_sample_ratio": 1.0,
    "prototype_kmeans_backend": "torch_chunked",
    "prototype_kmeans_chunk_size": 50000,
    "local_loss_weight": 1.0,
    "prototype_loss_weight": 1.0,
    "prototype_consistency_weight": 0.0,
    "ap_loss_weight": 0.001,
    "ap_loss_mode": "prototype_anchor",
    "ap_temperature": 1.0,
    "apn_loss_weight": 0.0,
    "apn_pos_margin": 0.1,
    "apn_neg_margin": 1.0,
    "apn_positive_offset": 1,
    "prototype_hub_loss_weight": 0.0,
    "prototype_hub_cap": 0.5,
    "prototype_hub_temperature": 0.1,
    "score_source": "diff",
    "score_agg": "max",
    "eval_score_agg": None,

    # Artifacts
    "model_save_path": "checkpoints",
    "checkpoint_name": "",
    "result_root": "result",
    "collapse_eps": 1e-6,
}


DATASET_PROFILES = {
    # Local window settings follow the earlier TTSAD local view lengths.
    "DODGERS": {
        "dataset": "Dodgers",
        "data_path": "Dodgers",
        "batch_size": 128,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.938,
        "threshold_source": "train",
        "prototype_k": 50,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 10,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
    },
    "ECG": {
        "dataset": "ECG",
        "data_path": "ECG",
        "batch_size": 256,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.990,
        "threshold_source": "train",
        "prototype_k": 50,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 5,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
    },
    "NAB": {
        "dataset": "NAB",
        "data_path": "NAB",
        "batch_size": 128,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.997,
        "threshold_source": "train",
        "prototype_k": 50,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 10,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
    },
    "SENSORSCOPE": {
        "dataset": "SensorScope",
        "data_path": "SensorScope",
        "batch_size": 128,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.957,
        "threshold_source": "train",
        "prototype_k": 50,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 10,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
    },
    "SVDB": {
        "dataset": "SVDB",
        "data_path": "SVDB",
        "batch_size": 256,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.990,
        "threshold_source": "train",
        "prototype_k": 50,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 5,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
    },
    "WADI": {
        "dataset": "WaDi",
        "data_path": "WaDi",
        "batch_size": 128,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.997,
        "threshold_source": "train",
        "prototype_k": 80,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 10,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "top3_mean",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.005,
        "ap_temperature": 1.0,
    },
    "PUMP": {
        "dataset": "PUMP",
        "data_path": "PUMP",
        "batch_size": 128,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.999,
        "threshold_source": "train",
        "prototype_k": 80,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 10,
        "pretrain_encoder_epochs": 2,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "top2_mean",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
    },
    "MSL": {
        "dataset": "MSL",
        "data_path": "MSL",
        "batch_size": 128,
        "win_size": 10,
        "step": 1,
        "anormly_ratio": 0.986,
        "threshold_source": "train",
        "prototype_k": 100,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "temperature",
        "prototype_weight_temperature": 0.05,
        "prototype_init_mode": "random",
        "num_epochs": 10,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
        "prototype_hub_loss_weight": 0.0,
    },
    "HAI": {
        "dataset": "HAI",
        "data_path": "HAI",
        "win_size": 10,
        "anormly_ratio": 0.995,
    },
    "GECCO": {
        "dataset": "GECCO",
        "data_path": "GECCO",
        "win_size": 10,
        "anormly_ratio": 0.97,
    },
    "GENESIS": {
        "dataset": "Genesis",
        "data_path": "Genesis",
        "win_size": 20,
        "batch_size": 128,
        "anormly_ratio": 0.999,
        "threshold_source": "train",
        "prototype_k": 50,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 20,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 0.5,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "max",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.0005,
        "ap_temperature": 1.0,
    },
    "SMAP": {
        "dataset": "SMAP",
        "data_path": "SMAP",
        "batch_size": 128,
        "win_size": 20,
        "step": 1,
        "anormly_ratio": 0.975,
        "threshold_source": "train",
        "prototype_k": 100,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 5,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.1,
       
        "prototype_hub_loss_weight": 0.0,
        "prototype_hub_cap": 0.5,
        "prototype_hub_temperature": 0.1,
        "score_agg": "max",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
    },
    "SKAB": {
        "dataset": "SKAB",
        "data_path": "SKAB",
        "batch_size": 128,
        "win_size": 20,
        "step": 1,
        "anormly_ratio": 0.996,
        "threshold_source": "train",
        "prototype_k": 80,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 64,
        "num_epochs": 20,
        "pretrain_encoder_epochs": 5,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.1,
        "prototype_init_mode": "random",
        "score_agg": "top2_mean",
        "eval_score_agg": "max",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.001,
        "ap_temperature": 1.0,
        "prototype_hub_loss_weight": 0.0,
        "prototype_weight_mode": "temperature", #"learned_linear" "temperature"
        "prototype_weight_temperature": 0.02,
    },
    "SMD": {
        "dataset": "SMD",
        "data_path": "SMD",
        "win_size": 20,
        "anormly_ratio": 0.995,
    },
    # Available in the dataset folder; not in the original result-log list.
    "PSM": {
        "dataset": "PSM",
        "data_path": "PSM",
        "batch_size": 128,
        "win_size": 20,
        "step": 1,
        "anormly_ratio": 0.979,
        "threshold_source": "train",
        "prototype_k": 80,
        "prototype_top_k": 3,
        "prototype_mode": "flatten",
        "flatten_conv_channels": 96,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "num_epochs": 10,
        "pretrain_encoder_epochs": 0,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.0,
        "score_agg": "top3_mean",
        "eval_score_agg": "top3_mean",
        "ap_loss_mode": "prototype_anchor",
        "ap_loss_weight": 0.003,
        "ap_temperature": 1.0,
        "prototype_hub_loss_weight": 0.0,
    },
    "SWAT": {
        "dataset": "SWaT",
        "data_path": "SWAT",
        "win_size": 10,
        "anormly_ratio": 0.995,
    },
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
        "threshold_source:",
        "anormly_ratio:",
        "Threshold:",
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
        description="Pointwise local prototype last-point reconstruction with dataset profiles."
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
    parser.add_argument("--threshold_source", type=str, default=None, choices=["train", "train_test", "combined"])
    parser.add_argument("--train_test_anormly_ratio", type=float, default=None)

    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--activation", type=str, default=None, choices=["relu", "gelu"])
    parser.add_argument("--recon_hidden_dim", type=int, default=None)
    parser.add_argument("--prototype_k", type=int, default=None)
    parser.add_argument("--prototype_top_k", type=int, default=None)
    parser.add_argument(
        "--prototype_mode",
        type=str,
        default=None,
        choices=["flatten"],
    )
    parser.add_argument("--flatten_conv_channels", type=int, default=None)
    parser.add_argument("--flatten_use_half_context", type=str2bool, default=None)
    parser.add_argument(
        "--prototype_weight_mode",
        type=str,
        default=None,
        choices=[
            "learned_linear",
            "temperature",
        ],
    )
    parser.add_argument("--prototype_weight_temperature", type=float, default=None)
    parser.add_argument(
        "--prototype_init_mode",
        type=str,
        default=None,
        choices=["random", "kmeans"],
    )
    parser.add_argument("--prototype_kmeans_n_init", type=int, default=None)
    parser.add_argument("--prototype_kmeans_max_iter", type=int, default=None)
    parser.add_argument("--prototype_kmeans_sample_ratio", type=float, default=None)
    parser.add_argument(
        "--prototype_kmeans_backend",
        type=str,
        default=None,
        choices=["sklearn", "torch_chunked"],
    )
    parser.add_argument("--prototype_kmeans_chunk_size", type=int, default=None)
    parser.add_argument("--local_loss_weight", type=float, default=None)
    parser.add_argument("--prototype_loss_weight", type=float, default=None)
    parser.add_argument("--prototype_consistency_weight", type=float, default=None)
    parser.add_argument("--ap_loss_weight", type=float, default=None)
    parser.add_argument(
        "--ap_loss_mode",
        type=str,
        default=None,
        choices=[
            "prototype_anchor",
            "anchor_both_apn_encoder",
        ],
    )
    parser.add_argument("--ap_temperature", type=float, default=None)
    parser.add_argument("--apn_loss_weight", type=float, default=None)
    parser.add_argument("--apn_pos_margin", type=float, default=None)
    parser.add_argument("--apn_neg_margin", type=float, default=None)
    parser.add_argument("--apn_positive_offset", type=int, default=None)
    parser.add_argument("--prototype_hub_loss_weight", type=float, default=None)
    parser.add_argument("--prototype_hub_cap", type=float, default=None)
    parser.add_argument("--prototype_hub_temperature", type=float, default=None)
    parser.add_argument(
        "--score_source",
        type=str,
        default=None,
        choices=["diff", "local", "proto", "sum", "max_lp", "diff_plus_local"],
    )
    parser.add_argument(
        "--score_agg",
        type=str,
        default=None,
        choices=["max", "top2_mean", "top3_mean", "max_top2_blend", "max_top3_blend"],
    )
    parser.add_argument(
        "--eval_score_agg",
        type=str,
        default=None,
        choices=["max", "top2_mean", "top3_mean", "max_top2_blend", "max_top3_blend"],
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
    half_suffix = "_half" if bool(config.get("flatten_use_half_context", False)) else ""
    stem = (
        f"pointwise_{dataset}_proto_flatten_last_shared_"
        f"c{channels}{half_suffix}_k{prototype_k}{topk_suffix}"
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
        "step",
        "batch_size",
        "num_epochs",
        "pretrain_encoder_epochs",
        "lr",
        "anormly_ratio",
        "threshold_source",
        "train_test_anormly_ratio",
        "embed_dim",
        "dropout",
        "activation",
        "recon_hidden_dim",
        "prototype_k",
        "prototype_top_k",
        "prototype_mode",
        "flatten_conv_channels",
        "flatten_use_half_context",
        "prototype_weight_mode",
        "prototype_weight_temperature",
        "prototype_init_mode",
        "prototype_kmeans_n_init",
        "prototype_kmeans_max_iter",
        "prototype_kmeans_sample_ratio",
        "prototype_kmeans_backend",
        "prototype_kmeans_chunk_size",
        "local_loss_weight",
        "prototype_loss_weight",
        "prototype_consistency_weight",
        "ap_loss_weight",
        "ap_loss_mode",
        "ap_temperature",
        "apn_loss_weight",
        "apn_pos_margin",
        "apn_neg_margin",
        "apn_positive_offset",
        "prototype_hub_loss_weight",
        "prototype_hub_cap",
        "prototype_hub_temperature",
        "score_source",
        "score_agg",
        "eval_score_agg",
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
    ]:
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    if not config["data_path"]:
        config["data_path"] = config["dataset"]
    if not bool(config["use_gpu"]):
        config["device"] = "cpu"

    threshold_source = str(config["threshold_source"]).strip().lower()
    if threshold_source == "combined":
        threshold_source = "train_test"
    config["threshold_source"] = threshold_source
    if config["threshold_source"] == "train_test" and args.anormly_ratio is None:
        config["anormly_ratio"] = float(config["train_test_anormly_ratio"])

    config["ap_loss_mode"] = Algorithm._normalize_ap_loss_mode(
        config.get("ap_loss_mode", "prototype_anchor")
    )
    config["prototype_weight_mode"] = Algorithm._normalize_prototype_weight_mode(
        config.get("prototype_weight_mode", "learned_linear")
    )
    config["prototype_weight_temperature"] = max(
        1e-6,
        float(config.get("prototype_weight_temperature", 1.0) or 1.0),
    )
    base_ap_weight = max(0.0, float(config.get("ap_loss_weight", 0.0) or 0.0))
    config["ap_loss_weight"] = base_ap_weight
    config["ap_temperature"] = max(
        1e-6, float(config.get("ap_temperature", 1.0) or 1.0)
    )
    config["apn_loss_weight"] = max(
        0.0, float(config.get("apn_loss_weight", 0.0) or 0.0)
    )
    config["apn_pos_margin"] = max(
        0.0, float(config.get("apn_pos_margin", 0.1) or 0.1)
    )
    config["apn_neg_margin"] = max(
        0.0, float(config.get("apn_neg_margin", 1.0) or 1.0)
    )
    config["apn_positive_offset"] = max(
        1, int(config.get("apn_positive_offset", 1) or 1)
    )
    if Algorithm._ap_loss_mode_uses_apn(config["ap_loss_mode"]) and args.apn_loss_weight is None:
        config["apn_loss_weight"] = config["ap_loss_weight"]
    config["prototype_hub_loss_weight"] = max(
        0.0, float(config.get("prototype_hub_loss_weight", 0.0) or 0.0)
    )
    config["prototype_hub_cap"] = min(
        1.0, max(0.0, float(config.get("prototype_hub_cap", 0.5) or 0.5))
    )
    config["prototype_hub_temperature"] = max(
        1e-6, float(config.get("prototype_hub_temperature", 0.1) or 0.1)
    )
    config["score_source"] = Algorithm._normalize_score_source(
        config.get("score_source", "diff")
    )
    configured_flatten_channels = int(config.get("flatten_conv_channels", 0) or 0)
    config["flatten_conv_channels"] = (
        configured_flatten_channels
        if configured_flatten_channels > 0
        else max(1, int(config["embed_dim"]) // 2)
    )
    config["flatten_use_half_context"] = bool(config.get("flatten_use_half_context", False))

    config["batch_size"] = int(config["batch_size"])

    config["result_dir"] = os.path.join(config["result_root"], str(config["data_path"]))
    config["log_path"] = os.path.join(config["result_dir"], f"{config['data_path']}.log")
    config["result_csv_path"] = os.path.join(config["result_dir"], f"{config['data_path']}.csv")
    config["threshold_quantile"] = config["anormly_ratio"]
    if config["threshold_source"] == "train_test":
        config["threshold"] = "computed after scoring train and test sets"
    else:
        config["threshold"] = "computed after scoring train set"
    if args.model_save_path is None:
        config["model_save_path"] = os.path.join(config["result_dir"], "checkpoints")
    if not config.get("checkpoint_name") and config["mode"] == "train":
        config["checkpoint_name"] = _default_checkpoint_name(config, include_timestamp=True)

    return config


def run(config):
    cudnn.benchmark = bool(config["cudnn_benchmark"])
    os.makedirs(config["model_save_path"], exist_ok=True)

    algorithm = Algorithm(config)
    if config["mode"] == "train":
        algorithm.train()
        algorithm.test(load_model=False)
    else:
        algorithm.test(load_model=True)
    return algorithm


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
