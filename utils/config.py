import os

from utils.score import (
    normalize_horizon_score_reduction,
    normalize_variable_score_reduction,
)


MINIMAL_DEFAULTS = {
    "seed": 42,
    "mode": "train",
    "device": "cuda",
    "use_gpu": True,
    "enable_tf32": False,
    "cudnn_benchmark": True,
    "deterministic": False,
    "num_workers": 0,
    "pin_memory": True,
    "dataset": "GECCO",
    "data_path": "",
    "index": 0,
    "input_c": 0,
    "win_size": 20,
    "pred_len": 1,
    "step": 1,
    "batch_size": 128,
    "num_epochs": 3,
    "lr": 1e-4,
    "anormly_ratio": 0.995,
    "threshold_sweep": None,
    "threshold_source": "train",
    "dense_channels": 64,
    "dilated_channels": 64,
    "dense_kernel_t": 0,
    "dilated_kernel_t": 0,
    "dilation_t": 2,
    "mask_ratio": 0.2,
    "agreement_weight": 0.1,
    "horizon_score_reduction": "mean",
    "variable_score_reduction": "max",
    "dropout": 0.1,
    "activation": "relu",
    "model_save_path": "checkpoints",
    "checkpoint_name": "",
    "result_root": "result",
    "result_dir": "",
    "result_csv_path": "",
    "log_path": "",
    "log_to_file": True,
    "train_only": False,
}


def normalize_bool(value):
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {"true", "1", "yes", "y", "on"}:
            return True
        if key in {"false", "0", "no", "n", "off"}:
            return False
        raise ValueError(f"Invalid bool value: {value}")
    return bool(value)


def normalize_threshold_sweep(value):
    if value is None or value == "":
        return None
    values = value if isinstance(value, (list, tuple)) else str(value).split(",")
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


def _as_int(cfg, key, default=0, lower=None):
    value = cfg.get(key, default)
    if value is None:
        value = default
    value = int(value)
    if lower is not None:
        value = max(int(lower), value)
    cfg[key] = value


def _as_float(cfg, key, default=0.0, lower=None):
    value = cfg.get(key, default)
    if value is None:
        value = default
    value = float(value)
    if lower is not None:
        value = max(float(lower), value)
    cfg[key] = value


def build_solver_config(config):
    cfg = dict(MINIMAL_DEFAULTS)
    for key, value in dict(config).items():
        if key in cfg:
            cfg[key] = value

    for key in [
        "seed",
        "index",
        "input_c",
        "win_size",
        "pred_len",
        "step",
        "batch_size",
        "num_epochs",
        "num_workers",
        "dense_channels",
        "dilated_channels",
        "dense_kernel_t",
        "dilated_kernel_t",
        "dilation_t",
    ]:
        lower = 0 if key in {
            "input_c",
            "dense_kernel_t",
            "dilated_kernel_t",
            "num_epochs",
            "num_workers",
        } else 1
        _as_int(cfg, key, MINIMAL_DEFAULTS[key], lower=lower)

    # win_size is N: both branches must contain exactly N sampled points.
    # Keep the old kernel flags only as checked compatibility aliases so a
    # stale command cannot silently go back to a 10-vs-5 point comparison.
    sample_points = int(cfg["win_size"])
    for key in ("dense_kernel_t", "dilated_kernel_t"):
        configured = int(cfg[key])
        if configured not in {0, sample_points}:
            raise ValueError(
                f"{key}={configured} conflicts with win_size=N={sample_points}; "
                "dense and dilated branches must both sample N points"
            )
        cfg[key] = sample_points
    cfg["sample_points"] = sample_points
    cfg["context_span"] = (sample_points - 1) * int(cfg["dilation_t"]) + 1

    for key, default in [
        ("lr", 1e-4),
        ("anormly_ratio", 0.995),
        ("dropout", 0.1),
        ("mask_ratio", 0.2),
        ("agreement_weight", 0.1),
    ]:
        _as_float(cfg, key, default, lower=0.0)

    if cfg["mask_ratio"] >= 1.0:
        raise ValueError("mask_ratio must satisfy 0 <= mask_ratio < 1")

    cfg["threshold_sweep"] = normalize_threshold_sweep(cfg.get("threshold_sweep"))

    threshold_source = str(cfg.get("threshold_source", "train")).strip().lower()
    if threshold_source == "combined":
        threshold_source = "train_test"
    if threshold_source != "train":
        raise ValueError("RFPD-AD computes thresholds from train scores only; use threshold_source=train.")
    cfg["threshold_source"] = "train"

    cfg["horizon_score_reduction"] = normalize_horizon_score_reduction(
        cfg.get("horizon_score_reduction", "mean")
    )
    cfg["variable_score_reduction"] = normalize_variable_score_reduction(
        cfg.get("variable_score_reduction", "max")
    )

    cfg["pin_memory"] = normalize_bool(cfg.get("pin_memory", True))
    cfg["use_gpu"] = normalize_bool(cfg.get("use_gpu", True))
    cfg["enable_tf32"] = normalize_bool(cfg.get("enable_tf32", False))
    cfg["cudnn_benchmark"] = normalize_bool(cfg.get("cudnn_benchmark", True))
    cfg["deterministic"] = normalize_bool(cfg.get("deterministic", False))
    if cfg["deterministic"]:
        cfg["cudnn_benchmark"] = False
    cfg["log_to_file"] = normalize_bool(cfg.get("log_to_file", True))
    cfg["train_only"] = normalize_bool(cfg.get("train_only", False))

    if not cfg.get("data_path"):
        cfg["data_path"] = cfg["dataset"]
    if not cfg["use_gpu"]:
        cfg["device"] = "cpu"

    if not cfg.get("result_dir"):
        cfg["result_dir"] = os.path.join(str(cfg["result_root"]), str(cfg["data_path"]))
    if not cfg.get("result_csv_path"):
        cfg["result_csv_path"] = os.path.join(cfg["result_dir"], f"{cfg['data_path']}.csv")
    if not cfg.get("log_path"):
        cfg["log_path"] = os.path.join(cfg["result_dir"], f"{cfg['data_path']}.log")
    if not cfg.get("model_save_path") or cfg.get("model_save_path") == "checkpoints":
        cfg["model_save_path"] = os.path.join(cfg["result_dir"], "checkpoints")

    return cfg
