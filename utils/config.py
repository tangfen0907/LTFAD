import os

from utils.score import normalize_variable_score_reduction


VIEW_FALLBACK_PRESET = {"win_size": 10}


DATASET_VIEW_PRESETS = {
    "WADI": {"win_size": 10},
    "PUMP": {"win_size": 10},
    "MSL": {"win_size": 10},
    "HAI": {"win_size": 10},
    "GECCO": {"win_size": 20},
    "GENESIS": {"win_size": 20},
    "SMAP": {"win_size": 20},
    "SKAB": {"win_size": 20},
    "SMD": {"win_size": 20},
}


MINIMAL_DEFAULTS = {
    "win_size": None,
    "step": 1,
    "batch_size": 128,
    "num_workers": 0,
    "pin_memory": True,
    "num_epochs": 3,
    "pretrain_encoder_epochs": 0,
    "lr": 1e-4,
    "input_c": 0,
    "embed_dim": 128,
    "dropout": 0.1,
    "activation": "relu",
    "recon_hidden_dim": 0,
    "prototype_k": 50,
    "prototype_top_k": 3,
    "flatten_conv_channels": 0,
    "local_loss_weight": 1.0,
    "prototype_loss_weight": 1.0,
    "prototype_consistency_weight": 1.0,
    "ap_loss_weight": 1.0,
    "ap_temperature": 1.0,
    "variable_score_reduction": "max",
    "dataset": "Genesis",
    "data_path": "",
    "index": 0,
    "anormly_ratio": 0.995,
    "threshold_sweep": None,
    "threshold_source": "train",
    "prototype_mode": "flatten",
    "prototype_init_mode": "random",
    "flatten_use_half_context": False,
    "model_save_path": "checkpoints",
    "checkpoint_name": "",
    "result_root": "result",
    "result_dir": "",
    "result_csv_path": "",
    "device": "cuda",
    "use_gpu": True,
    "enable_tf32": False,
    "cudnn_benchmark": False,
    "collapse_eps": 1e-6,
    "seed": 42,
}


def dataset_view_preset(dataset):
    dataset_key = str(dataset).upper()
    if dataset_key in DATASET_VIEW_PRESETS:
        return dataset_key, DATASET_VIEW_PRESETS[dataset_key]
    return "TTSAD_BASE", VIEW_FALLBACK_PRESET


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


def _as_float(cfg, key, default=0.0, lower=None):
    value = cfg.get(key, default)
    if value is None:
        value = default
    value = float(value)
    if lower is not None:
        value = max(float(lower), value)
    cfg[key] = value


def _as_int(cfg, key, default=0, lower=None):
    value = cfg.get(key, default)
    if value is None:
        value = default
    value = int(value)
    if lower is not None:
        value = max(int(lower), value)
    cfg[key] = value


def build_solver_config(config):
    # Only keep the current mainline keys. Legacy-route keys are accepted
    # only when they describe this route; incompatible values are rejected.
    cfg = dict(MINIMAL_DEFAULTS)
    for key in MINIMAL_DEFAULTS.keys():
        if key in config:
            cfg[key] = config[key]

    _as_int(cfg, "prototype_k", 50, lower=1)
    _as_int(cfg, "prototype_top_k", 3, lower=1)
    cfg["prototype_top_k"] = min(int(cfg["prototype_top_k"]), int(cfg["prototype_k"]))

    configured_flatten_channels = int(cfg.get("flatten_conv_channels", 0) or 0)
    cfg["flatten_conv_channels"] = (
        configured_flatten_channels
        if configured_flatten_channels > 0
        else max(1, int(cfg.get("embed_dim", 128)) // 2)
    )

    _as_float(cfg, "local_loss_weight", 1.0, lower=0.0)
    _as_float(cfg, "prototype_loss_weight", 1.0, lower=0.0)
    _as_float(cfg, "prototype_consistency_weight", 1.0, lower=0.0)
    _as_float(cfg, "ap_loss_weight", 1.0, lower=0.0)
    _as_float(cfg, "ap_temperature", 1.0, lower=1e-6)
    cfg["variable_score_reduction"] = normalize_variable_score_reduction(
        cfg.get("variable_score_reduction", "max")
    )

    _as_int(cfg, "pretrain_encoder_epochs", 0, lower=0)
    _as_int(cfg, "num_epochs", 3, lower=0)
    _as_int(cfg, "batch_size", 128, lower=1)
    _as_int(cfg, "step", 1, lower=1)
    _as_int(cfg, "num_workers", 0, lower=0)
    _as_float(cfg, "lr", 1e-4, lower=0.0)
    _as_float(cfg, "anormly_ratio", 0.995)
    cfg["threshold_sweep"] = normalize_threshold_sweep(cfg.get("threshold_sweep"))

    preset_name, preset = dataset_view_preset(cfg.get("dataset", ""))
    cfg["view_preset"] = preset_name
    if cfg.get("win_size") is None:
        cfg["win_size"] = preset["win_size"]
    _as_int(cfg, "win_size", preset["win_size"], lower=1)

    if not cfg.get("data_path"):
        cfg["data_path"] = cfg["dataset"]

    threshold_source = str(cfg.get("threshold_source", "train")).strip().lower()
    if threshold_source == "combined":
        threshold_source = "train_test"
    if threshold_source != "train":
        raise ValueError("clear mainline computes thresholds from train scores only.")
    cfg["threshold_source"] = "train"

    if str(cfg.get("prototype_mode", "flatten")).strip().lower() != "flatten":
        raise ValueError("clear mainline supports only prototype_mode=flatten.")
    cfg["prototype_mode"] = "flatten"

    if str(cfg.get("prototype_init_mode", "random")).strip().lower() != "random":
        raise ValueError("clear mainline supports only prototype_init_mode=random.")
    cfg["prototype_init_mode"] = "random"

    cfg["flatten_use_half_context"] = normalize_bool(cfg.get("flatten_use_half_context", False))
    if cfg["flatten_use_half_context"]:
        raise ValueError("clear mainline supports only flatten_use_half_context=False.")

    if not bool(cfg.get("use_gpu", True)):
        cfg["device"] = "cpu"

    if not cfg.get("result_dir"):
        cfg["result_dir"] = os.path.join(str(cfg.get("result_root", "result")), str(cfg["data_path"]))
    if not cfg.get("result_csv_path"):
        cfg["result_csv_path"] = os.path.join(cfg["result_dir"], f"{cfg['data_path']}.csv")
    if not cfg.get("model_save_path") or cfg.get("model_save_path") == "checkpoints":
        cfg["model_save_path"] = os.path.join(cfg["result_dir"], "checkpoints")

    cfg["pin_memory"] = bool(cfg.get("pin_memory", True))
    cfg["use_gpu"] = bool(cfg.get("use_gpu", True))
    cfg["enable_tf32"] = bool(cfg.get("enable_tf32", False))
    cfg["cudnn_benchmark"] = bool(cfg.get("cudnn_benchmark", False))
    _as_float(cfg, "collapse_eps", 1e-6, lower=0.0)
    _as_int(cfg, "seed", 42)

    return cfg
