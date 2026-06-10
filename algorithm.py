import csv
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data_factory.data_loader import get_loader_segment
from model.prototype_model import PointwisePrototypeModel
from utils.loss import (
    local_apn_encoder_loss,
    prototype_anchor_ap_loss,
    prototype_hub_loss,
    reconstruction_loss,
    weighted_training_loss,
)

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


def progress_bar(iterable, **kwargs):
    if os.environ.get("LTFAD_DISABLE_TQDM", "0") == "1":
        return iterable
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def _extract_window(sample):
    if isinstance(sample, (tuple, list)):
        return sample[0]
    return sample


class AdjacentWindowPairDataset(Dataset):
    """Return paired windows (X_t, X_{t-offset}) for local APN training."""

    def __init__(self, base_dataset, positive_offset=1):
        self.base_dataset = base_dataset
        self.positive_offset = max(1, int(positive_offset))
        total = int(len(base_dataset))
        if total <= self.positive_offset:
            raise RuntimeError("AdjacentWindowPairDataset needs more windows than positive_offset.")
        self.anchor_indices = np.arange(self.positive_offset, total, dtype=np.int64)
        self.positive_indices = self.anchor_indices - self.positive_offset

    def __len__(self):
        return int(self.anchor_indices.shape[0])

    def __getitem__(self, index):
        anchor_index = int(self.anchor_indices[index])
        positive_index = int(self.positive_indices[index])
        anchor = _extract_window(self.base_dataset[anchor_index])
        positive = _extract_window(self.base_dataset[positive_index])
        return np.float32(anchor), np.float32(positive)


VIEW_FALLBACK_PRESET = {
    "win_size": 10,
}


DATASET_VIEW_PRESETS = {
    "WADI": {
        "win_size": 10,
    },
    "PUMP": {
        "win_size": 10,
    },
    "MSL": {
        "win_size": 10,
    },
    "HAI": {
        "win_size": 10,
    },
    "GECCO": {
        "win_size": 20,
    },
    "GENESIS": {
        "win_size": 20,
    },
    "SMAP": {
        "win_size": 20,
    },
    "SKAB": {
        "win_size": 20,
    },
    "SMD": {
        "win_size": 20,
    },
}


class Algorithm(object):
    DEFAULTS = {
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
        "prototype_mode": "flatten",
        "flatten_conv_channels": 0,
        "flatten_use_half_context": False,
        "prototype_weight_mode": "learned_linear",
        "prototype_weight_temperature": 1.0,
        "prototype_init_mode": "random",
        "prototype_kmeans_n_init": 5,
        "prototype_kmeans_max_iter": 100,
        "prototype_kmeans_sample_ratio": 1.0,
        "prototype_kmeans_backend": "sklearn",
        "prototype_kmeans_chunk_size": 50000,
        "local_loss_weight": 1.0,
        "prototype_loss_weight": 1.0,
        "prototype_consistency_weight": 0.1,
        "ap_loss_weight": 0.0,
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
        "dataset": "Genesis",
        "data_path": "",
        "index": 0,
        "anormly_ratio": 0.995,
        "threshold_source": "train",
        "model_save_path": "checkpoints",
        "checkpoint_name": "",
        "result_dir": "",
        "result_csv_path": "",
        "device": "cuda",
        "use_gpu": True,
        "enable_tf32": False,
        "cudnn_benchmark": False,
        "collapse_eps": 1e-6,
    }

    def __init__(self, config):
        cfg = dict(Algorithm.DEFAULTS)
        cfg.update(config)
        if cfg.get("prototype_k") is None:
            cfg["prototype_k"] = Algorithm.DEFAULTS["prototype_k"]
        cfg["prototype_top_k"] = min(
            max(1, int(cfg.get("prototype_top_k", Algorithm.DEFAULTS["prototype_top_k"]) or 1)),
            int(cfg["prototype_k"]),
        )
        cfg["prototype_mode"] = self._normalize_prototype_mode(cfg.get("prototype_mode", "flatten"))
        configured_flatten_channels = int(cfg.get("flatten_conv_channels", 0) or 0)
        cfg["flatten_conv_channels"] = (
            configured_flatten_channels
            if configured_flatten_channels > 0
            else max(1, int(cfg.get("embed_dim", 128)) // 2)
        )
        cfg["flatten_use_half_context"] = bool(cfg.get("flatten_use_half_context", False))
        cfg["prototype_weight_mode"] = self._normalize_prototype_weight_mode(
            cfg.get("prototype_weight_mode", "learned_linear")
        )
        if cfg.get("prototype_weight_temperature") is None:
            cfg["prototype_weight_temperature"] = Algorithm.DEFAULTS["prototype_weight_temperature"]
        cfg["prototype_weight_temperature"] = max(
            1e-6,
            float(cfg.get("prototype_weight_temperature", 1.0)),
        )
        cfg["prototype_init_mode"] = self._normalize_prototype_init_mode(
            cfg.get("prototype_init_mode", "random")
        )
        if cfg.get("prototype_kmeans_n_init") is None:
            cfg["prototype_kmeans_n_init"] = Algorithm.DEFAULTS["prototype_kmeans_n_init"]
        if cfg.get("prototype_kmeans_max_iter") is None:
            cfg["prototype_kmeans_max_iter"] = Algorithm.DEFAULTS["prototype_kmeans_max_iter"]
        if cfg.get("prototype_kmeans_sample_ratio") is None:
            cfg["prototype_kmeans_sample_ratio"] = Algorithm.DEFAULTS["prototype_kmeans_sample_ratio"]
        if cfg.get("prototype_kmeans_backend") is None:
            cfg["prototype_kmeans_backend"] = Algorithm.DEFAULTS["prototype_kmeans_backend"]
        if cfg.get("prototype_kmeans_chunk_size") is None:
            cfg["prototype_kmeans_chunk_size"] = Algorithm.DEFAULTS["prototype_kmeans_chunk_size"]
        cfg["prototype_kmeans_n_init"] = max(1, int(cfg["prototype_kmeans_n_init"]))
        cfg["prototype_kmeans_max_iter"] = max(1, int(cfg["prototype_kmeans_max_iter"]))
        cfg["prototype_kmeans_sample_ratio"] = float(cfg["prototype_kmeans_sample_ratio"])
        if not 0.0 < cfg["prototype_kmeans_sample_ratio"] <= 1.0:
            raise ValueError("prototype_kmeans_sample_ratio must be in (0, 1].")
        cfg["prototype_kmeans_backend"] = str(cfg["prototype_kmeans_backend"]).strip().lower()
        if cfg["prototype_kmeans_backend"] not in {"sklearn", "torch_chunked"}:
            raise ValueError("prototype_kmeans_backend must be 'sklearn' or 'torch_chunked'.")
        cfg["prototype_kmeans_chunk_size"] = max(1, int(cfg["prototype_kmeans_chunk_size"]))
        if cfg.get("local_loss_weight") is None:
            cfg["local_loss_weight"] = Algorithm.DEFAULTS["local_loss_weight"]
        if cfg.get("prototype_loss_weight") is None:
            cfg["prototype_loss_weight"] = Algorithm.DEFAULTS["prototype_loss_weight"]
        if "prototype_consistency_weight" not in config and config.get("consistency_weight") is not None:
            cfg["prototype_consistency_weight"] = config["consistency_weight"]
        if cfg.get("prototype_consistency_weight") is None:
            cfg["prototype_consistency_weight"] = Algorithm.DEFAULTS["prototype_consistency_weight"]
        if cfg.get("ap_loss_weight") is None:
            cfg["ap_loss_weight"] = Algorithm.DEFAULTS["ap_loss_weight"]
        cfg["ap_loss_weight"] = max(0.0, float(cfg.get("ap_loss_weight", 0.0)))
        cfg["ap_loss_mode"] = self._normalize_ap_loss_mode(cfg.get("ap_loss_mode", "prototype_anchor"))
        if cfg.get("ap_temperature") is None:
            cfg["ap_temperature"] = Algorithm.DEFAULTS["ap_temperature"]
        cfg["ap_temperature"] = max(1e-6, float(cfg.get("ap_temperature", 1.0)))
        if cfg.get("apn_loss_weight") is None:
            cfg["apn_loss_weight"] = Algorithm.DEFAULTS["apn_loss_weight"]
        if cfg.get("apn_pos_margin") is None:
            cfg["apn_pos_margin"] = Algorithm.DEFAULTS["apn_pos_margin"]
        if cfg.get("apn_neg_margin") is None:
            cfg["apn_neg_margin"] = Algorithm.DEFAULTS["apn_neg_margin"]
        if cfg.get("apn_positive_offset") is None:
            cfg["apn_positive_offset"] = Algorithm.DEFAULTS["apn_positive_offset"]
        cfg["apn_loss_weight"] = max(0.0, float(cfg.get("apn_loss_weight", 0.0)))
        cfg["apn_pos_margin"] = max(0.0, float(cfg.get("apn_pos_margin", 0.1)))
        cfg["apn_neg_margin"] = max(0.0, float(cfg.get("apn_neg_margin", 1.0)))
        cfg["apn_positive_offset"] = max(1, int(cfg.get("apn_positive_offset", 1)))
        if self._ap_loss_mode_uses_apn(cfg["ap_loss_mode"]) and cfg["apn_loss_weight"] <= 0.0:
            cfg["apn_loss_weight"] = cfg["ap_loss_weight"]
        if cfg.get("prototype_hub_loss_weight") is None:
            cfg["prototype_hub_loss_weight"] = Algorithm.DEFAULTS["prototype_hub_loss_weight"]
        if cfg.get("prototype_hub_cap") is None:
            cfg["prototype_hub_cap"] = Algorithm.DEFAULTS["prototype_hub_cap"]
        if cfg.get("prototype_hub_temperature") is None:
            cfg["prototype_hub_temperature"] = Algorithm.DEFAULTS["prototype_hub_temperature"]
        cfg["prototype_hub_loss_weight"] = max(
            0.0, float(cfg.get("prototype_hub_loss_weight", 0.0))
        )
        cfg["prototype_hub_cap"] = min(1.0, max(0.0, float(cfg.get("prototype_hub_cap", 0.5))))
        cfg["prototype_hub_temperature"] = max(
            1e-6, float(cfg.get("prototype_hub_temperature", 0.1))
        )
        cfg["score_source"] = self._normalize_score_source(cfg.get("score_source", "diff"))
        cfg["score_agg"] = self._normalize_score_agg(cfg.get("score_agg", "max"))
        if cfg.get("eval_score_agg") is not None:
            cfg["eval_score_agg"] = self._normalize_score_agg(cfg.get("eval_score_agg"))
        cfg["pretrain_encoder_epochs"] = max(0, int(cfg.get("pretrain_encoder_epochs", 0) or 0))
        self._resolve_view_config(cfg)
        self.__dict__.update(cfg)

        if not self.data_path:
            self.data_path = self.dataset
        if not getattr(self, "result_dir", ""):
            self.result_dir = os.path.join("result", str(self.data_path))
        if not getattr(self, "result_csv_path", ""):
            self.result_csv_path = os.path.join(self.result_dir, f"{self.data_path}.csv")

        self.device = self._build_device()
        self._configure_torch_backends()
        self._build_loaders()
        self.input_c = self._resolve_input_dim()
        self._build_model()

    def _build_device(self):
        requested = str(getattr(self, "device", "cuda") or "cuda").strip().lower()
        if not bool(getattr(self, "use_gpu", True)):
            requested = "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def _configure_torch_backends(self):
        if self.device.type != "cuda":
            return
        allow_tf32 = bool(getattr(self, "enable_tf32", False))
        try:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32
        except Exception:
            pass
        try:
            torch.backends.cudnn.benchmark = bool(getattr(self, "cudnn_benchmark", False))
        except Exception:
            pass

    @staticmethod
    def _dataset_view_preset(dataset):
        dataset_key = str(dataset).upper()
        if dataset_key in DATASET_VIEW_PRESETS:
            return dataset_key, DATASET_VIEW_PRESETS[dataset_key]
        return "TTSAD_BASE", VIEW_FALLBACK_PRESET

    @staticmethod
    def _normalize_prototype_mode(mode):
        key = str(mode or "flatten").strip().lower()
        if key != "flatten":
            raise ValueError("Only prototype_mode='flatten' is supported.")
        return "flatten"

    @staticmethod
    def _normalize_prototype_weight_mode(mode):
        key = str(mode or "learned_linear").strip().lower()
        aliases = {
            "linear": "learned_linear",
            "learned": "learned_linear",
            "softmax": "temperature",
            "temp": "temperature",
        }
        key = aliases.get(key, key)
        if key not in {"learned_linear", "temperature"}:
            raise ValueError("prototype_weight_mode should be 'learned_linear' or 'temperature'.")
        return key

    @staticmethod
    def _normalize_prototype_init_mode(mode):
        key = str(mode or "random").strip().lower().replace("-", "_")
        aliases = {
            "rand": "random",
            "normal": "random",
            "k_means": "kmeans",
            "cluster": "kmeans",
            "clustering": "kmeans",
        }
        key = aliases.get(key, key)
        if key not in {"random", "kmeans"}:
            raise ValueError("prototype_init_mode should be 'random' or 'kmeans'.")
        return key

    @staticmethod
    def _normalize_ap_loss_mode(mode):
        key = str(mode or "prototype_anchor").strip().lower().replace("-", "_")
        aliases = {
            "global": "prototype_anchor",
            "global_ap": "prototype_anchor",
            "ap": "prototype_anchor",
            "prototype_anchor": "prototype_anchor",
            "proto_anchor": "prototype_anchor",
            "apn": "anchor_both_apn_encoder",
            "local_apn": "anchor_both_apn_encoder",
            "anchor_apn": "anchor_both_apn_encoder",
            "anchor_both_apn": "anchor_both_apn_encoder",
            "anchor_both_apn_encoder": "anchor_both_apn_encoder",
            "global_ap_local_apn": "anchor_both_apn_encoder",
            "global_apn": "anchor_both_apn_encoder",
            "prototype_anchor_apn": "anchor_both_apn_encoder",
            "prototype_anchor_apn_encoder": "anchor_both_apn_encoder",
        }
        key = aliases.get(key, key)
        valid = {
            "prototype_anchor",
            "anchor_both_apn_encoder",
        }
        if key not in valid:
            raise ValueError("ap_loss_mode should be one of: " + ", ".join(sorted(valid)) + ".")
        return key

    @staticmethod
    def _ap_loss_mode_uses_apn(mode):
        return str(mode or "").strip().lower().replace("-", "_") in {
            "anchor_both_apn_encoder",
        }

    @staticmethod
    def _normalize_bool(value):
        if isinstance(value, str):
            key = value.strip().lower()
            if key in {"true", "1", "yes", "y", "on"}:
                return True
            if key in {"false", "0", "no", "n", "off"}:
                return False
            raise ValueError(f"Invalid bool value: {value}")
        return bool(value)

    @staticmethod
    def _normalize_score_agg(mode):
        key = str(mode or "max").strip().lower().replace("-", "_")
        aliases = {
            "top2": "top2_mean",
            "top_2": "top2_mean",
            "top2mean": "top2_mean",
            "top3": "top3_mean",
            "top_3": "top3_mean",
            "top3mean": "top3_mean",
            "blend": "max_top2_blend",
            "max_top2": "max_top2_blend",
            "max_top2_mean": "max_top2_blend",
            "top3_blend": "max_top3_blend",
            "max_top3": "max_top3_blend",
            "max_top3_mean": "max_top3_blend",
        }
        key = aliases.get(key, key)
        if key not in {"max", "top2_mean", "top3_mean", "max_top2_blend", "max_top3_blend"}:
            raise ValueError(
                "score_agg should be 'max', 'top2_mean', 'top3_mean', "
                "'max_top2_blend', or 'max_top3_blend'."
            )
        return key

    @staticmethod
    def _normalize_score_source(mode):
        key = str(mode or "diff").strip().lower().replace("-", "_")
        aliases = {
            "disagreement": "diff",
            "local_recon": "local",
            "prototype": "proto",
            "prototype_recon": "proto",
            "proto_recon": "proto",
            "local_proto_sum": "sum",
            "max": "max_lp",
            "max_local_proto": "max_lp",
        }
        key = aliases.get(key, key)
        if key not in {"diff", "local", "proto", "sum", "max_lp", "diff_plus_local"}:
            raise ValueError(
                "score_source should be 'diff', 'local', 'proto', 'sum', "
                "'max_lp', or 'diff_plus_local'."
            )
        return key

    def _resolve_view_config(self, cfg):
        preset_name, preset = self._dataset_view_preset(cfg.get("dataset", ""))
        cfg["view_preset"] = preset_name

        for key in ["win_size"]:
            if cfg.get(key) is None:
                cfg[key] = preset[key]
            cfg[key] = int(cfg[key])

        if cfg["win_size"] <= 0:
            raise ValueError("win_size must be > 0")
        cfg["step"] = int(cfg.get("step", 1) or 1)
        if cfg["step"] <= 0:
            raise ValueError("step must be > 0")

    def _build_loaders(self):
        data_root = os.path.join("dataset", self.data_path)
        loader_win_size = self._loader_win_size()
        train_loader = get_loader_segment(
            self.index,
            data_root,
            batch_size=self.batch_size,
            win_size=loader_win_size,
            step=self.step,
            mode="train",
            dataset=self.dataset,
        )
        test_loader = get_loader_segment(
            self.index,
            data_root,
            batch_size=self.batch_size,
            win_size=loader_win_size,
            step=self.step,
            mode="test",
            dataset=self.dataset,
        )
        self.train_loader = self._wrap_loader(train_loader, shuffle=True)
        self.test_loader = self._wrap_loader(test_loader, shuffle=False)
        self.apn_train_loader = None
        if self._uses_apn_loss():
            self.apn_train_loader = self._build_apn_train_loader(train_loader.dataset)

    def _loader_win_size(self):
        return int(self.win_size) + 1

    def _wrap_loader(self, loader, shuffle):
        num_workers = max(0, int(self.num_workers))
        pin_memory = bool(self.pin_memory) and self.device.type == "cuda"
        generator = torch.Generator()
        generator.manual_seed(int(self.seed))
        return DataLoader(
            dataset=loader.dataset,
            batch_size=int(self.batch_size),
            shuffle=bool(shuffle),
            num_workers=num_workers,
            drop_last=False,
            pin_memory=pin_memory,
            generator=generator,
        )

    def _build_apn_train_loader(self, base_dataset):
        num_workers = max(0, int(self.num_workers))
        pin_memory = bool(self.pin_memory) and self.device.type == "cuda"
        generator = torch.Generator()
        generator.manual_seed(int(self.seed) + 1701)
        pair_dataset = AdjacentWindowPairDataset(
            base_dataset=base_dataset,
            positive_offset=int(getattr(self, "apn_positive_offset", 1)),
        )
        if int(getattr(base_dataset, "step", 1)) != 1:
            print(
                "[APN][Warning] APN positive windows are adjacent dataset indices, "
                f"but base step={int(getattr(base_dataset, 'step', 1))}."
            )
        return DataLoader(
            dataset=pair_dataset,
            batch_size=int(self.batch_size),
            shuffle=True,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=pin_memory,
            generator=generator,
        )

    def _resolve_input_dim(self):
        inferred = None
        dataset = getattr(self.train_loader, "dataset", None)
        train_data = getattr(dataset, "train", None)
        if train_data is not None and hasattr(train_data, "shape") and len(train_data.shape) == 2:
            inferred = int(train_data.shape[1])

        configured = int(self.input_c) if self.input_c is not None else 0
        if inferred is None:
            if configured <= 0:
                raise ValueError("input_c must be set when data channel count cannot be inferred")
            return configured

        if configured > 0 and configured != inferred:
            print(f"[Config] input_c={configured} differs from data channels={inferred}; using data channels")
        return inferred

    def _build_model(self):
        self.model = PointwisePrototypeModel(
            input_dim=self.input_c,
            embed_dim=self.embed_dim,
            win_size=self.win_size,
            dropout=self.dropout,
            activation=self.activation,
            recon_hidden_dim=self.recon_hidden_dim,
            prototype_k=self.prototype_k,
            prototype_top_k=self.prototype_top_k,
            prototype_mode=self.prototype_mode,
            flatten_conv_channels=self.flatten_conv_channels,
            flatten_use_half_context=self.flatten_use_half_context,
            prototype_weight_mode=self.prototype_weight_mode,
            prototype_weight_temperature=self.prototype_weight_temperature,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def _checkpoint_path(self):
        checkpoint_name = self.checkpoint_name
        if not checkpoint_name:
            checkpoint_name = f"{self._checkpoint_name_prefix()}.pt"
        return os.path.join(self.model_save_path, checkpoint_name)

    def _checkpoint_name_prefix(self):
        topk_suffix = "" if int(self.prototype_top_k) == 3 else f"_top{int(self.prototype_top_k)}"
        channels = int(self.flatten_conv_channels)
        half_suffix = "_half" if bool(getattr(self, "flatten_use_half_context", False)) else ""
        return (
            f"pointwise_{self.dataset}_proto_flatten_last_shared_"
            f"c{channels}{half_suffix}_k{int(self.prototype_k)}{topk_suffix}"
        )

    def _latest_checkpoint_path(self):
        if self.checkpoint_name:
            return self._checkpoint_path()
        prefix = self._checkpoint_name_prefix()
        if not os.path.isdir(self.model_save_path):
            return self._checkpoint_path()
        candidates = []
        for name in os.listdir(self.model_save_path):
            if name.startswith(prefix) and name.endswith(".pt"):
                path = os.path.join(self.model_save_path, name)
                candidates.append((os.path.getmtime(path), path))
        if not candidates:
            return self._checkpoint_path()
        candidates.sort(reverse=True)
        return candidates[0][1]

    def _make_local_view(self, x):
        return x

    def _uses_apn_loss(self):
        return (
            self._ap_loss_mode_uses_apn(getattr(self, "ap_loss_mode", "prototype_anchor"))
            and float(getattr(self, "apn_loss_weight", 0.0)) > 0.0
        )

    def _target_from_window(self, x):
        return x[:, -1, :]

    def _aggregate_variable_scores(self, diff):
        max_score = diff.max(dim=-1).values
        if self.score_agg == "max":
            return max_score
        if self.score_agg == "top2_mean":
            return torch.topk(diff, k=min(2, int(diff.size(-1))), dim=-1).values.mean(dim=-1)
        if self.score_agg == "top3_mean":
            return torch.topk(diff, k=min(3, int(diff.size(-1))), dim=-1).values.mean(dim=-1)
        if self.score_agg == "max_top2_blend":
            top2_mean = torch.topk(diff, k=min(2, int(diff.size(-1))), dim=-1).values.mean(dim=-1)
            return 0.5 * max_score + 0.5 * top2_mean
        if self.score_agg == "max_top3_blend":
            top3_mean = torch.topk(diff, k=min(3, int(diff.size(-1))), dim=-1).values.mean(dim=-1)
            return 0.5 * max_score + 0.5 * top3_mean
        raise ValueError(f"Unsupported score_agg: {self.score_agg}")

    def _score_from_reconstruction(self, xhat_local, xhat_proto, target=None):
        if self.score_source == "diff":
            diff = (xhat_local - xhat_proto) ** 2
        else:
            if target is None:
                raise ValueError("target is required when score_source is not 'diff'")
            local_diff = (xhat_local - target) ** 2
            proto_diff = (xhat_proto - target) ** 2
            if self.score_source == "local":
                diff = local_diff
            elif self.score_source == "proto":
                diff = proto_diff
            elif self.score_source == "sum":
                diff = local_diff + proto_diff
            elif self.score_source == "max_lp":
                diff = torch.maximum(local_diff, proto_diff)
            elif self.score_source == "diff_plus_local":
                diff = (xhat_local - xhat_proto) ** 2 + 0.1 * local_diff
            else:
                raise ValueError(f"Unsupported score_source: {self.score_source}")
        if diff.dim() == 2:
            return self._aggregate_variable_scores(diff)
        raise ValueError(
            "Expected reconstruction disagreement to be [B,M], got "
            f"{tuple(diff.shape)}"
        )

    @staticmethod
    def _embedding_std(z):
        z = z.detach().reshape(-1, z.size(-1))
        if z.size(0) <= 1:
            return 0.0
        return float(z.std(dim=0, unbiased=False).mean().item())

    def _forward_loss(self, x, include_ap=True, x_positive=None):
        x_local = self._make_local_view(x)
        target = self._target_from_window(x)
        z_local, z_proto, xhat_local, xhat_proto = self.model(x_local)
        local_loss = reconstruction_loss(xhat_local, target)
        proto_loss = reconstruction_loss(xhat_proto, target)
        consistency_loss = reconstruction_loss(xhat_local, xhat_proto)
        ap_loss = x.new_tensor(0.0)
        apn_loss = x.new_tensor(0.0)
        hub_loss = x.new_tensor(0.0)
        if bool(include_ap) and float(self.ap_loss_weight) > 0.0:
            ap_loss = prototype_anchor_ap_loss(
                z_local,
                self.model.prototype_memory.prototypes,
                temperature=float(self.ap_temperature),
            )
        if bool(include_ap) and self._uses_apn_loss():
            apn_loss = local_apn_encoder_loss(
                x,
                x_positive,
                encode_local=self.model.encode_local,
                make_local_view=self._make_local_view,
                z_anchor=z_local,
                pos_margin=float(self.apn_pos_margin),
                neg_margin=float(self.apn_neg_margin),
            )
        if float(self.prototype_hub_loss_weight) > 0.0:
            hub_loss = prototype_hub_loss(
                z_local,
                self.model.prototype_memory.prototypes,
                temperature=float(self.prototype_hub_temperature),
                cap=float(self.prototype_hub_cap),
            )
        loss = weighted_training_loss(
            local_loss,
            proto_loss,
            consistency_loss,
            ap_loss,
            apn_loss,
            hub_loss,
            local_weight=self.local_loss_weight,
            prototype_weight=self.prototype_loss_weight,
            consistency_weight=self.prototype_consistency_weight,
            ap_weight=self.ap_loss_weight,
            apn_weight=self.apn_loss_weight,
            hub_weight=self.prototype_hub_loss_weight,
        )
        score = self._score_from_reconstruction(xhat_local, xhat_proto, target)
        return loss, score, z_local, z_proto, ap_loss, hub_loss, apn_loss

    def _forward_local_pretrain_loss(self, x):
        x_local = self._make_local_view(x)
        target = self._target_from_window(x)
        z_local = self.model.encode_local(x_local)
        xhat_local = self.model.reconstruct(z_local)
        local_loss = reconstruction_loss(xhat_local, target)
        diff = (xhat_local - target) ** 2
        score = diff.reshape(diff.size(0), -1).mean(dim=-1)
        return local_loss, score, z_local

    def _pretrain_encoder(self):
        total_epochs = int(self.pretrain_encoder_epochs)
        if total_epochs <= 0:
            return

        print("\n========== Encoder local reconstruction pretraining ==========")
        for epoch in range(1, total_epochs + 1):
            start_time = time.time()
            self.model.train()
            losses = []
            scores = []
            z_local_stds = []

            train_iter = progress_bar(
                self.train_loader,
                desc=f"Pretrain {epoch:03d}/{total_epochs:03d}",
                leave=True,
                dynamic_ncols=True,
            )
            for input_data, _ in train_iter:
                x = input_data.float().to(self.device)
                self.optimizer.zero_grad()
                loss, score, z_local = self._forward_local_pretrain_loss(x)
                loss.backward()
                self.optimizer.step()

                losses.append(float(loss.item()))
                scores.append(score.detach().cpu().numpy())
                z_local_stds.append(self._embedding_std(z_local))
                if hasattr(train_iter, "set_postfix"):
                    train_iter.set_postfix(
                        local_loss=f"{float(loss.item()):.6f}",
                        recon_score=f"{float(score.detach().mean().item()):.6f}",
                    )

            epoch_scores = np.concatenate(scores, axis=0) if scores else np.array([])
            print(
                f"Pretrain {epoch:03d}/{total_epochs:03d} | "
                f"local_loss={np.mean(losses):.6f} | "
                f"recon_score_mean={np.mean(epoch_scores):.6f} | "
                f"recon_score_std={np.std(epoch_scores):.6f} | "
                f"z_local_std={np.mean(z_local_stds):.6f} | "
                f"time={time.time() - start_time:.2f}s"
            )

    def _collect_local_embeddings_for_kmeans(self):
        sample_ratio = float(self.prototype_kmeans_sample_ratio)
        try:
            total_windows = int(len(self.train_loader.dataset))
        except Exception:
            total_windows = 0

        if total_windows > 0:
            target_samples = int(np.ceil(total_windows * sample_ratio))
        else:
            target_samples = None

        if target_samples is not None:
            target_samples = max(int(self.prototype_k), int(target_samples))
            target_samples = min(int(target_samples), int(total_windows))

        chunks = []
        total = 0
        self.model.eval()
        collect_iter = progress_bar(
            self.train_loader,
            desc="Collect z_local for prototype k-means",
            leave=True,
            dynamic_ncols=True,
        )
        with torch.no_grad():
            for input_data, _ in collect_iter:
                x = input_data.float().to(self.device)
                x_local = self._make_local_view(x)
                z_local = self.model.encode_local(x_local).detach().cpu()
                chunks.append(z_local)
                total += int(z_local.size(0))
                if target_samples is not None and total >= target_samples:
                    break

        if not chunks:
            raise RuntimeError("No train embeddings collected for prototype k-means initialization.")

        z_local = torch.cat(chunks, dim=0)
        if target_samples is not None and int(z_local.size(0)) > target_samples:
            z_local = z_local[:target_samples]
        return z_local.numpy()

    def _torch_kmeans(self, points, num_clusters, seed, max_iter=50):
        points = np.asarray(points, dtype=np.float32)
        num_points = int(points.shape[0])
        if num_points <= 0:
            raise ValueError("k-means needs at least one embedding.")

        rng = np.random.default_rng(int(seed))
        init_idx = rng.choice(num_points, size=int(num_clusters), replace=num_points < int(num_clusters))
        data = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        centers = torch.as_tensor(points[init_idx], dtype=torch.float32, device=self.device)

        for _ in range(int(max_iter)):
            distances = torch.cdist(data, centers)
            labels = distances.argmin(dim=1)
            next_centers = []
            for cluster_idx in range(int(num_clusters)):
                mask = labels == cluster_idx
                if bool(mask.any()):
                    next_centers.append(data[mask].mean(dim=0))
                else:
                    next_centers.append(data[int(rng.integers(num_points))])
            next_centers = torch.stack(next_centers, dim=0)
            if torch.allclose(next_centers, centers, atol=1e-5, rtol=1e-5):
                centers = next_centers
                break
            centers = next_centers
        return centers.detach().cpu().numpy().astype(np.float32)

    def _torch_chunked_kmeans(self, points, num_clusters, seed):
        points = np.ascontiguousarray(points, dtype=np.float32)
        num_points, embed_dim = points.shape
        chunk_size = int(self.prototype_kmeans_chunk_size)
        max_iter = int(self.prototype_kmeans_max_iter)
        n_init = int(self.prototype_kmeans_n_init)
        device = self.device if self.device.type == "cuda" else torch.device("cpu")
        best_centers = None
        best_inertia = float("inf")

        for init_idx in range(n_init):
            rng = np.random.default_rng(int(seed) + init_idx)
            center_indices = rng.choice(
                num_points,
                size=int(num_clusters),
                replace=num_points < int(num_clusters),
            )
            centers = torch.as_tensor(
                points[center_indices],
                dtype=torch.float32,
                device=device,
            ).clone()

            for _ in range(max_iter):
                sums = torch.zeros(
                    int(num_clusters),
                    int(embed_dim),
                    dtype=torch.float32,
                    device=device,
                )
                counts = torch.zeros(
                    int(num_clusters),
                    dtype=torch.float32,
                    device=device,
                )

                for start in range(0, num_points, chunk_size):
                    stop = min(start + chunk_size, num_points)
                    batch = torch.as_tensor(
                        points[start:stop],
                        dtype=torch.float32,
                        device=device,
                    )
                    distances = (
                        (batch ** 2).sum(dim=1, keepdim=True)
                        + (centers ** 2).sum(dim=1).unsqueeze(0)
                        - 2.0 * torch.matmul(batch, centers.t())
                    )
                    labels = distances.argmin(dim=1)
                    assignments = F.one_hot(labels, num_classes=int(num_clusters)).to(batch.dtype)
                    sums += torch.matmul(assignments.t(), batch)
                    counts += assignments.sum(dim=0)

                nonempty = counts > 0
                next_centers = centers.clone()
                next_centers[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)
                empty_indices = torch.nonzero(~nonempty, as_tuple=False).flatten()
                if int(empty_indices.numel()) > 0:
                    replacements = rng.integers(
                        0,
                        num_points,
                        size=int(empty_indices.numel()),
                    )
                    next_centers[empty_indices] = torch.as_tensor(
                        points[replacements],
                        dtype=torch.float32,
                        device=device,
                    )

                shift = float((next_centers - centers).abs().max().item())
                centers = next_centers
                if shift <= 1e-5:
                    break

            inertia = 0.0
            for start in range(0, num_points, chunk_size):
                stop = min(start + chunk_size, num_points)
                batch = torch.as_tensor(
                    points[start:stop],
                    dtype=torch.float32,
                    device=device,
                )
                distances = (
                    (batch ** 2).sum(dim=1, keepdim=True)
                    + (centers ** 2).sum(dim=1).unsqueeze(0)
                    - 2.0 * torch.matmul(batch, centers.t())
                )
                inertia += float(distances.min(dim=1).values.sum().item())

            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.detach().cpu().numpy().astype(np.float32)

        return best_centers

    def _fit_kmeans_centers(self, points, num_clusters, seed):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2:
            raise ValueError(f"k-means expects [N,d], got {points.shape}")
        if int(points.shape[0]) <= 0:
            raise ValueError("k-means needs at least one embedding.")
        if int(points.shape[0]) < int(num_clusters):
            return self._torch_kmeans(points, num_clusters, seed)
        if self.prototype_kmeans_backend == "torch_chunked":
            return self._torch_chunked_kmeans(points, num_clusters, seed)

        try:
            from sklearn.cluster import KMeans

            kmeans = KMeans(
                n_clusters=int(num_clusters),
                random_state=int(seed),
                n_init=int(self.prototype_kmeans_n_init),
                max_iter=int(self.prototype_kmeans_max_iter),
            )
            centers = kmeans.fit(points).cluster_centers_
            return np.asarray(centers, dtype=np.float32)
        except Exception as exc:
            print(f"[KMeansWarning] sklearn KMeans failed ({exc}); using torch fallback.")
            return self._torch_kmeans(
                points,
                num_clusters,
                seed,
                max_iter=int(self.prototype_kmeans_max_iter),
            )

    def _initialize_prototypes_from_kmeans(self):
        print("\n========== K-means prototype initialization ==========")
        z_local = self._collect_local_embeddings_for_kmeans()
        num_clusters = int(self.prototype_k)
        sample_count = int(z_local.shape[0])
        print(
            f"prototype_mode={self.prototype_mode}, k={num_clusters}, "
            f"kmeans_n_init={int(self.prototype_kmeans_n_init)}, "
            f"kmeans_max_iter={int(self.prototype_kmeans_max_iter)}, "
            f"kmeans_backend={self.prototype_kmeans_backend}, "
            f"kmeans_chunk_size={int(self.prototype_kmeans_chunk_size)}, "
            f"sample_ratio={float(self.prototype_kmeans_sample_ratio):.3f}, "
            f"sampled_windows={sample_count}"
        )

        memory = self.model.prototype_memory
        if z_local.ndim != 3:
            raise ValueError(f"Expected flatten z_local [N,M,d], got {z_local.shape}")
        points = z_local.reshape(-1, z_local.shape[-1])
        centers = self._fit_kmeans_centers(points, num_clusters, int(self.seed))

        centers_tensor = torch.as_tensor(
            centers,
            dtype=memory.prototypes.dtype,
            device=memory.prototypes.device,
        )
        if tuple(centers_tensor.shape) != tuple(memory.prototypes.shape):
            raise ValueError(
                "K-means centers shape does not match prototype memory: "
                f"centers={tuple(centers_tensor.shape)}, prototypes={tuple(memory.prototypes.shape)}"
            )

        with torch.no_grad():
            memory.prototypes.copy_(centers_tensor)
        print(
            f"prototype centers copied | mean={float(centers_tensor.mean().item()):.6f} | "
            f"std={float(centers_tensor.std(unbiased=False).item()):.6f}"
        )

    def _keep_random_prototype_initialization(self):
        memory = self.model.prototype_memory
        prototypes = memory.prototypes.detach()
        print("\n========== Random prototype initialization ==========")
        print(
            "prototype_init_mode=random | "
            f"shape={tuple(prototypes.shape)} | "
            f"mean={float(prototypes.mean().item()):.6f} | "
            f"std={float(prototypes.std(unbiased=False).item()):.6f}"
        )

    def _print_prototype_usage_diagnostics(self):
        memory = self.model.prototype_memory
        num_prototypes = int(getattr(memory, "num_prototypes", self.prototype_k))
        top_k = int(getattr(memory, "top_k", 1))
        self.model.eval()

        print("\n========== Prototype Usage Diagnostics ==========")
        counts = torch.zeros(num_prototypes, dtype=torch.long)
        weight_sum = torch.zeros(top_k, dtype=torch.float64)
        max_weight_sum = 0.0
        entropy_sum = 0.0
        hard_count = 0
        uniform_count = 0
        weight_count = 0
        with torch.no_grad():
            usage_iter = progress_bar(
                self.train_loader,
                desc="Prototype usage train",
                leave=True,
                dynamic_ncols=True,
            )
            for input_data, _ in usage_iter:
                x = input_data.float().to(self.device)
                x_local = self._make_local_view(x)
                z_local = self.model.encode_local(x_local)
                _, nearest_idx, _ = memory(z_local)
                nearest_idx = nearest_idx.detach().cpu().reshape(-1)
                counts += torch.bincount(nearest_idx, minlength=num_prototypes)
                top_weights = getattr(memory, "last_topk_weights", None)
                if top_weights is not None:
                    top_weights = top_weights.detach().cpu().reshape(-1, top_k)
                    max_weights = top_weights.max(dim=-1).values
                    entropies = -(
                        top_weights * torch.log(top_weights.clamp_min(1e-12))
                    ).sum(dim=-1)
                    weight_sum += top_weights.sum(dim=0).double()
                    max_weight_sum += float(max_weights.sum().item())
                    entropy_sum += float(entropies.sum().item())
                    hard_count += int((max_weights > 0.90).sum().item())
                    uniform_count += int((max_weights < 0.45).sum().item())
                    weight_count += int(top_weights.size(0))

        total = int(counts.sum().item())
        used = int((counts > 0).sum().item())
        dead = int(num_prototypes - used)
        if total > 0:
            top_values = torch.topk(counts, k=min(5, num_prototypes)).values
            top1_share = float(counts.max().item() / total)
            top5_share = float(top_values.sum().item() / total)
        else:
            top1_share = 0.0
            top5_share = 0.0
        mode_label = "flatten"
        print(
            f"{mode_label} prototypes: used {used}/{num_prototypes}, dead {dead}, "
            f"top1 {top1_share:.4f}, top5 {top5_share:.4f}"
        )
        if weight_count > 0:
            mean_weights = weight_sum / float(weight_count)
            weights_csv = ",".join(f"{float(value):.3f}" for value in mean_weights.tolist())
            print(
                f"{mode_label} top-k weights: k={top_k}, w=[{weights_csv}], "
                f"w_max={max_weight_sum / weight_count:.4f}, "
                f"w_entropy={entropy_sum / weight_count:.4f}, "
                f"hard_weight>0.9 {hard_count / weight_count:.4f}, "
                f"uniform_weight<0.45 {uniform_count / weight_count:.4f}"
            )

    def train(self):
        self._pretrain_encoder()
        if self.prototype_init_mode == "kmeans":
            self._initialize_prototypes_from_kmeans()
        else:
            self._keep_random_prototype_initialization()
        print("\n========== Pointwise last-point reconstruction training ==========")

        for epoch in range(1, int(self.num_epochs) + 1):
            start_time = time.time()
            self.model.train()
            losses = []
            ap_losses = []
            apn_losses = []
            hub_losses = []
            scores = []
            z_local_stds = []
            z_proto_stds = []
            epoch_loader = self.apn_train_loader if self._uses_apn_loss() else self.train_loader

            train_iter = progress_bar(
                epoch_loader,
                desc=f"Epoch {epoch:03d}/{int(self.num_epochs):03d} train",
                leave=True,
                dynamic_ncols=True,
            )
            for batch in train_iter:
                x_positive = None
                if self._uses_apn_loss():
                    input_data, positive_data = batch
                    x_positive = positive_data.float().to(self.device)
                else:
                    input_data, _ = batch
                x = input_data.float().to(self.device)
                self.optimizer.zero_grad()
                loss, score, z_local, z_proto, ap_loss, hub_loss, apn_loss = self._forward_loss(
                    x,
                    x_positive=x_positive,
                )
                loss.backward()
                self.optimizer.step()

                losses.append(float(loss.item()))
                ap_losses.append(float(ap_loss.detach().item()))
                apn_losses.append(float(apn_loss.detach().item()))
                hub_losses.append(float(hub_loss.detach().item()))
                scores.append(score.detach().cpu().numpy())
                z_local_stds.append(self._embedding_std(z_local))
                z_proto_stds.append(self._embedding_std(z_proto))
                if hasattr(train_iter, "set_postfix"):
                    train_iter.set_postfix(
                        loss=f"{float(loss.item()):.6f}",
                        score=f"{float(score.detach().mean().item()):.6f}",
                        ap=f"{float(ap_loss.detach().item()):.6f}",
                        apn=f"{float(apn_loss.detach().item()):.6f}",
                        hub=f"{float(hub_loss.detach().item()):.6f}",
                    )

            epoch_scores = np.concatenate(scores, axis=0) if scores else np.array([])
            print(
                f"Epoch {epoch:03d}/{int(self.num_epochs):03d} | "
                f"loss={np.mean(losses):.6f} | "
                f"ap_loss={np.mean(ap_losses):.6f} | "
                f"apn_loss={np.mean(apn_losses):.6f} | "
                f"hub_loss={np.mean(hub_losses):.6f} | "
                f"score_mean={np.mean(epoch_scores):.6f} | "
                f"score_std={np.std(epoch_scores):.6f} | "
                f"z_local_std={np.mean(z_local_stds):.6f} | "
                f"z_proto_std={np.mean(z_proto_stds):.6f} | "
                f"time={time.time() - start_time:.2f}s"
            )

        os.makedirs(self.model_save_path, exist_ok=True)
        torch.save(self.model.state_dict(), self._checkpoint_path())
        self._print_prototype_usage_diagnostics()
        print(f"[Checkpoint] saved to {self._checkpoint_path()}")

    def load_checkpoint(self):
        path = self._latest_checkpoint_path()
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint not found: {path}")
        state_dict = torch.load(path, map_location=self.device)
        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError:
            result = self.model.load_state_dict(state_dict, strict=False)
            allowed_missing = {
                "prototype_memory.weight_net.weight",
                "prototype_memory.weight_net.bias",
            }
            missing = set(result.missing_keys)
            unexpected = set(result.unexpected_keys)
            if missing <= allowed_missing and not unexpected:
                missing_text = ", ".join(sorted(missing))
                print(
                    "[Checkpoint] legacy checkpoint missing prototype weight net "
                    f"({missing_text}); using initialized weights"
                )
            else:
                raise
        print(f"[Checkpoint] loaded from {path}")

    @torch.no_grad()
    def score_loader(self, loader, return_labels=False, desc="score"):
        self.model.eval()
        all_scores = []
        all_labels = []
        z_local_stds = []
        z_proto_stds = []

        score_iter = progress_bar(
            loader,
            desc=desc,
            leave=True,
            dynamic_ncols=True,
        )
        for input_data, labels in score_iter:
            x = input_data.float().to(self.device)
            _, score, z_local, z_proto, _, _, _ = self._forward_loss(x, include_ap=False)
            all_scores.append(score.detach().cpu().numpy())
            z_local_stds.append(self._embedding_std(z_local))
            z_proto_stds.append(self._embedding_std(z_proto))
            if hasattr(score_iter, "set_postfix"):
                score_iter.set_postfix(score=f"{float(score.detach().mean().item()):.6f}")

            if return_labels:
                label_values = labels[:, -1]
                all_labels.append(label_values.detach().cpu().numpy())

        scores = np.concatenate(all_scores, axis=0).reshape(-1)
        labels = None
        if return_labels:
            labels = np.concatenate(all_labels, axis=0).reshape(-1)

        stats = {
            "z_local_std": float(np.mean(z_local_stds)) if z_local_stds else 0.0,
            "z_proto_std": float(np.mean(z_proto_stds)) if z_proto_stds else 0.0,
        }
        return scores, labels, stats

    @staticmethod
    def _print_score_stats(name, scores):
        print(
            f"{name} score min/max/mean/std: "
            f"{np.min(scores):.6f} / {np.max(scores):.6f} / "
            f"{np.mean(scores):.6f} / {np.std(scores):.6f}"
        )

    @staticmethod
    def _print_label_score_stats(scores, labels):
        labels = labels.astype(int)
        normal_scores = scores[labels == 0]
        abnormal_scores = scores[labels == 1]

        if len(normal_scores) > 0:
            print(
                "normal score mean/median: "
                f"{np.mean(normal_scores):.6f} / {np.median(normal_scores):.6f}"
            )
        else:
            print("normal score mean/median: nan / nan")

        if len(abnormal_scores) > 0:
            print(
                "abnormal score mean/median: "
                f"{np.mean(abnormal_scores):.6f} / {np.median(abnormal_scores):.6f}"
            )
        else:
            print("abnormal score mean/median: nan / nan")

    def _print_collapse_diagnostics(self, train_scores, test_scores, train_stats, test_stats):
        train_score_std = float(np.std(train_scores))
        test_score_std = float(np.std(test_scores))
        z_local_std = float(test_stats["z_local_std"])
        z_proto_std = float(test_stats["z_proto_std"])

        print(f"z_local std: {z_local_std:.6f}")
        print(f"z_proto std: {z_proto_std:.6f}")

        if train_score_std < self.collapse_eps or test_score_std < self.collapse_eps:
            print("[CollapseWarning] reconstruction score std is close to 0; scores may have collapsed.")
        if train_stats["z_local_std"] < self.collapse_eps or z_local_std < self.collapse_eps:
            print("[CollapseWarning] z_local std is close to 0; local encoder may have collapsed.")
        if train_stats["z_proto_std"] < self.collapse_eps or z_proto_std < self.collapse_eps:
            print("[CollapseWarning] z_proto std is close to 0; prototype memory may have collapsed.")

    @staticmethod
    def _csv_value(value):
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _write_result_csv(self, result):
        os.makedirs(self.result_dir, exist_ok=True)

        raw_accuracy, raw_precision, raw_recall, raw_f_score = result["raw"]
        pa_accuracy, pa_precision, pa_recall, pa_f_score = result["point_adjusted"]
        row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "dataset": self.dataset,
            "data_path": self.data_path,
            "index": self.index,
            "win_size": self.win_size,
            "step": self.step,
            "prototype_k": self.prototype_k,
            "prototype_top_k": self.prototype_top_k,
            "prototype_mode": self.prototype_mode,
            "flatten_conv_channels": self.flatten_conv_channels,
            "flatten_use_half_context": self.flatten_use_half_context,
            "prototype_weight_mode": self.prototype_weight_mode,
            "prototype_weight_temperature": self.prototype_weight_temperature,
            "prototype_init_mode": self.prototype_init_mode,
            "prototype_kmeans_n_init": self.prototype_kmeans_n_init,
            "prototype_kmeans_max_iter": self.prototype_kmeans_max_iter,
            "prototype_kmeans_sample_ratio": self.prototype_kmeans_sample_ratio,
            "prototype_kmeans_backend": self.prototype_kmeans_backend,
            "prototype_kmeans_chunk_size": self.prototype_kmeans_chunk_size,
            "local_loss_weight": self.local_loss_weight,
            "prototype_loss_weight": self.prototype_loss_weight,
            "prototype_consistency_weight": self.prototype_consistency_weight,
            "ap_loss_weight": self.ap_loss_weight,
            "ap_loss_mode": self.ap_loss_mode,
            "ap_temperature": self.ap_temperature,
            "prototype_hub_loss_weight": self.prototype_hub_loss_weight,
            "prototype_hub_cap": self.prototype_hub_cap,
            "prototype_hub_temperature": self.prototype_hub_temperature,
            "score_source": self.score_source,
            "score_agg": self.score_agg,
            "eval_score_agg": self.eval_score_agg,
            "batch_size": self.batch_size,
            "num_epochs": self.num_epochs,
            "pretrain_encoder_epochs": self.pretrain_encoder_epochs,
            "lr": self.lr,
            "anormly_ratio": self.anormly_ratio,
            "threshold_source": result["threshold_source"],
            "threshold": result["threshold"],
            "raw_accuracy": raw_accuracy,
            "raw_precision": raw_precision,
            "raw_recall": raw_recall,
            "raw_f_score": raw_f_score,
            "pa_accuracy": pa_accuracy,
            "pa_precision": pa_precision,
            "pa_recall": pa_recall,
            "pa_f_score": pa_f_score,
        }
        for key, value in result.get("metrics", {}).items():
            csv_key = key if key not in row else f"metric_{key}"
            row[csv_key] = self._csv_value(value)

        write_header = not os.path.exists(self.result_csv_path) or os.path.getsize(self.result_csv_path) == 0
        fieldnames = list(row.keys())
        if not write_header:
            with open(self.result_csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                existing_header = reader.fieldnames
                existing_rows = list(reader)
            if existing_header:
                extra_fields = [key for key in row.keys() if key not in existing_header]
                fieldnames = existing_header + extra_fields
                if extra_fields:
                    with open(self.result_csv_path, "w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                        writer.writeheader()
                        writer.writerows(existing_rows)

        with open(self.result_csv_path, "a+", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"[Result] appended to {self.result_csv_path}")

    def test(self, load_model=False):
        if load_model:
            self.load_checkpoint()
        original_score_agg = self.score_agg
        if self.eval_score_agg is not None:
            self.score_agg = self.eval_score_agg
            print(f"[Eval] score_agg override: train={original_score_agg}, eval={self.score_agg}")

        score_target = "last-point"
        print(f"\n========== Pointwise {score_target} reconstruction evaluation ({score_target} score) ==========")
        train_scores, _, train_stats = self.score_loader(
            self.train_loader,
            return_labels=False,
            desc="Scoring train",
        )
        test_scores, test_labels, test_stats = self.score_loader(
            self.test_loader,
            return_labels=True,
            desc="Scoring test",
        )
        self._print_score_stats("train", train_scores)
        self._print_score_stats("test", test_scores)
        self._print_label_score_stats(test_scores, test_labels)
        self._print_collapse_diagnostics(train_scores, test_scores, train_stats, test_stats)

        threshold_source = str(getattr(self, "threshold_source", "train")).strip().lower()
        if threshold_source == "combined":
            threshold_source = "train_test"
        threshold_quantile = float(self.anormly_ratio)
        if threshold_source == "train_test":
            threshold_scores = np.concatenate([train_scores, test_scores], axis=0)
        else:
            threshold_source = "train"
            threshold_scores = train_scores

        threshold = np.quantile(threshold_scores, threshold_quantile)
        print("================ Threshold Setting ===============")
        print(f"threshold_source: {threshold_source}")
        print(f"anormly_ratio: {threshold_quantile}")
        print(f"Threshold: {threshold:.6f}")

        pred = (test_scores > threshold).astype(int)
        gt = test_labels.astype(int)

        try:
            from metrics.metrics import evaluate_binary_prediction_scores

            result = evaluate_binary_prediction_scores(pred.copy(), gt.copy(), test_scores.copy())
        except Exception as exc:
            print(f"[MetricsWarning] evaluate_binary_prediction_scores failed: {exc}")
            result = {
                "raw": (0.0, 0.0, 0.0, 0.0),
                "point_adjusted": (0.0, 0.0, 0.0, 0.0),
                "metrics": {},
            }

        accuracy, precision, recall, f_score = result["raw"]
        print(
            "Raw Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f}".format(
                accuracy,
                precision,
                recall,
                f_score,
            )
        )

        pa_accuracy, pa_precision, pa_recall, pa_f_score = result["point_adjusted"]
        print(
            "PA  Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f}".format(
                pa_accuracy,
                pa_precision,
                pa_recall,
                pa_f_score,
            )
        )
        for key, value in result.get("metrics", {}).items():
            print("{0:21} : {1:0.4f}".format(key, value))

        result["threshold_source"] = threshold_source
        result["threshold"] = threshold
        self._write_result_csv(result)
        return result
