import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver import Solver
from utils.score import variable_reduce_score


os.environ.setdefault("LTFAD_DISABLE_TQDM", "1")

SUMMARY_PATH = Path("result/grid_test_pump_manual_b256/PUMP_summary.csv")
OUTPUT_DIR = Path("result/pump_variable_topk_probe")
DETAIL_PATH = OUTPUT_DIR / "topk_variable_detail.csv"
BEST_PER_REDUCTION_PATH = OUTPUT_DIR / "topk_variable_best_per_reduction.csv"
BEST_PER_RUN_REDUCTION_PATH = OUTPUT_DIR / "topk_variable_best_per_run_reduction.csv"

THRESHOLD_RATIOS = [0.995, 0.996, 0.997, 0.998, 0.999]
REDUCTIONS = ["max", "top2_mean", "top3_mean", "top5_mean", "mean"]
RUNS = [
    ("00028", "avg6_best", "best equal-weight average of six adjusted metrics"),
    ("00379", "f1_best", "best adjusted F-score"),
    ("00144", "vus_pr_best", "best VUS_PR / high VUS_ROC"),
    ("00104", "min6_best", "best weakest metric among six adjusted metrics"),
    ("00070", "stable_prior", "previous stable configuration"),
]

CONFIG_KEYS = [
    "dataset",
    "data_path",
    "index",
    "win_size",
    "step",
    "prototype_k",
    "prototype_top_k",
    "prototype_mode",
    "prototype_init_mode",
    "flatten_conv_channels",
    "flatten_use_half_context",
    "prototype_weight_mode",
    "prototype_weight_temperature",
    "local_loss_weight",
    "prototype_loss_weight",
    "prototype_consistency_weight",
    "ap_loss_weight",
    "ap_temperature",
    "batch_size",
    "num_epochs",
    "pretrain_encoder_epochs",
    "lr",
]

FIELDNAMES = [
    "run_index",
    "tag",
    "reason",
    "variable_score_reduction",
    "anormly_ratio",
    "threshold",
    "metric_pa_accuracy",
    "metric_pa_precision",
    "metric_pa_recall",
    "metric_pa_f_score",
    "VUS_ROC",
    "VUS_PR",
    "avg6",
    "min6",
    "raw_accuracy",
    "raw_precision",
    "raw_recall",
    "raw_f_score",
    "score_mean",
    "score_std",
    "score_max",
    "checkpoint_path",
] + CONFIG_KEYS


def scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_config(row, out_name):
    checkpoint_path = Path(str(row["checkpoint_path"]))
    cfg = {key: scalar(row[key]) for key in CONFIG_KEYS if key in row.index}
    cfg.update(
        {
            "mode": "test",
            "device": "cuda",
            "use_gpu": True,
            "enable_tf32": False,
            "cudnn_benchmark": False,
            "num_workers": 0,
            "pin_memory": True,
            "threshold_source": "train",
            "threshold_sweep": THRESHOLD_RATIOS,
            "result_root": str(OUTPUT_DIR / out_name),
            "model_save_path": str(checkpoint_path.parent),
            "checkpoint_name": checkpoint_path.name,
            "log_to_file": False,
            "train_only": False,
        }
    )
    return cfg


@torch.no_grad()
def collect_variable_diff(solver, loader, return_labels=False):
    solver.model.eval()
    all_diff = []
    all_labels = []
    for input_data, labels in loader:
        x = input_data.float().to(solver.device)
        x_local = solver._make_local_view(x)
        _, _, xhat_local, xhat_proto = solver.model(x_local)
        diff = (xhat_local - xhat_proto).pow(2).detach().cpu()
        all_diff.append(diff)
        if return_labels:
            all_labels.append(labels[:, -1].detach().cpu().numpy())

    diff = torch.cat(all_diff, dim=0)
    label_values = None
    if return_labels:
        label_values = np.concatenate(all_labels, axis=0).reshape(-1)
    return diff, label_values


def scores_from_diff(diff, reduction):
    return variable_reduce_score(diff, reduction).numpy().reshape(-1)


def metric_row(result, test_scores):
    raw_accuracy, raw_precision, raw_recall, raw_f_score = result["raw"]
    pa_accuracy, pa_precision, pa_recall, pa_f_score = result["point_adjusted"]
    metrics = result.get("metrics", {})
    vus_roc = float(metrics.get("VUS_ROC", 0.0) or 0.0)
    vus_pr = float(metrics.get("VUS_PR", 0.0) or 0.0)
    six = [
        float(pa_accuracy),
        float(pa_precision),
        float(pa_recall),
        float(pa_f_score),
        vus_roc,
        vus_pr,
    ]
    return {
        "metric_pa_accuracy": float(pa_accuracy),
        "metric_pa_precision": float(pa_precision),
        "metric_pa_recall": float(pa_recall),
        "metric_pa_f_score": float(pa_f_score),
        "VUS_ROC": vus_roc,
        "VUS_PR": vus_pr,
        "avg6": float(np.mean(six)),
        "min6": float(np.min(six)),
        "raw_accuracy": float(raw_accuracy),
        "raw_precision": float(raw_precision),
        "raw_recall": float(raw_recall),
        "raw_f_score": float(raw_f_score),
        "score_mean": float(np.mean(test_scores)),
        "score_std": float(np.std(test_scores)),
        "score_max": float(np.max(test_scores)),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if DETAIL_PATH.exists():
        DETAIL_PATH.unlink()

    summary = pd.read_csv(SUMMARY_PATH)
    summary["run_key"] = summary["run_index"].astype(int).astype(str).str.zfill(5)

    for run_key, tag, reason in RUNS:
        rows = summary[summary["run_key"] == run_key].copy()
        if rows.empty:
            raise ValueError(f"run_index not found in summary: {run_key}")
        row = rows.sort_values("anormly_ratio").iloc[-1]
        cfg = build_config(row, f"{run_key}_{tag}")
        checkpoint_path = str(row["checkpoint_path"])
        print(f"[Run] {run_key} {tag} loading {checkpoint_path}", flush=True)

        solver = Solver(cfg)
        solver.load_checkpoint()

        train_diff, _ = collect_variable_diff(solver, solver.train_loader, return_labels=False)
        test_diff, test_labels = collect_variable_diff(solver, solver.test_loader, return_labels=True)
        print(
            f"[Run] {run_key} collected diff train={tuple(train_diff.shape)} test={tuple(test_diff.shape)}",
            flush=True,
        )

        for reduction in REDUCTIONS:
            train_scores = scores_from_diff(train_diff, reduction)
            test_scores = scores_from_diff(test_diff, reduction)
            for ratio in THRESHOLD_RATIOS:
                threshold = float(np.quantile(train_scores, ratio))
                result = solver._evaluate_predictions(test_scores, test_labels, threshold)
                out = {
                    "run_index": run_key,
                    "tag": tag,
                    "reason": reason,
                    "variable_score_reduction": reduction,
                    "anormly_ratio": ratio,
                    "threshold": threshold,
                    "checkpoint_path": checkpoint_path,
                }
                out.update(metric_row(result, test_scores))
                for key in CONFIG_KEYS:
                    out[key] = scalar(row[key]) if key in row.index else None
                append_row(DETAIL_PATH, out)
                print(
                    "[Eval] "
                    f"{run_key} {reduction} ratio={ratio:.3f} "
                    f"f1={out['metric_pa_f_score']:.6f} "
                    f"vus_pr={out['VUS_PR']:.6f} avg6={out['avg6']:.6f}",
                    flush=True,
                )

    detail = pd.read_csv(DETAIL_PATH)
    detail.sort_values(["avg6", "metric_pa_f_score", "VUS_PR"], ascending=False).to_csv(
        OUTPUT_DIR / "topk_variable_ranked_all.csv",
        index=False,
    )
    best_reduction = detail.sort_values("avg6", ascending=False).groupby(
        "variable_score_reduction",
        as_index=False,
    ).head(1)
    best_reduction.to_csv(BEST_PER_REDUCTION_PATH, index=False)

    best_run_reduction = detail.sort_values("avg6", ascending=False).groupby(
        ["run_index", "variable_score_reduction"],
        as_index=False,
    ).head(1)
    best_run_reduction.to_csv(BEST_PER_RUN_REDUCTION_PATH, index=False)
    print(f"[Done] wrote {DETAIL_PATH}", flush=True)


if __name__ == "__main__":
    main()
