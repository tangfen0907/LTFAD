import csv
import os
import time

import numpy as np


def print_score_stats(name, scores):
    print(
        f"{name} score min/max/mean/std: "
        f"{np.min(scores):.6f} / {np.max(scores):.6f} / "
        f"{np.mean(scores):.6f} / {np.std(scores):.6f}"
    )


def print_label_score_stats(scores, labels):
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


def print_collapse_diagnostics(train_scores, test_scores, train_stats, test_stats, collapse_eps=1e-6):
    train_score_std = float(np.std(train_scores))
    test_score_std = float(np.std(test_scores))
    z_local_std = float(test_stats["z_local_std"])
    z_proto_std = float(test_stats["z_proto_std"])

    print(f"z_local std: {z_local_std:.6f}")
    print(f"z_proto std: {z_proto_std:.6f}")

    if train_score_std < collapse_eps or test_score_std < collapse_eps:
        print("[CollapseWarning] reconstruction score std is close to 0; scores may have collapsed.")
    if train_stats["z_local_std"] < collapse_eps or z_local_std < collapse_eps:
        print("[CollapseWarning] z_local std is close to 0; local encoder may have collapsed.")
    if train_stats["z_proto_std"] < collapse_eps or z_proto_std < collapse_eps:
        print("[CollapseWarning] z_proto std is close to 0; prototype memory may have collapsed.")


def _csv_value(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_result_csv(result, config, result_dir, result_csv_path):
    os.makedirs(result_dir, exist_ok=True)

    raw_accuracy, raw_precision, raw_recall, raw_f_score = result["raw"]
    pa_accuracy, pa_precision, pa_recall, pa_f_score = result["point_adjusted"]

    row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "dataset": config.get("dataset"),
        "data_path": config.get("data_path"),
        "index": config.get("index"),
        "win_size": config.get("win_size"),
        "step": config.get("step"),
        "prototype_k": config.get("prototype_k"),
        "prototype_top_k": config.get("prototype_top_k"),
        "prototype_mode": "flatten",
        "prototype_init_mode": config.get("prototype_init_mode"),
        "flatten_conv_channels": config.get("flatten_conv_channels"),
        "flatten_use_half_context": config.get("flatten_use_half_context"),
        "training_loss": "local_mse+prototype_mse+consistency_mse+ap",
        "ap_loss_route": "global_only",
        "local_loss_weight": config.get("local_loss_weight"),
        "prototype_loss_weight": config.get("prototype_loss_weight"),
        "prototype_consistency_weight": config.get("prototype_consistency_weight"),
        "ap_loss_weight": config.get("ap_loss_weight"),
        "ap_temperature": config.get("ap_temperature"),
        "score_route": "local_prototype_diff",
        "variable_score_reduction": config.get("variable_score_reduction", "max"),
        "batch_size": config.get("batch_size"),
        "num_epochs": config.get("num_epochs"),
        "pretrain_encoder_epochs": config.get("pretrain_encoder_epochs"),
        "lr": config.get("lr"),
        "anormly_ratio": result.get("anormly_ratio", config.get("anormly_ratio")),
        "threshold_source": config.get("threshold_source", "train"),
        "threshold": result["threshold"],
        "score_mean": result.get("score_stats", {}).get("score_mean"),
        "score_std": result.get("score_stats", {}).get("score_std"),
        "score_max": result.get("score_stats", {}).get("score_max"),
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
        row[csv_key] = _csv_value(value)

    write_header = not os.path.exists(result_csv_path) or os.path.getsize(result_csv_path) == 0
    fieldnames = list(row.keys())

    if not write_header:
        with open(result_csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            existing_header = reader.fieldnames
            existing_rows = list(reader)

        if existing_header:
            extra_fields = [key for key in row.keys() if key not in existing_header]
            fieldnames = existing_header + extra_fields
            if extra_fields:
                with open(result_csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(existing_rows)

    with open(result_csv_path, "a+", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"[Result] appended to {result_csv_path}")
