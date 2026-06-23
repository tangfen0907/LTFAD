import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main.py"
DATASET = "PUMP"


BASE = {
    "win_size": 10,
    "pred_len": 1,
    "batch_size": 256,
    "num_epochs": 10,
    "lr": 0.0002,
    "anormly_ratio": 0.999,
    "dense_channels": 64,
    "dilated_channels": 64,
    "dilation_t": 2,
    "mask_ratio": 0.2,
    "agreement_weight": 0.1,
    "horizon_score_reduction": "mean",
    "variable_score_reduction": "top3_mean",
}


def candidate(name, **overrides):
    cfg = dict(BASE)
    cfg.update(overrides)
    cfg["name"] = name
    return cfg


CANDIDATES = [
    candidate("base"),
    candidate("agree_0", agreement_weight=0.0),
    candidate("agree_0p2", agreement_weight=0.2),
    candidate("win_20", win_size=20, dilation_t=4),
    candidate("win_30", win_size=30, dilation_t=6),
    candidate("channels_96", dense_channels=96, dilated_channels=96),
    candidate("dense_m96", dense_channels=96),
    candidate("dilated_n96", dilated_channels=96),
    candidate("score_max", variable_score_reduction="max"),
]


def checkpoint_name(index, cfg):
    return f"pump_rfpd_{index:03d}_{cfg['name']}.pt"


def model_args(cfg):
    args = []
    for key in [
        "win_size",
        "pred_len",
        "batch_size",
        "num_epochs",
        "lr",
        "anormly_ratio",
        "dense_channels",
        "dilated_channels",
        "dilation_t",
        "mask_ratio",
        "agreement_weight",
        "horizon_score_reduction",
        "variable_score_reduction",
    ]:
        args.extend([f"--{key}", str(cfg[key])])
    return args


def run_command(command, dry_run):
    print(" ".join(str(part) for part in command))
    if dry_run:
        return 0
    return subprocess.run(command, cwd=str(ROOT)).returncode


def train_command(args, index, cfg):
    return [
        str(args.python),
        str(MAIN),
        "--dataset",
        DATASET,
        "--result_root",
        str(args.result_root),
        "--checkpoint_name",
        checkpoint_name(index, cfg),
        "--train_only",
        "true",
    ] + model_args(cfg)


def test_command(args, index, cfg):
    return [
        str(args.python),
        str(MAIN),
        "--mode",
        "test",
        "--dataset",
        DATASET,
        "--result_root",
        str(args.result_root / "runs" / f"{index:03d}_{cfg['name']}"),
        "--model_save_path",
        str(args.result_root / DATASET / "checkpoints"),
        "--checkpoint_name",
        checkpoint_name(index, cfg),
        "--threshold_sweep",
        "0.995,0.996,0.997,0.998,0.999",
    ] + model_args(cfg)


def result_csv(args, index, cfg):
    return args.result_root / "runs" / f"{index:03d}_{cfg['name']}" / DATASET / f"{DATASET}.csv"


def best_row(csv_path):
    if not csv_path.exists():
        return None
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return max(rows, key=lambda row: float(row.get("pa_f_score") or 0.0))


def parse_args():
    parser = argparse.ArgumentParser(description="Small RFPD-AD PUMP axis search.")
    parser.add_argument("--result_root", type=Path, default=ROOT / "result" / "pump_rfpd_axis")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.result_root.mkdir(parents=True, exist_ok=True)
    valid_candidates = list(enumerate(CANDIDATES))

    for index, cfg in valid_candidates:
        print(f"\n===== train {index:03d} {cfg['name']} =====")
        if not args.skip_train:
            code = run_command(train_command(args, index, cfg), args.dry_run)
            if code != 0:
                return code

        print(f"\n===== test {index:03d} {cfg['name']} =====")
        if not args.skip_test:
            code = run_command(test_command(args, index, cfg), args.dry_run)
            if code != 0:
                return code

    print("\n===== summary =====")
    rows = []
    for index, cfg in valid_candidates:
        row = best_row(result_csv(args, index, cfg))
        if row:
            rows.append((float(row.get("pa_f_score") or 0.0), index, cfg, row))
    for score, index, cfg, row in sorted(rows, reverse=True):
        print(
            f"{score:.4f} #{index:03d} {cfg['name']} "
            f"threshold={row.get('anormly_ratio')} N={cfg['win_size']} "
            f"m={cfg['dense_channels']} n={cfg['dilated_channels']} "
            f"dil={cfg['dilation_t']} mask={cfg['mask_ratio']} "
            f"agree={cfg['agreement_weight']} score={cfg['variable_score_reduction']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
