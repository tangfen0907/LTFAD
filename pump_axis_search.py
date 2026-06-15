import argparse
import csv
import subprocess
from pathlib import Path


PYTHON = Path(r"D:\ProgramData\anaconda3\envs\fukan\python.exe")
ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main.py"
RESULT_ROOT = ROOT / "result" / "pump_axis_search_b256"

THRESHOLD_SWEEP = [0.995, 0.996, 0.997, 0.998, 0.999]

BASE = {
    "win_size": 10,
    "ap_loss_weight": 0.001,
    "prototype_k": 80,
    "prototype_top_k": 3,
    "flatten_conv_channels": 64,
    "prototype_weight_mode": "temperature",
    "prototype_weight_temperature": 0.02,
}


def candidate(name, **overrides):
    cfg = dict(BASE)
    cfg.update(overrides)
    return {"name": name, **cfg}


CANDIDATES = [
    candidate("win_5", win_size=5),
    candidate("win_20", win_size=20),
    candidate("ap_0", ap_loss_weight=0.0),
    candidate("ap_0p0003", ap_loss_weight=0.0003),
    candidate("ap_0p003", ap_loss_weight=0.003),
    candidate("ap_0p01", ap_loss_weight=0.01),
    candidate("k_50", prototype_k=50),
    candidate("k_120", prototype_k=120),
    candidate("ch_96", flatten_conv_channels=96),
    candidate("ch_128", flatten_conv_channels=128),
    candidate("temp_0p05", prototype_weight_temperature=0.05),
    candidate("temp_0p1", prototype_weight_temperature=0.1),
]


def threshold_text():
    return ",".join(f"{value:.3f}" for value in THRESHOLD_SWEEP)


def run_root(index, name):
    return RESULT_ROOT / "runs" / f"{index:03d}_{name}"


def csv_path(index, name):
    return run_root(index, name) / "PUMP" / "PUMP.csv"


def checkpoint_name(index, name):
    return f"pump_axis_{index:03d}_{name}.pt"


def csv_complete(path):
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return False
    found = {round(float(row.get("anormly_ratio", -1)), 3) for row in rows}
    return {round(value, 3) for value in THRESHOLD_SWEEP}.issubset(found)


def build_command(index, cfg):
    root = run_root(index, cfg["name"])
    return [
        str(PYTHON),
        str(MAIN),
        "--dataset",
        "PUMP",
        "--result_root",
        str(root),
        "--checkpoint_name",
        checkpoint_name(index, cfg["name"]),
        "--threshold_sweep",
        threshold_text(),
        "--anormly_ratio",
        f"{THRESHOLD_SWEEP[-1]:.3f}",
        "--win_size",
        str(cfg["win_size"]),
        "--batch_size",
        "256",
        "--num_epochs",
        "10",
        "--pretrain_encoder_epochs",
        "2",
        "--lr",
        "0.0002",
        "--ap_loss_weight",
        str(cfg["ap_loss_weight"]),
        "--prototype_k",
        str(cfg["prototype_k"]),
        "--prototype_top_k",
        str(cfg["prototype_top_k"]),
        "--flatten_conv_channels",
        str(cfg["flatten_conv_channels"]),
        "--prototype_weight_mode",
        str(cfg["prototype_weight_mode"]),
        "--prototype_weight_temperature",
        str(cfg["prototype_weight_temperature"]),
    ]


def run_candidates(max_runs=None, dry_run=False):
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    selected = CANDIDATES[:max_runs] if max_runs is not None else CANDIDATES
    for index, cfg in enumerate(selected):
        path = csv_path(index, cfg["name"])
        if not dry_run and csv_complete(path):
            print(f"[{index + 1:02d}/{len(selected):02d}] skip complete {cfg['name']}")
            continue
        command = build_command(index, cfg)
        print(
            f"[{index + 1:02d}/{len(selected):02d}] {cfg['name']} "
            f"win={cfg['win_size']} ap={cfg['ap_loss_weight']} "
            f"k={cfg['prototype_k']} ch={cfg['flatten_conv_channels']} "
            f"mode={cfg['prototype_weight_mode']} temp={cfg['prototype_weight_temperature']}"
        )
        print(" ".join(command))
        if dry_run:
            continue
        result = subprocess.run(command, cwd=str(ROOT), text=True)
        if result.returncode != 0:
            raise SystemExit(result.returncode)
        summarize()


def best_row(rows):
    return max(rows, key=lambda row: float(row["pa_f_score"]))


def neighbor_min(rows, best):
    sorted_rows = sorted(rows, key=lambda row: float(row["anormly_ratio"]))
    best_ratio = round(float(best["anormly_ratio"]), 3)
    ratios = [round(float(row["anormly_ratio"]), 3) for row in sorted_rows]
    index = ratios.index(best_ratio)
    window = sorted_rows[max(0, index - 1) : min(len(sorted_rows), index + 2)]
    return min(float(row["pa_f_score"]) for row in window)


def summarize():
    rows_out = []
    for index, cfg in enumerate(CANDIDATES):
        path = csv_path(index, cfg["name"])
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        best = best_row(rows)
        rows_out.append(
            {
                "index": index,
                "name": cfg["name"],
                "best_pa_f1": best["pa_f_score"],
                "neighbor_min_pa_f1": f"{neighbor_min(rows, best):.12g}",
                "best_ratio": best["anormly_ratio"],
                "pa_precision": best["pa_precision"],
                "pa_recall": best["pa_recall"],
                "win_size": cfg["win_size"],
                "ap_loss_weight": cfg["ap_loss_weight"],
                "prototype_k": cfg["prototype_k"],
                "prototype_top_k": cfg["prototype_top_k"],
                "flatten_conv_channels": cfg["flatten_conv_channels"],
                "prototype_weight_mode": cfg["prototype_weight_mode"],
                "prototype_weight_temperature": cfg["prototype_weight_temperature"],
                "csv_path": str(path),
            }
        )
    rows_out.sort(
        key=lambda row: (
            float(row["best_pa_f1"]),
            float(row["neighbor_min_pa_f1"]),
        ),
        reverse=True,
    )
    out_path = RESULT_ROOT / "PUMP_axis_summary.csv"
    if rows_out:
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
    print(f"summary: {out_path}")
    for row in rows_out[:8]:
        print(
            f"{row['name']}: f1={float(row['best_pa_f1']):.6f} "
            f"stable={float(row['neighbor_min_pa_f1']):.6f} "
            f"ratio={row['best_ratio']} p={float(row['pa_precision']):.6f} "
            f"r={float(row['pa_recall']):.6f}"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["run", "summarize"], default="run")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.stage == "summarize":
        summarize()
    else:
        print(f"total candidates: {len(CANDIDATES)}")
        print(f"threshold sweep: {threshold_text()}")
        run_candidates(max_runs=args.max_runs, dry_run=args.dry_run)
