"""Single entry-point pipeline: build dataset -> evaluate -> visualize."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_builder import build_dataset
from evaluate import run_all_evaluations
from visualize_results import generate_figures


def main() -> None:
    print("[1/3] Building SmartHome-FusedVN dataset...")
    ds_stats = build_dataset(seed=42, total_sessions=420)
    print(f"      -> {ds_stats['total_sessions']} sessions, {ds_stats['total_user_turns']} user turns.")

    print("[2/3] Training models and running evaluation suite...")
    summary = run_all_evaluations()
    for m in summary["mode_classification"]["models"]:
        print(f"      -> {m['model']}: Acc={m['accuracy']}%, Macro-F1={m['macro_f1']}%")
    print("      -> DST Ablation:", summary["dst_ablation"])
    print("      -> End-to-End:", summary["end_to_end"])

    print("[3/3] Generating figures...")
    generate_figures(summary)
    print("Done! All results saved under results/.")


if __name__ == "__main__":
    main()
