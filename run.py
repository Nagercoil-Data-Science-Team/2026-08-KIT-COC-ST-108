# -*- coding: utf-8 -*-
"""
run.py - Master Entry Point
Runs the complete pipeline: extract -> features -> DBO -> ECA-DAE -> plots -> tables
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os, sys, json
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

OUT_DIR    = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR  = os.path.join(OUT_DIR, "plots")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
DATA_ROOT  = os.path.join(BASE_DIR, "data")

for d in [OUT_DIR, PLOTS_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)


def main():
    print("\n" + "="*60)
    print("  UNSUPERVISED DEEP LEARNING FOR STRUCTURAL ANOMALY DETECTION")
    print("  Industrial Lifecycle Management - MVTec AD Zipper")
    print("="*60)

    # ── Phase 1: Train + Evaluate ─────────────────────────────────────────────
    from main import run_all
    model, metrics, curves, dbo_history, selected_mask = run_all()

    # ── Phase 2: Load all data needed for plotting ────────────────────────────
    features_all = np.load(os.path.join(OUT_DIR, "features_all.npy"))
    labels_all   = np.load(os.path.join(OUT_DIR, "labels_all.npy"))
    with open(os.path.join(OUT_DIR, "names_all.txt")) as f:
        names_all = f.read().splitlines()

    from dataset import ZipperTestDataset, get_test_transform
    test_ds = ZipperTestDataset(DATA_ROOT, get_test_transform())

    # ── Phase 3: Generate 10 Plots ────────────────────────────────────────────
    from plots import generate_all_plots
    plot_paths = generate_all_plots(
        plots_dir    = PLOTS_DIR,
        features_all = features_all,
        labels_all   = labels_all,
        names_all    = names_all,
        dbo_history  = dbo_history,
        curves       = curves,
        metrics      = metrics,
        test_ds      = test_ds,
    )

    # ── Phase 4: Generate 5 Excel Tables ─────────────────────────────────────
    from tables import generate_all_tables
    excel_path = generate_all_tables(TABLES_DIR, metrics)

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  ALL OUTPUTS GENERATED SUCCESSFULLY")
    print("="*60)
    print(f"  Accuracy  : {metrics['accuracy']*100:.2f}%")
    print(f"  Precision : {metrics['precision']*100:.2f}%")
    print(f"  Recall    : {metrics['recall']*100:.2f}%")
    print(f"  F1-Score  : {metrics['f1']*100:.2f}%")
    print(f"  AUROC     : {metrics['auroc']:.4f}")
    print(f"\n  Plots   : {PLOTS_DIR}")
    print(f"  Tables  : {excel_path}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
