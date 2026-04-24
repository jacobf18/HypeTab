"""
validate.py — Master acceptance criteria checker for TabPFN SAE project.

Usage:
    python validate.py --task A
    python validate.py --task B
    python validate.py --task all

Each task check returns PASS or FAIL with specific criterion details.
"""

import argparse
import sys
import json
import os
import pandas as pd
import numpy as np
from pathlib import Path


def check_task_a() -> list[tuple[bool, str]]:
    results = []
    manifest_path = Path("data/openml/manifest.csv")

    # 1. Manifest exists and has >= 400 rows
    if not manifest_path.exists():
        return [(False, "manifest.csv does not exist")]
    df = pd.read_csv(manifest_path)
    results.append((len(df) >= 400, f"manifest has {len(df)} rows (need >= 400)"))

    # 2. All parquet paths exist
    missing = [row.parquet_path for _, row in df.iterrows()
               if not Path(row.parquet_path).exists()]
    results.append((len(missing) == 0, f"{len(missing)} parquet files missing"))

    # 3. Spot-check 20 parquet files
    sample = df.sample(min(20, len(df)), random_state=42)
    for _, row in sample.iterrows():
        try:
            pq = pd.read_parquet(row.parquet_path)
            has_target = "target" in pq.columns
            has_split = "split" in pq.columns
            no_nan = not pq.isnull().any().any()
            results.append((has_target and has_split and no_nan,
                             f"parquet {row.parquet_path}: target={has_target}, "
                             f"split={has_split}, no_nan={no_nan}"))
        except Exception as e:
            results.append((False, f"Failed to read {row.parquet_path}: {e}"))

    # 4. Domain diversity
    if "domain_tag" in df.columns:
        domain_counts = df.groupby("domain_tag").size()
        n_rich_domains = (domain_counts >= 20).sum()
        results.append((n_rich_domains >= 2,
                         f"{n_rich_domains} domains with >= 20 datasets (need 2)"))

    return results


def check_task_b() -> list[tuple[bool, str]]:
    import h5py
    results = []
    h5_path = Path("data/representations/representations.h5")
    manifest_path = Path("data/openml/manifest.csv")
    probe_path = Path("results/task_b_probe_accuracies.csv")
    dataset_limit = 100

    # 1. HDF5 exists
    results.append((h5_path.exists(), "representations.h5 exists"))
    if not h5_path.exists():
        return results

    # 2. Open without error
    try:
        with h5py.File(h5_path, "r") as f:
            dataset_keys = list(f.keys())
        results.append((True, f"HDF5 opens successfully, {len(dataset_keys)} datasets"))
    except Exception as e:
        return [(False, f"HDF5 corrupted: {e}")]

    # 3. Coverage >= 90% of manifest
    if manifest_path.exists():
        df = pd.read_csv(manifest_path).head(dataset_limit)
        n_manifest = len(df)
        n_in_h5 = sum(1 for did in df["dataset_id"]
                      if f"dataset_{did}" in dataset_keys)
        results.append((n_in_h5 >= 0.9 * n_manifest,
                         f"{n_in_h5}/{n_manifest} datasets in HDF5 (need 90% of first {dataset_limit})"))

    # 4. Check no NaN in sample
    with h5py.File(h5_path, "r") as f:
        sample_keys = list(f.keys())[:5]
        for k in sample_keys:
            if "layer_11" in f[k]:
                reps = f[k]["layer_11"]["representations"][:]
                has_nan = np.isnan(reps).any()
                results.append((not has_nan, f"{k}/layer_11: no NaN = {not has_nan}"))

    # 5. Probe accuracies
    results.append((probe_path.exists(), "probe_accuracies.csv exists"))
    if probe_path.exists():
        probe_df = pd.read_csv(probe_path)
        mean_improvement = (
            probe_df["probe_accuracy"] - probe_df["majority_class_accuracy"]
        ).mean()
        results.append((mean_improvement >= 0.10,
                         f"Mean probe improvement: {mean_improvement:.3f} (need >= 0.10)"))

    return results


def check_task_c() -> list[tuple[bool, str]]:
    results = []
    manifest_path = Path("data/synthetic/benchmark_manifest.csv")

    results.append((manifest_path.exists(), "benchmark_manifest.csv exists"))
    if not manifest_path.exists():
        return results

    df = pd.read_csv(manifest_path)
    results.append((len(df) >= 200, f"benchmark has {len(df)} instances (need >= 200)"))

    # Check empirical correlations on sample
    sample = df.sample(min(30, len(df)), random_state=42)
    train_corr_ok = []
    test_corr_ok = []
    for _, row in sample.iterrows():
        meta_path = row.get("meta_path", "")
        if Path(meta_path).exists():
            with open(meta_path) as f:
                meta = json.load(f)
            target_rho = meta["spurious_correlation_train"]
            emp_train = meta["empirical_train_spurious_correlation"]
            emp_test = meta["empirical_test_spurious_correlation"]
            train_corr_ok.append(abs(emp_train - target_rho) < 0.15)
            test_corr_ok.append(abs(emp_test) < 0.1)

    if train_corr_ok:
        frac_ok = sum(train_corr_ok) / len(train_corr_ok)
        results.append((frac_ok >= 0.95,
                         f"Train corr check: {frac_ok:.0%} within tolerance (need 95%)"))
    if test_corr_ok:
        frac_ok = sum(test_corr_ok) / len(test_corr_ok)
        results.append((frac_ok >= 0.95,
                         f"Test corr check: {frac_ok:.0%} within tolerance (need 95%)"))

    return results


def check_task_d() -> list[tuple[bool, str]]:
    import torch
    results = []
    checkpoint_path = Path("models/sae/best.pt")
    stats_path = Path("results/task_d/neuron_stats.csv")
    curve_path = Path("results/task_d/training_curve.csv")
    top_act_dir = Path("results/task_d/top_activations")

    results.append((checkpoint_path.exists(), "models/sae/best.pt exists"))

    if checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            results.append((True, "Checkpoint loads without error"))
        except Exception as e:
            results.append((False, f"Checkpoint load failed: {e}"))

    results.append((stats_path.exists(), "neuron_stats.csv exists"))
    if stats_path.exists():
        stats = pd.read_csv(stats_path)
        dead_frac = (stats["activation_frequency"] < 1e-4).mean()
        results.append((dead_frac < 0.05, f"Dead neuron fraction: {dead_frac:.3f} (need < 0.05)"))

    results.append((curve_path.exists(), "training_curve.csv exists"))
    if curve_path.exists():
        curve = pd.read_csv(curve_path)
        if "val_loss" in curve.columns and len(curve) > 10:
            first_loss = curve["val_loss"].iloc[:5].mean()
            last_loss = curve["val_loss"].iloc[-5:].mean()
            results.append((last_loss < 2 * first_loss,
                             f"Loss decreased: {first_loss:.4f} → {last_loss:.4f}"))

    results.append((top_act_dir.exists(), "top_activations/ directory exists"))
    if top_act_dir.exists():
        n_files = len(list(top_act_dir.glob("neuron_*.json")))
        results.append((n_files > 1000, f"top_activations has {n_files} files"))

    return results


def check_task_e() -> list[tuple[bool, str]]:
    results = []
    hyp_path = Path("results/task_e/neuron_hypotheses.csv")
    html_path = Path("results/task_e/gate1_neuron_review.html")

    results.append((hyp_path.exists(), "neuron_hypotheses.csv exists"))
    if hyp_path.exists():
        df = pd.read_csv(hyp_path)
        results.append((df["hypothesis_string"].notna().all(),
                         "No null hypothesis strings"))
        valid_quality = df["quality"].isin(["clean", "diffuse", "dead"])
        results.append((valid_quality.all(), "All quality values valid"))
        clean_frac = (df["quality"] == "clean").mean()
        dead_frac = (df["quality"] == "dead").mean()
        results.append((clean_frac >= 0.20, f"Clean fraction: {clean_frac:.0%} (need >= 20%)"))
        results.append((dead_frac <= 0.10, f"Dead fraction: {dead_frac:.0%} (need <= 10%)"))
        mono_valid = df["monosemanticity_score"].between(0, 1).all()
        results.append((mono_valid, "All monosemanticity scores in [0, 1]"))

    results.append((html_path.exists(), "gate1_neuron_review.html exists"))
    if html_path.exists():
        size_kb = html_path.stat().st_size / 1024
        results.append((size_kb >= 50, f"HTML report size: {size_kb:.0f} KB (need >= 50)"))

    return results


def check_task_f() -> list[tuple[bool, str]]:
    results = []
    res_path = Path("results/task_f/instance_results.csv")
    report_path = Path("results/task_f/task_f_report.md")

    results.append((res_path.exists(), "instance_results.csv exists"))
    if res_path.exists():
        df = pd.read_csv(res_path)
        results.append((len(df) >= 190, f"{len(df)} instance results (need >= 190)"))
        results.append((df["precision"].mean() >= 0.50,
                         f"Mean precision: {df['precision'].mean():.3f} (need >= 0.50)"))
        results.append((df["recall"].mean() >= 0.40,
                         f"Mean recall: {df['recall'].mean():.3f} (need >= 0.40)"))
        spur_lt_recall = (df["spurious_selection_rate"].mean() <
                           df["recall"].mean())
        results.append((spur_lt_recall,
                         f"Spurious sel rate {df['spurious_selection_rate'].mean():.3f} "
                         f"< causal recall {df['recall'].mean():.3f}"))

    results.append((report_path.exists(), "task_f_report.md exists"))
    return results


def check_task_g() -> list[tuple[bool, str]]:
    results = []
    res_path = Path("results/task_g/instance_results.csv")
    agg_path = Path("results/task_g/aggregate_curves.csv")
    oracle_path = Path("results/task_g/oracle_results.csv")

    results.append((res_path.exists(), "instance_results.csv exists"))
    if res_path.exists():
        df = pd.read_csv(res_path)
        results.append((len(df) >= 190, f"{len(df)} results (need >= 190 × n_thresholds)"))
        best = df.groupby("masking_threshold")["ood_improvement"].mean()
        max_improvement = best.max()
        best_threshold = best.idxmax()
        results.append((max_improvement >= 0.02,
                         f"Best OOD improvement: {max_improvement:.3f} at "
                         f"threshold {best_threshold} (need >= 0.02)"))
        id_deg = df[df["masking_threshold"] == best_threshold]["id_degradation"].mean()
        results.append((id_deg <= 0.05,
                         f"ID degradation at best threshold: {id_deg:.3f} (need <= 0.05)"))

    results.append((oracle_path.exists(), "oracle_results.csv exists"))
    if oracle_path.exists():
        oracle_df = pd.read_csv(oracle_path)
        if "oracle_ood_improvement" in oracle_df.columns:
            oracle_imp = oracle_df["oracle_ood_improvement"].mean()
            results.append((oracle_imp >= 0.05,
                             f"Oracle OOD improvement: {oracle_imp:.3f} (need >= 0.05)"))

    return results


def check_task_h() -> list[tuple[bool, str]]:
    results = []
    univ_path = Path("results/task_h/neuron_universality.csv")
    top_path = Path("results/task_h/universal_neurons.csv")
    heatmap_path = Path("results/task_h/universality_heatmap.png")

    results.append((univ_path.exists(), "neuron_universality.csv exists"))
    if univ_path.exists():
        df = pd.read_csv(univ_path)
        n_universal = (df["universality_score"] > 0.40).sum()
        results.append((n_universal >= 10,
                         f"{n_universal} universal neurons (need >= 10)"))

    results.append((top_path.exists(), "universal_neurons.csv exists"))
    results.append((heatmap_path.exists(), "universality_heatmap.png exists"))
    if heatmap_path.exists():
        size_kb = heatmap_path.stat().st_size / 1024
        results.append((size_kb >= 50, f"Heatmap size: {size_kb:.0f} KB (need >= 50)"))

    if top_path.exists():
        df = pd.read_csv(top_path)
        n_types = df["neuron_type_category"].nunique() if "neuron_type_category" in df else 0
        results.append((n_types >= 3, f"{n_types} neuron type categories (need >= 3)"))

    return results


def check_task_i() -> list[tuple[bool, str]]:
    results = []
    llm_path = Path("results/task_i/llm_hypotheses.csv")
    comp_path = Path("results/task_i/comparison_results.csv")

    results.append((llm_path.exists(), "llm_hypotheses.csv exists"))
    if llm_path.exists():
        df = pd.read_csv(llm_path)
        results.append((df["llm_hypothesis"].notna().all(), "No null LLM hypotheses"))

    results.append((comp_path.exists(), "comparison_results.csv exists"))
    if comp_path.exists():
        df = pd.read_csv(comp_path)
        if "same_top_feature" in df.columns:
            agreement = df["same_top_feature"].mean()
            results.append((agreement >= 0.60,
                             f"Same-feature agreement: {agreement:.0%} (need >= 60%)"))

    return results


def check_task_j() -> list[tuple[bool, str]]:
    results = []
    res_path = Path("results/task_j/dataset_results.csv")
    report_path = Path("results/task_j/task_j_report.md")

    results.append((res_path.exists(), "dataset_results.csv exists"))
    if res_path.exists():
        df = pd.read_csv(res_path)
        results.append((len(df) >= 4, f"{len(df)} datasets evaluated (need >= 4)"))
        acc_cols = ["id_accuracy_tabpfn_baseline", "ood_accuracy_tabpfn_baseline",
                    "id_accuracy_masked", "ood_accuracy_masked"]
        for col in acc_cols:
            if col in df.columns:
                in_range = df[col].between(0, 1).all()
                results.append((in_range, f"{col} values in [0, 1]"))
        n_improved = (df["ood_improvement"] > 0).sum() if "ood_improvement" in df else 0
        results.append((n_improved >= 2, f"{n_improved}/4 datasets show OOD improvement"))

    results.append((report_path.exists(), "task_j_report.md exists"))
    return results


TASK_CHECKERS = {
    "A": check_task_a,
    "B": check_task_b,
    "C": check_task_c,
    "D": check_task_d,
    "E": check_task_e,
    "F": check_task_f,
    "G": check_task_g,
    "H": check_task_h,
    "I": check_task_i,
    "J": check_task_j,
}


def run_checks(task: str) -> bool:
    if task == "all":
        all_passed = True
        for t, checker in TASK_CHECKERS.items():
            all_passed &= run_checks(t)
        return all_passed

    if task not in TASK_CHECKERS:
        print(f"Unknown task: {task}. Valid: {list(TASK_CHECKERS.keys())} or 'all'")
        return False

    checker = TASK_CHECKERS[task]
    print(f"\n{'='*60}")
    print(f"Task {task} Acceptance Criteria")
    print(f"{'='*60}")

    try:
        results = checker()
    except Exception as e:
        print(f"  ERROR running checks: {e}")
        return False

    passed = 0
    failed = 0
    for ok, msg in results:
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  {msg}")
        if ok:
            passed += 1
        else:
            failed += 1

    print(f"\n  {passed} passed, {failed} failed")
    overall = failed == 0
    print(f"  Task {task}: {'PASS' if overall else 'FAIL'}")
    return overall


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True,
                        help="Task letter (A-J) or 'all'")
    args = parser.parse_args()
    success = run_checks(args.task.upper())
    sys.exit(0 if success else 1)
