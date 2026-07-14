"""
ablation_multiseed.py

Runs the full ablation study (Plain LSTM vs LSTM+Attention vs RATC-LSTM)
across multiple random seeds, then produces a mean±std summary table.

This is the statistically-rigorous comparison needed for Chapter 7 of the
report. A single-seed result can be dismissed as "lucky"; mean±std across
5+ seeds cannot.

Usage:
    python ablation_multiseed.py                      # 5 seeds, 6000 samples, 40 epochs
    python ablation_multiseed.py --seeds 3            # quick 3-seed run
    python ablation_multiseed.py --n-samples 3000     # faster run for testing

Outputs:
    results/multiseed/seed_<N>/ablation_results.json  — per-seed results
    results/multiseed/summary.json                    — aggregated mean±std
    results/multiseed/summary.csv                     — report-ready table
    results/multiseed/seed_<N>/<model>_confusion_matrix.png  — heatmaps
    results/multiseed/gate_evolution.png              — alpha/beta/gamma over seeds
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np


MODELS = ["plain_lstm", "lstm_attention", "ratc_lstm"]
METRICS = ["accuracy", "macro_f1", "critical_recall", "macro_precision", "macro_recall"]


def run_one_seed(seed: int, n_samples: int, epochs: int, results_dir: str) -> dict:
    """Spawns train.py for a given seed and returns its results dict."""
    seed_results_dir = os.path.join(results_dir, f"seed_{seed}")
    os.makedirs(seed_results_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Running seed={seed}  (results → {seed_results_dir})")
    print(f"{'='*60}")

    cmd = [
        sys.executable, "train.py",
        "--seed", str(seed),
        "--n-samples", str(n_samples),
        "--epochs", str(epochs),
        "--results-dir", seed_results_dir,
        "--ckpt-dir", os.path.join(seed_results_dir, "checkpoints"),
    ]
    result = subprocess.run(cmd, check=True)

    json_path = os.path.join(seed_results_dir, "ablation_results.json")
    with open(json_path) as f:
        return json.load(f)


def aggregate(all_results: dict) -> dict:
    """
    all_results: {seed: {model: {metric: value, ...}}}
    Returns: {model: {metric: {'mean': float, 'std': float}}}
    """
    summary = {}
    for model in MODELS:
        summary[model] = {}
        for metric in METRICS:
            vals = [all_results[seed][model][metric] for seed in all_results if model in all_results[seed]]
            summary[model][metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
    return summary


def print_summary_table(summary: dict):
    """Pretty-print the mean±std table to stdout, with a verdict derived
    from the actual numbers rather than a fixed, hardcoded claim."""
    print("\n" + "="*80)
    print("MULTI-SEED ABLATION SUMMARY")
    print("="*80)

    header_metrics = ["accuracy", "macro_f1", "critical_recall"]
    col_w = 22

    # Header
    print(f"\n{'Model':<20}", end="")
    for m in header_metrics:
        label = m.replace("_", " ").title()
        print(f"{label:^{col_w}}", end="")
    print()
    print("-" * (20 + col_w * len(header_metrics)))

    for model in MODELS:
        label = model.replace("_", " ").replace("lstm", "LSTM").replace("ratc", "RATC")
        print(f"{label:<20}", end="")
        for metric in header_metrics:
            entry = summary[model][metric]
            cell = f"{entry['mean']:.4f} ± {entry['std']:.4f}"
            print(f"{cell:^{col_w}}", end="")
        print()

    print()
    print("Note: Results on synthetic dataset — see synthetic_data_gen.py honesty note.")

    # ── Determine which model actually wins on each headline metric,
    # rather than asserting a fixed conclusion regardless of the numbers.
    best_by_metric = {}
    for metric in header_metrics:
        best_model = max(MODELS, key=lambda m: summary[m][metric]["mean"])
        best_by_metric[metric] = best_model

    ratc_best_count = sum(1 for m in best_by_metric.values() if m == "ratc_lstm")
    if ratc_best_count == len(header_metrics):
        verdict = "RATC-LSTM outperformed both baselines on every headline metric."
    elif ratc_best_count == 0:
        verdict = ("RATC-LSTM did NOT outperform the baselines on any headline metric "
                   "in this run — report this honestly rather than claiming a win.")
    else:
        verdict = ("RATC-LSTM outperformed on some but not all headline metrics — "
                   "mixed result, discuss per-metric in the report rather than "
                   "asserting an overall win.")

    print(verdict)
    for metric in header_metrics:
        print(f"  Best on {metric}: {best_by_metric[metric]}")
    print()
    print("Real-world validation requires NASA GFMS + ERA5 data (future work);")
    print("this comparison is on the synthetic dataset only.")
    print("="*80)


def save_summary_csv(summary: dict, path: str):
    with open(path, "w") as f:
        f.write("model,accuracy_mean,accuracy_std,macro_f1_mean,macro_f1_std,"
                "critical_recall_mean,critical_recall_std,"
                "macro_precision_mean,macro_precision_std,"
                "macro_recall_mean,macro_recall_std\n")
        for model in MODELS:
            row = [model]
            for metric in METRICS:
                entry = summary[model][metric]
                row += [f"{entry['mean']:.4f}", f"{entry['std']:.4f}"]
            f.write(",".join(row) + "\n")
    print(f"Saved summary CSV → {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-seed ablation study for RATC-LSTM vs baselines"
    )
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of seeds (default: 5; uses seeds 42,123,256,789,999)")
    parser.add_argument("--n-samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--results-dir", default="results/multiseed")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip seeds whose results already exist")
    args = parser.parse_args()

    seed_list = [42, 123, 256, 789, 999, 314, 271, 1618, 2718, 3141][:args.seeds]

    os.makedirs(args.results_dir, exist_ok=True)

    all_results = {}
    for seed in seed_list:
        seed_json = os.path.join(args.results_dir, f"seed_{seed}", "ablation_results.json")
        if args.skip_existing and os.path.exists(seed_json):
            print(f"[skip] seed={seed} — results already exist at {seed_json}")
            with open(seed_json) as f:
                all_results[seed] = json.load(f)
            continue

        seed_results = run_one_seed(
            seed=seed,
            n_samples=args.n_samples,
            epochs=args.epochs,
            results_dir=args.results_dir,
        )
        all_results[seed] = seed_results

        # Save intermediate aggregate so a crash doesn't lose everything
        summary = aggregate(all_results)
        with open(os.path.join(args.results_dir, "summary_partial.json"), "w") as f:
            json.dump(summary, f, indent=2)

    # Final aggregate
    summary = aggregate(all_results)

    summary_json = os.path.join(args.results_dir, "summary.json")
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full summary JSON → {summary_json}")

    save_summary_csv(summary, os.path.join(args.results_dir, "summary.csv"))
    print_summary_table(summary)

    print(f"\nAll seed results saved under: {args.results_dir}/")
    print("Use results/multiseed/summary.csv directly in your Chapter 7 comparison table.")


if __name__ == "__main__":
    main()