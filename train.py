"""
train.py

Trains and compares THREE models — this is the ablation study your
report's Chapter 7 needs (Plain LSTM vs LSTM+Attention vs the proposed
RATC-LSTM):

    plain_lstm       — bidirectional LSTM, no attention
    lstm_attention   — bidirectional LSTM + standard additive attention (the "well-established" baseline)
    ratc_lstm        — proposed Risk-Aware Temporally Constrained Attention LSTM

By default this trains on the SYNTHETIC dataset from synthetic_data_gen.py
(see that file's docstring for why — no real GFMS/ERA5/multi-year
disaster-labelled dataset was available for this deployment). Swap in
real data by replacing synthetic_data_gen.generate_dataset() with a
loader for your real X/hazard/y arrays; the training loop itself does
not need to change.

Improvements in this version:
  - CosineAnnealingLR scheduler (training stability)
  - Gradient clipping (exploding-gradient prevention)
  - Per-epoch learnable gate logging (alpha/beta/gamma) for RATC-LSTM
  - Confusion matrix PNG saved per model
  - Per-class precision/recall in results JSON and CSV
  - torchinfo model summary (parameter count)

Usage:
    python train.py --epochs 40 --n-samples 6000
Outputs:
    checkpoints/<model_name>.pt        — best checkpoint per model
    results/ablation_results.json      — accuracy/precision/recall/F1 per model
    results/ablation_results.csv       — same, as a table for your report
    results/<model>_confusion_matrix.png
    results/<model>_gate_evolution.png (RATC-LSTM only)
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight

from model import MODEL_REGISTRY
from synthetic_data_gen import generate_dataset, RISK_LEVELS
from feature_engineering import NUM_FEATURES

# ── optional: matplotlib for confusion matrix / gate plots ──────────────────
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend (safe on headless servers)
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[train] matplotlib not found — confusion matrix / gate plots will be skipped. "
          "Install with: pip install matplotlib")

# ── optional: seaborn for nicer heatmaps ────────────────────────────────────
try:
    import seaborn as sns
    HAS_SNS = True
except ImportError:
    HAS_SNS = False


def to_loader(X, H, y, batch_size, shuffle):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(H, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, hb, yb in loader:
            xb, hb = xb.to(device), hb.to(device)
            logits, _ = model(xb, hb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(yb.numpy())

    acc = accuracy_score(all_true, all_preds)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        all_true, all_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(all_true, all_preds, labels=list(range(len(RISK_LEVELS))))

    # per-class breakdown
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(
        all_true, all_preds, average=None, zero_division=0,
        labels=list(range(len(RISK_LEVELS)))
    )
    critical_recall = float(rec_per[4]) if len(rec_per) > 4 else None

    return {
        "accuracy": float(acc),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "critical_recall": critical_recall,
        "confusion_matrix": cm.tolist(),
        "per_class_precision": prec_per.tolist(),
        "per_class_recall": rec_per.tolist(),
        "per_class_f1": f1_per.tolist(),
    }


def save_confusion_matrix(cm, labels, model_name, results_dir):
    """Save a styled confusion matrix heatmap as a PNG."""
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    cm_arr = np.array(cm)
    if HAS_SNS:
        sns.heatmap(
            cm_arr, annot=True, fmt="d",
            xticklabels=labels, yticklabels=labels,
            cmap="Blues", ax=ax,
            linewidths=0.5, linecolor="#334155",
        )
    else:
        im = ax.imshow(cm_arr, cmap="Blues", aspect="auto")
        fig.colorbar(im, ax=ax)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center",
                        fontsize=9, color="black")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted label", labelpad=10)
    ax.set_ylabel("True label", labelpad=10)
    display_name = model_name.replace("_", " ").upper()
    ax.set_title(f"{display_name} — Confusion Matrix\n(synthetic dataset)", pad=14)
    fig.tight_layout()
    path = os.path.join(results_dir, f"{model_name}_confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved confusion matrix → {path}")


def save_gate_evolution(gate_history: list, model_name: str, results_dir: str):
    """Plot alpha, beta, gamma gates vs training epoch for RATC-LSTM."""
    if not HAS_MPL or not gate_history:
        return
    epochs_list = [g["epoch"] for g in gate_history]
    alphas = [g["alpha"] for g in gate_history]
    betas = [g["beta"] for g in gate_history]
    gammas = [g["gamma"] for g in gate_history]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, vals, name, color in zip(
        axes,
        [alphas, betas, gammas],
        ["α (hazard gate)", "β (recency gate)", "γ (decay rate)"],
        ["#3b82f6", "#22c55e", "#f97316"],
    ):
        ax.plot(epochs_list, vals, color=color, linewidth=2)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle(
        "RATC-LSTM Learnable Gate Evolution\n"
        "α and β show how much the model learned to trust domain signals\n"
        "vs. pure data-driven attention",
        fontsize=11, y=1.04,
    )
    fig.tight_layout()
    path = os.path.join(results_dir, f"{model_name}_gate_evolution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved gate evolution plot → {path}")


def print_model_summary(model, model_name: str):
    """Print parameter count (torchinfo if available, else manual count)."""
    try:
        from torchinfo import summary as ti_summary
        print(f"\n  [{model_name}] Model architecture summary:")
        ti_summary(model, input_data=(
            torch.randn(1, 30, NUM_FEATURES),
            torch.rand(1, 30),
        ), verbose=1, depth=3)
    except ImportError:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  [{model_name}] Total params: {total:,}  Trainable: {trainable:,}")


def train_one_model(name, model_cls, splits, args, device, norm_stats):
    print(f"\n=== Training {name} ===")
    X_train, H_train, y_train = splits["train"]
    X_val, H_val, y_val = splits["val"]
    X_test, H_test, y_test = splits["test"]

    train_loader = to_loader(X_train, H_train, y_train, args.batch_size, shuffle=True)
    val_loader = to_loader(X_val, H_val, y_val, args.batch_size, shuffle=False)
    test_loader = to_loader(X_test, H_test, y_test, args.batch_size, shuffle=False)

    model = model_cls(num_features=NUM_FEATURES, num_classes=len(RISK_LEVELS)).to(device)
    print_model_summary(model, name)

    class_weights = compute_class_weight(
        "balanced", classes=np.arange(len(RISK_LEVELS)), y=y_train
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ── Improvement #4: Cosine Annealing LR scheduler ──────────────────────
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    best_val_f1 = -1
    patience_counter = 0
    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(args.ckpt_dir, f"{name}.pt")

    gate_history = []  # for RATC-LSTM gate evolution plot

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, hb, yb in train_loader:
            xb, hb, yb = xb.to(device), hb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb, hb)
            loss = criterion(logits, yb)
            loss.backward()

            # ── Improvement #7: Gradient clipping ──────────────────────────
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            total_loss += loss.item() * xb.size(0)

        scheduler.step()  # update LR at end of each epoch

        train_loss = total_loss / len(X_train)
        val_metrics = evaluate(model, val_loader, device)
        lr_now = scheduler.get_last_lr()[0]

        # ── Improvement #3: Log learnable gates for RATC-LSTM ──────────────
        gate_str = ""
        if name == "ratc_lstm" and hasattr(model, "attention"):
            alpha = model.attention.alpha.item()
            beta = model.attention.beta.item()
            gamma = torch.nn.functional.softplus(model.attention.raw_gamma).item()
            gate_str = f" | α={alpha:.3f} β={beta:.3f} γ={gamma:.3f}"
            gate_history.append({
                "epoch": epoch, "alpha": alpha, "beta": beta, "gamma": gamma,
            })

        print(
            f"  epoch {epoch:03d} | loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['macro_f1']:.4f} | "
            f"lr={lr_now:.2e}{gate_str}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_features": NUM_FEATURES,
                    "num_classes": len(RISK_LEVELS),
                    "model_name": name,
                    "norm_stats": norm_stats,
                    "gate_history": gate_history,
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  early stopping at epoch {epoch} (patience={args.patience})")
                break

    # ── Reload best checkpoint before final test evaluation ─────────────────
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device)

    print(
        f"  TEST  | acc={test_metrics['accuracy']:.4f} | "
        f"macro_f1={test_metrics['macro_f1']:.4f} | "
        f"critical_recall={test_metrics['critical_recall']:.4f}"
    )

    # Per-class breakdown
    print("  Per-class recall:")
    for cls_idx, (lvl, rec) in enumerate(zip(RISK_LEVELS, test_metrics["per_class_recall"])):
        print(f"    {lvl:<12}: {rec:.4f}")

    # ── Improvement #2: Save confusion matrix ───────────────────────────────
    save_confusion_matrix(
        test_metrics["confusion_matrix"], RISK_LEVELS, name, args.results_dir
    )

    # ── Improvement #3: Save gate evolution plot ────────────────────────────
    if gate_history:
        save_gate_evolution(gate_history, name, args.results_dir)

    return test_metrics


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Generating synthetic dataset (n_samples={args.n_samples}, seed={args.seed})...")
    splits, norm_stats = generate_dataset(n_samples=args.n_samples, seed=args.seed)
    for split_name, (X, H, y) in splits.items():
        counts = np.bincount(y, minlength=5)
        class_dist = {lvl: int(c) for lvl, c in zip(RISK_LEVELS, counts)}
        print(f"  {split_name}: {X.shape[0]} samples | class dist: {class_dist}")

    os.makedirs(args.results_dir, exist_ok=True)
    json_path = os.path.join(args.results_dir, "ablation_results.json")
    results = {}
    if os.path.exists(json_path):
        with open(json_path) as f:
            results = json.load(f)

    selected = args.models.split(",") if args.models else list(MODEL_REGISTRY.keys())
    for name in selected:
        cls = MODEL_REGISTRY[name]
        results[name] = train_one_model(name, cls, splits, args, device, norm_stats)
        # save incrementally so a long multi-model run isn't lost if interrupted
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    # ── Improvement #5: Extended CSV with per-class breakdown ───────────────
    csv_path = os.path.join(args.results_dir, "ablation_results.csv")
    with open(csv_path, "w") as f:
        # Macro metrics
        f.write("model,accuracy,macro_precision,macro_recall,macro_f1,critical_recall")
        # Per-class recall columns
        for lvl in RISK_LEVELS:
            f.write(f",recall_{lvl.lower().replace(' ', '_')}")
        # Per-class precision columns
        for lvl in RISK_LEVELS:
            f.write(f",precision_{lvl.lower().replace(' ', '_')}")
        f.write("\n")

        for name, m in results.items():
            f.write(
                f"{name},{m['accuracy']:.4f},{m['macro_precision']:.4f},"
                f"{m['macro_recall']:.4f},{m['macro_f1']:.4f},{m['critical_recall']:.4f}"
            )
            for r in m.get("per_class_recall", [None] * 5):
                f.write(f",{r:.4f}" if r is not None else ",N/A")
            for p in m.get("per_class_precision", [None] * 5):
                f.write(f",{p:.4f}" if p is not None else ",N/A")
            f.write("\n")

    print(f"\nSaved ablation results to {json_path} and {csv_path}")
    print("\n=== ABLATION SUMMARY (synthetic dataset — see synthetic_data_gen.py docstring) ===")
    print(f"{'Model':<18}{'Accuracy':<12}{'Macro-F1':<12}{'Critical Recall':<18}{'Macro-Prec':<14}")
    for name, m in results.items():
        print(
            f"{name:<18}{m['accuracy']:<12.4f}{m['macro_f1']:<12.4f}"
            f"{m['critical_recall']:<18.4f}{m['macro_precision']:<14.4f}"
        )
    print("\nFor a statistically rigorous comparison, run: python ablation_multiseed.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--models", default="",
                        help="comma-separated subset, e.g. 'ratc_lstm' (default: all)")
    args = parser.parse_args()
    main(args)
