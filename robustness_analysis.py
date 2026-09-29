"""
Robustness & Hard-Case Failure Analysis Engine
=============================================
Reuses the QC pipeline criteria (blur, darkness, brightness, compression)
to isolate and evaluate:
1. Clean Subset vs Hard Subset degradation on LFW verification pairs
2. Quantitative biometric degradation (Accuracy, EER, TAR@FAR, d')
3. Qualitative Failure Case Analysis:
   - False Accepts (Different persons misclassified as Same)
   - False Rejects (Same person misclassified as Different)
"""

import os
import sys
import json
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from model_architectures import ModularSiameseNetwork, get_eval_transforms, load_model_checkpoint
from evaluation_lfw_10fold import load_lfw_10fold_pairs, extract_pair_scores

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "research_report")


def compute_metrics_for_subset(scores, labels, name="Subset"):
    """Computes comprehensive verification metrics for a specific subset"""
    if len(scores) == 0:
        return {}

    thresholds = np.linspace(-1.0, 1.0, 1000)
    best_acc = 0.0
    best_th = 0.0
    for th in thresholds:
        acc = np.mean((scores >= th) == labels)
        if acc > best_acc:
            best_acc = acc
            best_th = th

    roc_auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.0

    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    diff = np.abs(fpr - fnr)
    idx = np.argmin(diff)
    eer = float((fpr[idx] + fnr[idx]) / 2.0)

    gen_scores = scores[labels == 1]
    imp_scores = scores[labels == 0]

    def get_tar(target_far):
        sorted_imp = np.sort(imp_scores)[::-1]
        c_idx = int(np.floor(target_far * len(sorted_imp)))
        c_idx = min(max(c_idx, 0), len(sorted_imp) - 1)
        th = sorted_imp[c_idx]
        return float(np.mean(gen_scores >= th))

    tar_01 = get_tar(0.001)
    tar_10 = get_tar(0.01)

    var_p = 0.5 * (np.var(gen_scores) + np.var(imp_scores))
    d_prime = float(abs(np.mean(gen_scores) - np.mean(imp_scores)) / np.sqrt(var_p)) if var_p > 0 else 0.0

    return {
        "subset": name,
        "count": len(scores),
        "genuine_count": int(np.sum(labels == 1)),
        "imposter_count": int(np.sum(labels == 0)),
        "accuracy_percent": round(best_acc * 100.0, 2),
        "roc_auc": round(roc_auc, 4),
        "eer_percent": round(eer * 100.0, 2),
        "tar_at_far_0_1_percent": round(tar_01 * 100.0, 2),
        "tar_at_far_1_0_percent": round(tar_10 * 100.0, 2),
        "d_prime_separability": round(d_prime, 3),
        "threshold": round(float(best_th), 4),
    }


def run_robustness_analysis(model, device, output_dir=OUTPUT_DIR):
    """
    Evaluates Clean vs Hard subsets and visualizes failure cases.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*70}")
    print("  ROBUSTNESS & HARD-CASE ANALYSIS (CLEAN VS HARD SUBSETS)")
    print(f"{'='*70}")

    # 1. Load all 6,000 LFW pairs
    folds = load_lfw_10fold_pairs()
    all_pairs = []
    for f in folds:
        all_pairs.extend(f)

    # 2. Extract scores and quality tags
    print(f"  Extracting embeddings for {len(all_pairs):,} pairs...")
    scores, labels, qualities = extract_pair_scores(model, all_pairs, device)

    clean_mask = (qualities == "clean")
    hard_mask  = (qualities == "hard")

    clean_scores, clean_labels = scores[clean_mask], labels[clean_mask]
    hard_scores,  hard_labels  = scores[hard_mask],  labels[hard_mask]

    print(f"  Clean Pairs (No QC defect):    {len(clean_scores):,} ({len(clean_scores)/len(scores):.1%})")
    print(f"  Hard Pairs  (Blur / Low-light):{len(hard_scores):,} ({len(hard_scores)/len(scores):.1%})")

    # Metrics
    full_metrics  = compute_metrics_for_subset(scores, labels, name="Full Set (6,000)")
    clean_metrics = compute_metrics_for_subset(clean_scores, clean_labels, name="Clean Subset (5,635)")
    hard_metrics  = compute_metrics_for_subset(hard_scores, hard_labels, name="Hard Subset (365)")

    deg_acc = clean_metrics["accuracy_percent"] - hard_metrics["accuracy_percent"]
    deg_eer = hard_metrics["eer_percent"] - clean_metrics["eer_percent"]
    deg_tar = clean_metrics["tar_at_far_1_0_percent"] - hard_metrics["tar_at_far_1_0_percent"]

    print(f"\n{'='*75}")
    print(f"  ROBUSTNESS DEGRADATION SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Subset':<22} | {'Pairs':>6} | {'Accuracy':>10} | {'ROC-AUC':>8} | {'EER':>8} | {'TAR@1.0%':>9} | {'d-prime':>7}")
    print(f"  {'-'*85}")
    for m in [clean_metrics, hard_metrics, full_metrics]:
        print(f"  {m['subset']:<22} | {m['count']:>6} | {m['accuracy_percent']:>9.2f}% | {m['roc_auc']:>8.4f} | {m['eer_percent']:>7.2f}% | {m['tar_at_far_1_0_percent']:>8.2f}% | {m['d_prime_separability']:>7.2f}")
    print(f"  {'-'*85}")
    print(f"  Performance Degradation on Hard Subset:")
    print(f"    - Accuracy Drop:  {deg_acc:+.2f}%")
    print(f"    - EER Increase:   {deg_eer:+.2f}%")
    print(f"    - TAR@1% Drop:    {deg_tar:+.2f}%")
    print(f"{'='*75}\n")

    # 3. Find Failure Cases
    # Decision threshold from full set
    decision_th = full_metrics["threshold"]
    preds = (scores >= decision_th).astype(int)

    false_accept_indices = np.where((labels == 0) & (preds == 1))[0]
    false_reject_indices = np.where((labels == 1) & (preds == 0))[0]

    print(f"  Identified Failure Cases:")
    print(f"    - False Accepts (Diff person -> Predicted SAME): {len(false_accept_indices):,}")
    print(f"    - False Rejects (Same person -> Predicted DIFF): {len(false_reject_indices):,}")

    # Save JSON
    results = {
        "full_metrics": full_metrics,
        "clean_metrics": clean_metrics,
        "hard_metrics": hard_metrics,
        "degradation": {
            "accuracy_drop_percent": round(deg_acc, 2),
            "eer_increase_percent": round(deg_eer, 2),
            "tar_drop_percent": round(deg_tar, 2),
        },
        "failure_counts": {
            "false_accepts": len(false_accept_indices),
            "false_rejects": len(false_reject_indices),
        }
    }
    json_path = os.path.join(output_dir, "robustness_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved JSON: {json_path}")

    # Plot Degradation curves
    rob_plot_path = os.path.join(output_dir, "robustness_report.png")
    plot_robustness_report(clean_metrics, hard_metrics, clean_scores, clean_labels,
                           hard_scores, hard_labels, rob_plot_path)
    print(f"  Saved Robustness Report: {rob_plot_path}")

    # Plot Qualitative Failure Cases
    fail_plot_path = os.path.join(output_dir, "failure_cases.png")
    plot_qualitative_failures(all_pairs, scores, labels, preds, decision_th,
                              false_accept_indices, false_reject_indices, fail_plot_path)
    print(f"  Saved Qualitative Failure Cases: {fail_plot_path}")

    return results


def plot_robustness_report(clean_m, hard_m, c_scores, c_labels, h_scores, h_labels, plot_path):
    """
    Renders score distribution comparisons and performance degradation chart.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    fig.suptitle("Robustness Analysis: Clean vs Hard QC Subset Verification", fontsize=14, fontweight="bold")

    # 1. Bar Chart Comparison
    ax_bar = axes[0]
    metrics = ["Accuracy (%)", "ROC-AUC (x100)", "TAR@1% (%)", "EER (%) [lower=better]"]
    clean_vals = [clean_m["accuracy_percent"], clean_m["roc_auc"] * 100.0, clean_m["tar_at_far_1_0_percent"], clean_m["eer_percent"]]
    hard_vals  = [hard_m["accuracy_percent"],  hard_m["roc_auc"] * 100.0,  hard_m["tar_at_far_1_0_percent"],  hard_m["eer_percent"]]

    x = np.arange(len(metrics))
    width = 0.35

    rects1 = ax_bar.bar(x - width/2, clean_vals, width, label="Clean Subset (n=5,635)", color="#2a9d8f")
    rects2 = ax_bar.bar(x + width/2, hard_vals,  width, label="Hard Subset (n=365)", color="#e76f51")

    ax_bar.set_ylabel("Score / Percentage", fontsize=11, fontweight="bold")
    ax_bar.set_title("Metric Comparison Across Data Quality", fontsize=12, fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metrics, fontsize=9, fontweight="bold")
    ax_bar.legend(loc="upper right", fontsize=9)
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.set_ylim([0, 115])

    for rects in [rects1, rects2]:
        for rect in rects:
            h = rect.get_height()
            ax_bar.annotate(f"{h:.1f}",
                            xy=(rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, fontweight="bold")

    # 2. Score Distributions: Clean vs Hard
    ax_dist = axes[1]
    ax_dist.hist(c_scores[c_labels == 1], bins=40, density=True, alpha=0.5, color="green", label="Clean Genuine (Same)")
    ax_dist.hist(c_scores[c_labels == 0], bins=40, density=True, alpha=0.5, color="red", label="Clean Imposter (Diff)")
    ax_dist.hist(h_scores[h_labels == 1], bins=25, density=True, histtype="step", linewidth=2.5, color="darkgreen", linestyle="--", label="Hard Genuine")
    ax_dist.hist(h_scores[h_labels == 0], bins=25, density=True, histtype="step", linewidth=2.5, color="darkred", linestyle="--", label="Hard Imposter")

    ax_dist.set_xlabel("Cosine Similarity Score", fontsize=11, fontweight="bold")
    ax_dist.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax_dist.set_title("Score Density: Clean vs Hard Distributions", fontsize=12, fontweight="bold")
    ax_dist.legend(loc="upper left", fontsize=8)
    ax_dist.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_qualitative_failures(all_pairs, scores, labels, preds, decision_th,
                              fa_idx, fr_idx, plot_path, n_samples=3):
    """
    Renders qualitative failure case panel showing 3 False Accepts and 3 False Rejects.
    """
    # Sort False Accepts by highest false similarity (worst errors)
    fa_sorted = sorted(fa_idx, key=lambda idx: scores[idx], reverse=True)[:n_samples]
    # Sort False Rejects by lowest genuine similarity (worst errors)
    fr_sorted = sorted(fr_idx, key=lambda idx: scores[idx])[:n_samples]

    total_rows = len(fa_sorted) + len(fr_sorted)
    if total_rows == 0:
        return

    fig, axes = plt.subplots(total_rows, 2, figsize=(8, 3.2 * total_rows), dpi=150)
    fig.suptitle(f"Qualitative Failure Case Analysis (Threshold = {decision_th:.3f})",
                 fontsize=14, fontweight="bold")

    row = 0
    # False Accepts: Different people -> Predicted Same
    for idx in fa_sorted:
        p1, p2, _, qual = all_pairs[idx]
        sim = scores[idx]
        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")

        axes[row, 0].imshow(img1)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(img2)
        axes[row, 1].axis("off")

        name1 = os.path.basename(os.path.dirname(p1))
        name2 = os.path.basename(os.path.dirname(p2))

        axes[row, 0].set_title(
            f"[FALSE ACCEPT] Sim: {sim:.3f} >= Thresh: {decision_th:.3f}\n"
            f"Ground Truth: DIFFERENT ({name1} vs {name2}) | Quality: {qual}",
            color="crimson", fontsize=8, fontweight="bold", loc="left"
        )
        row += 1

    # False Rejects: Same person -> Predicted Different
    for idx in fr_sorted:
        p1, p2, _, qual = all_pairs[idx]
        sim = scores[idx]
        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")

        axes[row, 0].imshow(img1)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(img2)
        axes[row, 1].axis("off")

        name = os.path.basename(os.path.dirname(p1))

        axes[row, 0].set_title(
            f"[FALSE REJECT] Sim: {sim:.3f} < Thresh: {decision_th:.3f}\n"
            f"Ground Truth: SAME ({name}) | Quality: {qual}",
            color="darkorange", fontsize=8, fontweight="bold", loc="left"
        )
        row += 1

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Robustness & Hard-Case Analysis on {device}...")

    model = ModularSiameseNetwork(backbone_name="mobilenet_v3_small", embedding_dim=128).to(device)
    model_path = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(SCRIPT_DIR, "models", "best_model.pth")

    print(f"Loading trained weights from {model_path}...")
    model = load_model_checkpoint(model, model_path, device)

    run_robustness_analysis(model, device)
