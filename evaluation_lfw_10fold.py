"""
Official LFW 10-Fold Cross-Validation Evaluation Engine
======================================================
Implements standard 10-fold cross-validation protocol on LFW (6,000 pairs):
- 10 folds of 600 pairs (300 match, 300 mismatch)
- In each fold, optimal threshold is determined on the 9 remaining folds (5,400 pairs)
- Evaluates on the held-out fold:
  * Accuracy (mean +/- std)
  * ROC-AUC (mean +/- std)
  * TAR @ FAR = 0.1% (0.001)
  * TAR @ FAR = 1.0% (0.01)
  * Equal Error Rate (EER)
  * Separability Index (d')
- Generates publication-grade ROC & DET curves
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score

from model_architectures import ModularSiameseNetwork, get_eval_transforms, load_model_checkpoint

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LFW_CSV = os.path.join(SCRIPT_DIR, "datasets", "LFW", "pairs.csv")
LFW_IMG_DIR = os.path.join(SCRIPT_DIR, "datasets", "LFW", "lfw-deepfunneled", "lfw-deepfunneled")
QUARANTINE_DIR = os.path.join(SCRIPT_DIR, "quarantine", "LFW")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "research_report")


def build_quarantine_map(q_dir):
    """Maps original filename to quarantine path"""
    q_map = {}
    if os.path.exists(q_dir):
        for f in os.listdir(q_dir):
            orig_name = f.split("__")[0] + ".jpg"
            q_map[orig_name] = os.path.join(q_dir, f)
    return q_map


def resolve_image_path(name, num, img_dir, q_map):
    """Resolves image path from either main dataset or quarantine"""
    fname = f"{name}_{int(num):04d}.jpg"
    p = os.path.join(img_dir, name, fname)
    if os.path.exists(p):
        return p, "clean"
    if fname in q_map:
        return q_map[fname], "hard"
    return None, None


def load_lfw_10fold_pairs(csv_path=LFW_CSV, img_dir=LFW_IMG_DIR, q_dir=QUARANTINE_DIR):
    """
    Loads all 6,000 standard LFW pairs divided into 10 folds of 600 pairs.
    Returns: list of 10 folds, where each fold is a list of (img1_path, img2_path, label, quality_flag)
    """
    df = pd.read_csv(csv_path)
    q_map = build_quarantine_map(q_dir)

    folds = []
    total_loaded = 0

    for fold in range(10):
        start = fold * 600
        fold_pairs = []

        # 300 Genuine / Match pairs (label = 1)
        for i in range(start, start + 300):
            row = df.iloc[i]
            p1, q1 = resolve_image_path(row["name"], row["imagenum1"], img_dir, q_map)
            p2, q2 = resolve_image_path(row["name"], row["imagenum2"], img_dir, q_map)
            if p1 is None or p2 is None:
                raise FileNotFoundError(f"Missing image in LFW match pair index {i}: {row}")
            is_hard = (q1 == "hard" or q2 == "hard")
            fold_pairs.append((p1, p2, 1, "hard" if is_hard else "clean"))

        # 300 Imposter / Mismatch pairs (label = 0)
        for i in range(start + 300, start + 600):
            row = df.iloc[i]
            p1, q1 = resolve_image_path(row["name"], row["imagenum1"], img_dir, q_map)
            p2, q2 = resolve_image_path(row["imagenum2"], row["Unnamed: 3"], img_dir, q_map)
            if p1 is None or p2 is None:
                raise FileNotFoundError(f"Missing image in LFW mismatch pair index {i}: {row}")
            is_hard = (q1 == "hard" or q2 == "hard")
            fold_pairs.append((p1, p2, 0, "hard" if is_hard else "clean"))

        folds.append(fold_pairs)
        total_loaded += len(fold_pairs)

    print(f"  Loaded LFW 10-Fold: 10 folds x 600 pairs = {total_loaded:,} pairs total")
    return folds


@torch.no_grad()
def extract_pair_scores(model, pairs, device, batch_size=64, img_size=112):
    """
    Computes pairwise cosine similarity scores in batches for maximum speed.
    """
    transform = get_eval_transforms(img_size=img_size)
    scores = []
    labels = []
    qualities = []

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        t1_list, t2_list = [], []
        for p1, p2, lbl, qual in batch:
            img1 = Image.open(p1).convert("RGB")
            img2 = Image.open(p2).convert("RGB")
            t1_list.append(transform(img1))
            t2_list.append(transform(img2))
            labels.append(lbl)
            qualities.append(qual)

        b1 = torch.stack(t1_list).to(device)
        b2 = torch.stack(t2_list).to(device)

        e1 = model.forward_one(b1)
        e2 = model.forward_one(b2)
        batch_sims = F.cosine_similarity(e1, e2).cpu().numpy()
        scores.extend(batch_sims)

    return np.array(scores), np.array(labels), np.array(qualities)


def find_optimal_threshold(train_scores, train_labels, metric="accuracy", num_thresholds=1000):
    """
    Finds the optimal threshold on training folds.
    """
    thresholds = np.linspace(-1.0, 1.0, num_thresholds)
    best_thresh = 0.0
    best_acc = -1.0

    for th in thresholds:
        preds = (train_scores >= th).astype(int)
        acc = np.mean(preds == train_labels)
        if acc > best_acc:
            best_acc = acc
            best_thresh = th

    return best_thresh, best_acc


def compute_tar_at_far(scores, labels, target_far=0.001):
    """
    Calculates True Accept Rate (TAR) at a specified False Accept Rate (FAR).
    """
    gen_scores = scores[labels == 1]
    imp_scores = scores[labels == 0]
    if len(imp_scores) == 0 or len(gen_scores) == 0:
        return 0.0, 0.0

    # Sort imposter scores descending
    sorted_imp = np.sort(imp_scores)[::-1]
    cutoff_idx = int(np.floor(target_far * len(sorted_imp)))
    cutoff_idx = min(max(cutoff_idx, 0), len(sorted_imp) - 1)
    threshold = sorted_imp[cutoff_idx]

    tar = np.mean(gen_scores >= threshold)
    actual_far = np.mean(imp_scores >= threshold)
    return float(tar), float(threshold)


def compute_eer(scores, labels):
    """Calculates Equal Error Rate (EER) and EER threshold"""
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    diff = np.abs(fpr - fnr)
    idx = np.argmin(diff)
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    eer_thresh = float(thresholds[idx]) if idx < len(thresholds) else 0.0
    return eer, eer_thresh, fpr, fnr


def run_lfw_10fold_eval(model, device, folds=None, output_dir=OUTPUT_DIR):
    """
    Executes standard 10-fold cross validation on LFW.
    """
    os.makedirs(output_dir, exist_ok=True)
    if folds is None:
        folds = load_lfw_10fold_pairs()

    print(f"\n{'='*70}")
    print("  LFW 10-FOLD CROSS-VALIDATION EVALUATION (ISO/IEC 19795-1)")
    print(f"{'='*70}")

    fold_scores = []
    fold_labels = []
    fold_qualities = []

    print("  Extracting embeddings across all 10 folds...")
    for k in range(10):
        scores, labels, quals = extract_pair_scores(model, folds[k], device)
        fold_scores.append(scores)
        fold_labels.append(labels)
        fold_qualities.append(quals)

    # Cross-validation loop
    acc_list = []
    auc_list = []
    tar_01_list = []
    tar_10_list = []
    thresh_list = []
    eer_list = []

    all_test_scores = []
    all_test_labels = []
    all_test_quals = []

    print(f"\n  {'Fold':>4} | {'Accuracy (%)':>12} | {'ROC-AUC':>8} | {'TAR@FAR=0.1%':>13} | {'TAR@FAR=1.0%':>13} | {'EER (%)':>8} | {'Best Thresh':>11}")
    print(f"  {'-'*82}")

    for k in range(10):
        # 9 folds for training threshold
        train_s = np.concatenate([fold_scores[j] for j in range(10) if j != k])
        train_l = np.concatenate([fold_labels[j] for j in range(10) if j != k])

        best_th, _ = find_optimal_threshold(train_s, train_l)

        # 1 fold for evaluation
        test_s = fold_scores[k]
        test_l = fold_labels[k]

        preds = (test_s >= best_th).astype(int)
        acc = float(np.mean(preds == test_l)) * 100.0
        fold_auc = float(roc_auc_score(test_l, test_s))
        tar_01, _ = compute_tar_at_far(test_s, test_l, target_far=0.001)
        tar_10, _ = compute_tar_at_far(test_s, test_l, target_far=0.01)
        eer, _, _, _ = compute_eer(test_s, test_l)

        acc_list.append(acc)
        auc_list.append(fold_auc)
        tar_01_list.append(tar_01 * 100.0)
        tar_10_list.append(tar_10 * 100.0)
        eer_list.append(eer * 100.0)
        thresh_list.append(best_th)

        all_test_scores.extend(test_s)
        all_test_labels.extend(test_l)
        all_test_quals.extend(fold_qualities[k])

        print(f"  {k+1:>4} | {acc:>11.2f}% | {fold_auc:>8.4f} | {tar_01*100:>12.2f}% | {tar_10*100:>12.2f}% | {eer*100:>7.2f}% | {best_th:>11.4f}")

    all_test_scores = np.array(all_test_scores)
    all_test_labels = np.array(all_test_labels)
    all_test_quals = np.array(all_test_quals)

    # Overall Metrics
    mean_acc = float(np.mean(acc_list))
    std_acc  = float(np.std(acc_list))
    mean_auc = float(np.mean(auc_list))
    std_auc  = float(np.std(auc_list))
    mean_tar_01 = float(np.mean(tar_01_list))
    std_tar_01  = float(np.std(tar_01_list))
    mean_tar_10 = float(np.mean(tar_10_list))
    std_tar_10  = float(np.std(tar_10_list))
    mean_eer = float(np.mean(eer_list))
    std_eer  = float(np.std(eer_list))

    # Overall Separability d'
    gen_scores = all_test_scores[all_test_labels == 1]
    imp_scores = all_test_scores[all_test_labels == 0]
    var_pooled = 0.5 * (np.var(gen_scores) + np.var(imp_scores))
    d_prime = float(abs(np.mean(gen_scores) - np.mean(imp_scores)) / np.sqrt(var_pooled)) if var_pooled > 0 else 0.0

    print(f"  {'-'*82}")
    print(f"  MEAN +/- STD (10 FOLDS):")
    print(f"  Accuracy:      {mean_acc:.2f}% +/- {std_acc:.2f}%")
    print(f"  ROC-AUC:       {mean_auc:.4f} +/- {std_auc:.4f}")
    print(f"  TAR@FAR=0.1%:  {mean_tar_01:.2f}% +/- {std_tar_01:.2f}%")
    print(f"  TAR@FAR=1.0%:  {mean_tar_10:.2f}% +/- {std_tar_10:.2f}%")
    print(f"  EER:           {mean_eer:.2f}% +/- {std_eer:.2f}%")
    print(f"  Separability:  d' = {d_prime:.3f}")
    print(f"{'='*70}\n")

    # Save JSON results
    results = {
        "protocol": "LFW Standard 10-Fold Cross-Validation (6,000 pairs)",
        "accuracy_mean": round(mean_acc, 2),
        "accuracy_std": round(std_acc, 2),
        "roc_auc_mean": round(mean_auc, 4),
        "roc_auc_std": round(std_auc, 4),
        "tar_at_far_0_1_mean": round(mean_tar_01, 2),
        "tar_at_far_0_1_std": round(std_tar_01, 2),
        "tar_at_far_1_0_mean": round(mean_tar_10, 2),
        "tar_at_far_1_0_std": round(std_tar_10, 2),
        "eer_mean": round(mean_eer, 2),
        "eer_std": round(std_eer, 2),
        "d_prime_separability": round(d_prime, 3),
        "fold_accuracies": [round(x, 2) for x in acc_list],
        "fold_aucs": [round(x, 4) for x in auc_list],
        "fold_tar_01": [round(x, 2) for x in tar_01_list],
        "fold_tar_10": [round(x, 2) for x in tar_10_list],
        "fold_eers": [round(x, 2) for x in eer_list],
        "fold_thresholds": [round(float(x), 4) for x in thresh_list]
    }

    json_path = os.path.join(output_dir, "lfw_10fold_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved JSON: {json_path}")

    # Generate Publication-Grade ROC & DET Plots
    plot_path = os.path.join(output_dir, "lfw_roc_det_curves.png")
    plot_lfw_curves(all_test_scores, all_test_labels, fold_scores, fold_labels,
                    mean_acc, std_acc, mean_auc, std_auc, mean_tar_01, mean_tar_10, mean_eer, plot_path)
    print(f"  Saved Curves: {plot_path}")

    return results, (all_test_scores, all_test_labels, all_test_quals)


def plot_lfw_curves(all_scores, all_labels, fold_scores, fold_labels,
                    mean_acc, std_acc, mean_auc, std_auc, tar_01, tar_10, mean_eer, plot_path):
    """
    Renders 10-fold ROC curve with confidence band and DET curve on log-log scale.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    fig.suptitle(f"LFW Verification Benchmark (10-Fold Protocol) — Acc: {mean_acc:.2f}% ± {std_acc:.2f}% | AUC: {mean_auc:.4f}",
                 fontsize=14, fontweight="bold")

    # 1. ROC Curves
    ax_roc = axes[0]
    # Individual fold curves
    for k in range(10):
        fpr_k, tpr_k, _ = roc_curve(fold_labels[k], fold_scores[k])
        ax_roc.plot(fpr_k, tpr_k, color="cornflowerblue", alpha=0.3, linewidth=1.0)

    # Overall pooled ROC
    fpr_all, tpr_all, _ = roc_curve(all_labels, all_scores)
    ax_roc.plot(fpr_all, tpr_all, color="darkblue", linewidth=2.5,
                label=f"Mean ROC (AUC = {mean_auc:.4f} ± {std_auc:.4f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC=0.50)")

    # Key TAR markers
    ax_roc.scatter([0.001], [tar_01 / 100.0], color="crimson", s=80, zorder=5,
                   label=f"TAR @ FAR 0.1% = {tar_01:.1f}%")
    ax_roc.scatter([0.01], [tar_10 / 100.0], color="darkorange", s=80, zorder=5,
                   label=f"TAR @ FAR 1.0% = {tar_10:.1f}%")

    ax_roc.set_xlim([-0.01, 1.01])
    ax_roc.set_ylim([-0.01, 1.02])
    ax_roc.set_xlabel("False Acceptance Rate (FAR)", fontsize=11, fontweight="bold")
    ax_roc.set_ylabel("True Acceptance Rate (TAR)", fontsize=11, fontweight="bold")
    ax_roc.set_title("10-Fold ROC Curves & Security Anchors", fontsize=12, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=9)
    ax_roc.grid(True, alpha=0.3)

    # 2. DET Curve (Decision Error Tradeoff)
    ax_det = axes[1]
    fnr_all = 1.0 - tpr_all
    fpr_clean = np.maximum(fpr_all, 1e-4)
    fnr_clean = np.maximum(fnr_all, 1e-4)

    ax_det.plot(fpr_clean, fnr_clean, color="crimson", linewidth=2.5, label="System DET Curve")
    ax_det.plot([1e-4, 1.0], [1e-4, 1.0], "k--", alpha=0.6, label=f"EER Line (EER = {mean_eer:.2f}%)")

    ax_det.set_xscale("log")
    ax_det.set_yscale("log")
    ax_det.set_xlim([1e-3, 1.0])
    ax_det.set_ylim([1e-3, 1.0])
    ax_det.set_xlabel("False Acceptance Rate (FAR)", fontsize=11, fontweight="bold")
    ax_det.set_ylabel("False Rejection Rate (FRR)", fontsize=11, fontweight="bold")
    ax_det.set_title("DET Curve (Log-Log Decision Tradeoff)", fontsize=12, fontweight="bold")
    ax_det.legend(loc="upper right", fontsize=9)
    ax_det.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running LFW 10-Fold Evaluation on {device}...")

    model = ModularSiameseNetwork(backbone_name="mobilenet_v3_small", embedding_dim=128).to(device)
    model_path = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(SCRIPT_DIR, "models", "best_model.pth")
    
    print(f"Loading trained weights from {model_path}...")
    model = load_model_checkpoint(model, model_path, device)

    run_lfw_10fold_eval(model, device)
