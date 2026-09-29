"""
Identical Twin Face Verification — Trio-Evaluation Protocol & Biometric Metrics
=============================================================================
Evaluates face recognition architectures under the 3-population Trio-Protocol:
  1. Genuine Pairs (Same Person)
  2. Twin Imposter Pairs (Biological Identical Twins - Extreme Hard Negative)
  3. General Imposter Pairs (Unrelated individuals)

Reports ISO/IEC 19795-1 standard biometric metrics:
  - Accuracy (10-fold cross-validated)
  - Twin-FAR (False Accept Rate on Twins: should be as low as possible)
  - General-FAR (False Accept Rate on unrelated people)
  - TAR @ FAR = 0.1% and TAR @ FAR = 1.0%
  - Equal Error Rate (EER)
  - d' Separability Index (Genuine vs Twin & Genuine vs General)

Usage:
  python evaluation_twin_verification.py --model_type dra_siamese
"""

import os
import sys
import json
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from model_architectures import (
    ModularSiameseNetwork,
    DualBranchTwinSiameseNet,
    get_eval_transforms,
    load_model_checkpoint
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_JSON = os.path.join(SCRIPT_DIR, "datasets", "TWINS_BENCHMARK", "twin_verification_pairs.json")
REPORT_DIR = os.path.join(SCRIPT_DIR, "research_report")
os.makedirs(REPORT_DIR, exist_ok=True)


class TwinPairsDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform or get_eval_transforms()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        img1 = Image.open(item["image1"]).convert("RGB")
        img2 = Image.open(item["image2"]).convert("RGB")
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, item["label"], item["is_twin"], item["group"], idx


def calculate_d_prime(pos_scores, neg_scores):
    mu_p, mu_n = np.mean(pos_scores), np.mean(neg_scores)
    var_p, var_n = np.var(pos_scores), np.var(neg_scores)
    denom = np.sqrt(0.5 * (var_p + var_n))
    return float((mu_p - mu_n) / denom) if denom > 1e-8 else 0.0


def calculate_eer(labels, scores):
    thresholds = np.linspace(-1.0, 1.0, 1000)
    best_eer = 1.0
    best_thresh = 0.0
    for t in thresholds:
        preds = (scores >= t).astype(int)
        far = np.sum((preds == 1) & (labels == 0)) / max(1, np.sum(labels == 0))
        frr = np.sum((preds == 0) & (labels == 1)) / max(1, np.sum(labels == 1))
        if abs(far - frr) < abs(best_eer):
            best_eer = (far + frr) / 2.0
            best_thresh = t
    return float(best_eer), float(best_thresh)


def calculate_tar_at_far(labels, scores, target_far=0.01):
    neg_scores = scores[labels == 0]
    pos_scores = scores[labels == 1]
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return 0.0, 0.0
    threshold = float(np.percentile(neg_scores, 100.0 * (1.0 - target_far)))
    tar = float(np.sum(pos_scores >= threshold) / len(pos_scores))
    return tar, threshold


def evaluate_twin_verification(model, device, pairs, n_splits=10):
    model.eval()
    dataset = TwinPairsDataset(pairs)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    all_scores = []
    all_labels = []
    all_is_twin = []
    all_groups = []

    print("[*] Extracting embeddings and computing similarity scores...")
    with torch.no_grad():
        for img1, img2, labels, is_twin, groups, _ in loader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            emb1, emb2 = model(img1, img2)
            sim = F.cosine_similarity(emb1, emb2).cpu().numpy()
            all_scores.extend(sim)
            all_labels.extend(labels.numpy())
            all_is_twin.extend(is_twin.numpy())
            all_groups.extend(groups)

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    all_is_twin = np.array(all_is_twin)
    all_groups = np.array(all_groups)

    # 10-Fold Cross-Validation for un-biased thresholding
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accs = []
    fold_thresholds = []

    for train_idx, val_idx in kf.split(all_scores):
        tr_scores, val_scores = all_scores[train_idx], all_scores[val_idx]
        tr_labels, val_labels = all_labels[train_idx], all_labels[val_idx]

        # Calibrate optimal threshold on training fold
        best_t, best_acc = 0.0, 0.0
        for t in np.linspace(-0.5, 0.9, 300):
            acc = np.mean((tr_scores >= t) == tr_labels)
            if acc > best_acc:
                best_acc = acc
                best_t = t

        # Evaluate on validation fold
        val_acc = np.mean((val_scores >= best_t) == val_labels)
        fold_accs.append(val_acc)
        fold_thresholds.append(best_t)

    calibrated_thresh = float(np.mean(fold_thresholds))
    predictions = (all_scores >= calibrated_thresh).astype(int)

    # Sub-group metrics
    genuine_mask = (all_groups == "genuine")
    twin_mask = (all_groups == "twin_imposter")
    general_mask = (all_groups == "general_imposter")

    # True Accept Rate on Genuine
    tar_genuine = float(np.mean(predictions[genuine_mask] == 1))

    # Twin-FAR: Proportion of identical twins falsely classified as the same person
    twin_far = float(np.mean(predictions[twin_mask] == 1))

    # General-FAR: Proportion of unrelated individuals falsely classified as the same person
    general_far = float(np.mean(predictions[general_mask] == 1))

    # Overall Metrics
    overall_acc = float(np.mean(fold_accs)) * 100.0
    overall_std = float(np.std(fold_accs)) * 100.0

    # Separability Indices
    genuine_scores = all_scores[genuine_mask]
    twin_scores = all_scores[twin_mask]
    general_scores = all_scores[general_mask]

    d_prime_twin = calculate_d_prime(genuine_scores, twin_scores)
    d_prime_general = calculate_d_prime(genuine_scores, general_scores)

    eer_overall, _ = calculate_eer(all_labels, all_scores)
    eer_twin, _ = calculate_eer(
        np.concatenate([all_labels[genuine_mask], all_labels[twin_mask]]),
        np.concatenate([genuine_scores, twin_scores])
    )

    tar_at_far_01, _ = calculate_tar_at_far(all_labels, all_scores, target_far=0.001)
    tar_at_far_1, _ = calculate_tar_at_far(all_labels, all_scores, target_far=0.01)

    results = {
        "overall_accuracy_mean": overall_acc,
        "overall_accuracy_std": overall_std,
        "calibrated_threshold": calibrated_thresh,
        "genuine_accept_rate": tar_genuine * 100.0,
        "twin_far": twin_far * 100.0,
        "general_far": general_far * 100.0,
        "d_prime_genuine_vs_twin": d_prime_twin,
        "d_prime_genuine_vs_general": d_prime_general,
        "eer_overall": eer_overall * 100.0,
        "eer_twin_specific": eer_twin * 100.0,
        "tar_at_far_0_1": tar_at_far_01 * 100.0,
        "tar_at_far_1_0": tar_at_far_1 * 100.0,
        "scores": {
            "genuine": genuine_scores.tolist(),
            "twin_imposter": twin_scores.tolist(),
            "general_imposter": general_scores.tolist(),
        }
    }
    return results


def plot_twin_biometric_report(results, output_png_path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 1. Latent Cosine Similarity Distribution
    ax1 = axes[0]
    sns.kdeplot(results["scores"]["genuine"], ax=ax1, label="Genuine (Same Person)", fill=True, color="#2ecc71", alpha=0.4, linewidth=2)
    sns.kdeplot(results["scores"]["twin_imposter"], ax=ax1, label=f"Twin Imposters (Extreme Hard Neg, d'={results['d_prime_genuine_vs_twin']:.2f})", fill=True, color="#e74c3c", alpha=0.4, linewidth=2)
    sns.kdeplot(results["scores"]["general_imposter"], ax=ax1, label=f"General Imposters (Unrelated, d'={results['d_prime_genuine_vs_general']:.2f})", fill=True, color="#3498db", alpha=0.3, linewidth=2)

    thresh = results["calibrated_threshold"]
    ax1.axvline(thresh, color="black", linestyle="--", linewidth=1.8, label=f"Calibrated Threshold ({thresh:.3f})")
    ax1.set_title("Identical Twin Latent Similarity Distributions", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Cosine Similarity", fontsize=11)
    ax1.set_ylabel("Density", fontsize=11)
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # 2. Key Biometric Metric Summary
    ax2 = axes[1]
    metrics = ["Overall Acc", "Genuine Accept", "Twin-FAR (Low=Good)", "General-FAR", "TAR@FAR=1.0%"]
    vals = [
        results["overall_accuracy_mean"],
        results["genuine_accept_rate"],
        results["twin_far"],
        results["general_far"],
        results["tar_at_far_1_0"]
    ]
    colors = ["#34495e", "#2ecc71", "#e74c3c", "#3498db", "#9b59b6"]
    bars = ax2.bar(metrics, vals, color=colors, width=0.55, edgecolor="black", alpha=0.85)

    for bar, val in zip(bars, vals):
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax2.set_title("Trio-Verification Biometric Audit Summary", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Percentage (%)", fontsize=11)
    ax2.set_ylim(0, 115)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_png_path, dpi=300)
    plt.close()
    print(f"[+] Saved twin evaluation report figure to: {output_png_path}")


def main():
    parser = argparse.ArgumentParser(description="Identical Twin Face Verification Evaluation Engine")
    parser.add_argument("--model_type", type=str, default="dra_siamese", choices=["dra_siamese", "standard_siamese"])
    parser.add_argument("--backbone", type=str, default="mobilenet_v3_small")
    parser.add_argument("--weights_path", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running on device: {device}")

    # Load benchmark pairs
    if not os.path.exists(BENCHMARK_JSON):
        print("[*] Benchmark JSON not found. Generating now...")
        from twin_dataset_builder import build_twin_benchmark_dataset
        build_twin_benchmark_dataset()

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        bench_data = json.load(f)
    pairs = bench_data["pairs"]
    print(f"[+] Loaded {len(pairs)} benchmark pairs from {BENCHMARK_JSON}")

    # Initialize model
    if args.model_type == "dra_siamese":
        print(f"[*] Initializing Dual-Branch Region-Aware Network (DRA-Siamese with CBAM)...")
        model = DualBranchTwinSiameseNet(backbone_name=args.backbone, embedding_dim=128, pretrained=True)
    else:
        print(f"[*] Initializing Standard Siamese Network...")
        model = ModularSiameseNetwork(backbone_name=args.backbone, embedding_dim=128, pretrained=True)

    if args.weights_path and os.path.exists(args.weights_path):
        print(f"[*] Loading custom weights from {args.weights_path}")
        model = load_model_checkpoint(model, args.weights_path, device)
    else:
        # Load baseline weights if available for feature initialization
        base_ckpt = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
        if os.path.exists(base_ckpt) and args.model_type == "standard_siamese":
            print(f"[*] Loading trained weights from {base_ckpt}")
            model = load_model_checkpoint(model, base_ckpt, device)

    model = model.to(device)

    # Run evaluation
    results = evaluate_twin_verification(model, device, pairs)

    # Print summary
    print("\n" + "=" * 65)
    print("      IDENTICAL TWIN BIOMETRIC AUDIT RESULTS")
    print("=" * 65)
    print(f"  Model Architecture:           {args.model_type.upper()} ({args.backbone})")
    print(f"  10-Fold Verification Acc:     {results['overall_accuracy_mean']:.2f}% ± {results['overall_accuracy_std']:.2f}%")
    print(f"  Calibrated Threshold:         {results['calibrated_threshold']:.4f}")
    print(f"  Genuine Accept Rate:          {results['genuine_accept_rate']:.2f}%")
    print(f"  Twin-FAR (Twins Falsely Acc): {results['twin_far']:.2f}%  <-- KEY TWIN METRIC")
    print(f"  General-FAR (Unrelated):      {results['general_far']:.2f}%")
    print(f"  d' Separability (vs Twin):    {results['d_prime_genuine_vs_twin']:.3f}")
    print(f"  d' Separability (vs General): {results['d_prime_genuine_vs_general']:.3f}")
    print(f"  EER (Equal Error Rate):       {results['eer_overall']:.2f}%")
    print(f"  TAR @ FAR = 0.1%:             {results['tar_at_far_0_1']:.2f}%")
    print(f"  TAR @ FAR = 1.0%:             {results['tar_at_far_1_0']:.2f}%")
    print("=" * 65)

    # Save results JSON and Figure
    out_json = os.path.join(REPORT_DIR, f"twin_eval_{args.model_type}_{args.backbone}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        # Save without full score arrays for clean json
        clean_results = {k: v for k, v in results.items() if k != "scores"}
        json.dump(clean_results, f, indent=2)
    print(f"[+] Saved results json to: {out_json}")

    out_png = os.path.join(REPORT_DIR, f"twin_eval_{args.model_type}_{args.backbone}.png")
    plot_twin_biometric_report(results, out_png)


if __name__ == "__main__":
    main()
