"""
Systematic Ablation Studies Engine
=================================
Systematically varies one factor at a time:
1. Backbone Architecture: MobileNetV3-Small (baseline) vs ResNet18 vs EfficientNet-B0
2. Loss Formulation: Cosine Margin + OHNM (baseline) vs Contrastive vs Triplet vs ArcFace-Style
3. Embedding Dimension: 64 vs 128 (baseline) vs 256

Evaluates on identical protocol:
- Model Parameters
- Inference Latency (ms/face)
- Test Verification Accuracy (%)
- Equal Error Rate (EER %)
- TAR @ FAR = 1.0%
- ROC-AUC
Outputs summary table, CSV, and comparative multi-panel figure.
"""

import os
import sys
import json
import time
import random
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from model_architectures import (
    ModularSiameseNetwork,
    CosineMarginContrastiveLoss,
    EuclideanContrastiveLoss,
    TripletPairLoss,
    ArcFaceStyleMarginLoss,
    get_train_transforms,
    get_eval_transforms
)
from evaluation_lfw_10fold import load_lfw_10fold_pairs, extract_pair_scores
from benchmark_baselines import measure_inference_latency

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LFW_DIR = os.path.join(SCRIPT_DIR, "datasets", "LFW", "lfw-deepfunneled", "lfw-deepfunneled")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "research_report")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class FastPairDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p1, p2, label = self.pairs[idx]
        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, torch.tensor(label, dtype=torch.float32)


def generate_ablation_train_pairs(lfw_dir=LFW_DIR, num_pos=5000, num_neg=5000):
    """
    Generates a calibrated balanced training pair set for ablation experiments.
    """
    id_map = defaultdict(list)
    for pdir in sorted(os.listdir(lfw_dir)):
        full_dir = os.path.join(lfw_dir, pdir)
        if os.path.isdir(full_dir):
            for f in os.listdir(full_dir):
                if f.lower().endswith((".jpg", ".png")):
                    id_map[pdir].append(os.path.join(full_dir, f))

    multi_ids = {k: v for k, v in id_map.items() if len(v) >= 2}
    pos_pairs = []
    all_multi = list(multi_ids.values())

    while len(pos_pairs) < num_pos:
        imgs = random.choice(all_multi)
        p1, p2 = random.sample(imgs, 2)
        pos_pairs.append((p1, p2, 1))

    all_ids = list(id_map.values())
    neg_pairs = []
    while len(neg_pairs) < num_neg:
        id1, id2 = random.sample(range(len(all_ids)), 2)
        p1 = random.choice(all_ids[id1])
        p2 = random.choice(all_ids[id2])
        neg_pairs.append((p1, p2, 0))

    pairs = pos_pairs + neg_pairs
    random.shuffle(pairs)
    print(f"  Generated {len(pairs):,} ablation training pairs ({num_pos:,} pos, {num_neg:,} neg).")
    return pairs


def train_ablation_model(model, train_loader, criterion, optimizer, device, epochs=5):
    """Trains model for specified epochs"""
    model.train()
    for epoch in range(1, epochs + 1):
        for img1, img2, labels in train_loader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            optimizer.zero_grad()
            emb1, emb2 = model(img1, img2)
            loss = criterion(emb1, emb2, labels)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def evaluate_ablation_model(model, test_pairs, device):
    """Evaluates ablation model on standard evaluation pairs"""
    scores, labels, _ = extract_pair_scores(model, test_pairs, device, batch_size=64)

    # Accuracy
    th_range = np.linspace(-1.0, 1.0, 500)
    acc = max(np.mean((scores >= th) == labels) for th in th_range) * 100.0
    roc_auc = float(roc_auc_score(labels, scores))

    # EER
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    eer = float((fpr[np.argmin(np.abs(fpr - fnr))] + fnr[np.argmin(np.abs(fpr - fnr))]) / 2.0) * 100.0

    # TAR @ FAR 1.0%
    gen_scores = scores[labels == 1]
    imp_scores = scores[labels == 0]
    sorted_imp = np.sort(imp_scores)[::-1]
    c_idx = min(int(0.01 * len(sorted_imp)), len(sorted_imp) - 1)
    tar_10 = float(np.mean(gen_scores >= sorted_imp[c_idx])) * 100.0

    return {
        "accuracy": round(acc, 2),
        "roc_auc": round(roc_auc, 4),
        "eer": round(eer, 2),
        "tar_10": round(tar_10, 2),
    }


def run_systematic_ablations(device, epochs=5, output_dir=OUTPUT_DIR):
    """
    Executes all ablation runs:
    1. Backbone ablations: MobileNetV3-Small, ResNet18, EfficientNet-B0
    2. Loss ablations: CosineMargin, Contrastive, Triplet, ArcFace
    3. Dim ablations: 64, 128, 256
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*70}")
    print("  SYSTEMATIC ABLATION STUDIES (BACKBONE, LOSS, EMBEDDING DIM)")
    print(f"{'='*70}")

    # Training Data
    train_pairs = generate_ablation_train_pairs(num_pos=5000, num_neg=5000)
    train_dataset = FastPairDataset(train_pairs, transform=get_train_transforms(img_size=112, device_augment=True))
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)

    # Standard Test Set: 2,000 pairs from LFW
    lfw_folds = load_lfw_10fold_pairs()
    eval_pairs = [p for f in lfw_folds[:3] for p in f] + [p for f in lfw_folds[3:4] for p in f[:200]]  # 2,000 pairs
    print(f"  Evaluation benchmark: {len(eval_pairs):,} pairs")

    experiments = [
        # Baseline
        {"category": "Baseline", "name": "MobileNetV3 + Cosine + 128d (Baseline)",
         "backbone": "mobilenet_v3_small", "loss_type": "cosine", "dim": 128},

        # Factor A: Backbone
        {"category": "Backbone", "name": "ResNet18 + Cosine + 128d",
         "backbone": "resnet18", "loss_type": "cosine", "dim": 128},
        {"category": "Backbone", "name": "EfficientNet-B0 + Cosine + 128d",
         "backbone": "efficientnet_b0", "loss_type": "cosine", "dim": 128},

        # Factor B: Loss Function
        {"category": "Loss Function", "name": "MobileNetV3 + Contrastive (Euclidean) + 128d",
         "backbone": "mobilenet_v3_small", "loss_type": "contrastive", "dim": 128},
        {"category": "Loss Function", "name": "MobileNetV3 + Triplet Loss + 128d",
         "backbone": "mobilenet_v3_small", "loss_type": "triplet", "dim": 128},
        {"category": "Loss Function", "name": "MobileNetV3 + ArcFace-Style + 128d",
         "backbone": "mobilenet_v3_small", "loss_type": "arcface", "dim": 128},

        # Factor C: Embedding Dimension
        {"category": "Embedding Dim", "name": "MobileNetV3 + Cosine + 64d",
         "backbone": "mobilenet_v3_small", "loss_type": "cosine", "dim": 64},
        {"category": "Embedding Dim", "name": "MobileNetV3 + Cosine + 256d",
         "backbone": "mobilenet_v3_small", "loss_type": "cosine", "dim": 256},
    ]

    results = []

    for i, exp in enumerate(experiments, 1):
        print(f"\n[{i}/{len(experiments)}] Running: {exp['name']}")

        # Build Model
        model = ModularSiameseNetwork(backbone_name=exp["backbone"], embedding_dim=exp["dim"]).to(device)
        params = sum(p.numel() for p in model.parameters())

        # Select Loss
        if exp["loss_type"] == "cosine":
            criterion = CosineMarginContrastiveLoss(margin=0.3, hard_neg_weight=1.5)
        elif exp["loss_type"] == "contrastive":
            criterion = EuclideanContrastiveLoss(margin=1.0)
        elif exp["loss_type"] == "triplet":
            criterion = TripletPairLoss(margin=0.3)
        elif exp["loss_type"] == "arcface":
            criterion = ArcFaceStyleMarginLoss(margin_rad=0.3)
        else:
            criterion = CosineMarginContrastiveLoss()

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # Train
        t0 = time.time()
        model = train_ablation_model(model, train_loader, criterion, optimizer, device, epochs=epochs)
        train_time = time.time() - t0

        # Latency
        gpu_lat, _ = measure_inference_latency(model, device, n_warmup=10, n_runs=50)

        # Evaluate
        eval_metrics = evaluate_ablation_model(model, eval_pairs, device)

        row = {
            "category": exp["category"],
            "configuration": exp["name"],
            "backbone": exp["backbone"],
            "loss_function": exp["loss_type"],
            "embedding_dim": exp["dim"],
            "parameters": params,
            "gpu_latency_ms": round(gpu_lat, 2),
            "training_time_s": round(train_time, 1),
            "accuracy_percent": eval_metrics["accuracy"],
            "roc_auc": eval_metrics["roc_auc"],
            "eer_percent": eval_metrics["eer"],
            "tar_at_far_1_0_percent": eval_metrics["tar_10"],
        }
        results.append(row)
        print(f"    Params: {params:,} | Latency: {gpu_lat:.2f} ms | Acc: {eval_metrics['accuracy']:.2f}% | EER: {eval_metrics['eer']:.2f}% | TAR@1%: {eval_metrics['tar_10']:.2f}%")

    # Save CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "ablation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved Ablation CSV: {csv_path}")

    # Save JSON
    json_path = os.path.join(output_dir, "ablation_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved Ablation JSON: {json_path}")

    # Plot Visual Summary
    plot_path = os.path.join(output_dir, "ablation_summary.png")
    plot_ablation_summary(results, plot_path)
    print(f"  Saved Ablation Figure: {plot_path}")

    # Print markdown table
    print(f"\n{'='*95}")
    print(f"  ABLATION STUDY SUMMARY TABLE")
    print(f"{'='*95}")
    print(f"  {'Factor':<15} | {'Configuration':<38} | {'Params':>9} | {'Latency':>8} | {'Accuracy':>9} | {'EER':>7} | {'TAR@1%':>7}")
    print(f"  {'-'*105}")
    for r in results:
        print(f"  {r['category']:<15} | {r['configuration']:<38} | {r['parameters']:>9,} | {r['gpu_latency_ms']:>6.2f}ms | {r['accuracy_percent']:>8.2f}% | {r['eer_percent']:>6.2f}% | {r['tar_at_far_1_0_percent']:>6.2f}%")
    print(f"{'='*95}\n")

    return results


def plot_ablation_summary(results, plot_path):
    """
    Renders grouped bar charts for each experimental axis (Backbone, Loss, Dim).
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)
    fig.suptitle("Systematic Ablation Analysis: Verification Accuracy & Latency Trade-offs",
                 fontsize=14, fontweight="bold")

    # Split by factor
    backbone_runs = [r for r in results if r["category"] in ["Baseline", "Backbone"]]
    loss_runs     = [r for r in results if r["category"] in ["Baseline", "Loss Function"]]
    dim_runs      = [r for r in results if r["category"] in ["Baseline", "Embedding Dim"]]

    plots_spec = [
        ("1. Backbone Architecture", backbone_runs, "backbone", axes[0]),
        ("2. Loss Function Formulation", loss_runs, "loss_function", axes[1]),
        ("3. Embedding Dimension", dim_runs, "embedding_dim", axes[2]),
    ]

    for title, runs, label_key, ax in plots_spec:
        labels = [str(r[label_key]) for r in runs]
        accs = [r["accuracy_percent"] for r in runs]
        lats = [r["gpu_latency_ms"] for r in runs]

        x = np.arange(len(labels))
        width = 0.35

        rects1 = ax.bar(x - width/2, accs, width, label="Accuracy (%)", color="#2b5c8f")

        ax2 = ax.twinx()
        rects2 = ax2.bar(x + width/2, lats, width, label="GPU Latency (ms)", color="#e76f51")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold", color="#2b5c8f")
        ax.set_ylim([75, 100])
        ax2.set_ylabel("Latency (ms)", fontsize=10, fontweight="bold", color="#e76f51")
        ax.grid(True, axis="y", alpha=0.3)

        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Ablation Studies on {device}...")
    run_systematic_ablations(device, epochs=5)
