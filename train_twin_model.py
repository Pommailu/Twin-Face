"""
Twin Face Recognition Model & Biometric Evaluation Engine
==========================================================
Siamese Network + MobileNetV3 for Face Verification on Edge Devices
Features:
- Device camera augmentations (blur, noise, lighting shift, perspective)
- Cosine Margin Loss with Hard Negative Mining
- ISO/IEC 19795-1 Biometric Metrics: EER, FAR, FRR, TAR@FAR, DET Curve, d' Separability

Usage:
    python train_twin_model.py
"""

import os
import sys
import random
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LFW_DIR = os.path.join(SCRIPT_DIR, "datasets", "LFW", "lfw-deepfunneled", "lfw-deepfunneled")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")
REPORT_DIR = os.path.join(SCRIPT_DIR, "training_report")

IMG_SIZE = 112
EMBEDDING_DIM = 128
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
MARGIN = 0.3                # Cosine similarity margin
PAIRS_PER_IDENTITY = None   # None = use all available positive pairs
SEED = 42

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ─────────────────────────────────────────────
# 1. BIOMETRIC METRICS ENGINE (ISO/IEC 19795-1)
# ─────────────────────────────────────────────
def calculate_biometric_metrics(scores, labels, thresholds=None):
    """
    Computes ISO/IEC 19795-1 Biometric Evaluation Metrics:
    - EER (Equal Error Rate) and EER Threshold
    - FAR (False Acceptance Rate / False Match Rate)
    - FRR (False Rejection Rate / False Non-Match Rate)
    - TAR @ FAR (True Accept Rate at FAR = 10^-1, 10^-2, 10^-3, 10^-4)
    - Separability Index (d-prime / d')
    - Operational Threshold Presets: Strict Security, Balanced EER, Convenience
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores)

    if thresholds is None:
        thresholds = np.linspace(scores.min() - 0.01, scores.max() + 0.01, 1000)

    gen_scores = scores[labels == 1]
    imp_scores = scores[labels == 0]

    gen_mean = float(np.mean(gen_scores)) if len(gen_scores) > 0 else 0.0
    gen_std  = float(np.std(gen_scores))  if len(gen_scores) > 0 else 1.0
    imp_mean = float(np.mean(imp_scores)) if len(imp_scores) > 0 else 0.0
    imp_std  = float(np.std(imp_scores))  if len(imp_scores) > 0 else 1.0

    # d-prime (Separability Index)
    var_sum = 0.5 * (gen_std**2 + imp_std**2)
    d_prime = abs(gen_mean - imp_mean) / np.sqrt(var_sum) if var_sum > 0 else 0.0

    far_list, frr_list, tar_list = [], [], []
    n_gen = len(gen_scores)
    n_imp = len(imp_scores)

    for th in thresholds:
        far = float(np.sum(imp_scores >= th) / n_imp) if n_imp > 0 else 0.0
        frr = float(np.sum(gen_scores < th) / n_gen) if n_gen > 0 else 0.0
        tar = 1.0 - frr

        far_list.append(far)
        frr_list.append(frr)
        tar_list.append(tar)

    far_arr = np.array(far_list)
    frr_arr = np.array(frr_list)
    tar_arr = np.array(tar_list)

    # EER calculation
    diff = np.abs(far_arr - frr_arr)
    eer_idx = np.argmin(diff)
    eer = float((far_arr[eer_idx] + frr_arr[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])

    # TAR @ FAR targets
    tar_at_far = {}
    for target_far in [1e-1, 1e-2, 1e-3, 1e-4]:
        valid_indices = np.where(far_arr <= target_far)[0]
        if len(valid_indices) > 0:
            best_i = valid_indices[0]  # highest threshold satisfying FAR requirement
            tar_at_far[f"TAR@FAR={target_far}"] = float(tar_arr[best_i])
        else:
            tar_at_far[f"TAR@FAR={target_far}"] = 0.0

    # Operational Presets
    # 1. Strict Security (FAR <= 0.001 / 0.1%)
    sec_idx = np.where(far_arr <= 0.001)[0]
    sec_i = sec_idx[0] if len(sec_idx) > 0 else len(thresholds) - 1
    sec_preset = {"threshold": float(thresholds[sec_i]), "far": float(far_arr[sec_i]), "frr": float(frr_arr[sec_i]), "tar": float(tar_arr[sec_i])}

    # 2. Balanced (EER)
    bal_preset = {"threshold": eer_thresh, "far": float(far_arr[eer_idx]), "frr": float(frr_arr[eer_idx]), "tar": float(tar_arr[eer_idx])}

    # 3. Convenience Mode (FRR <= 0.01 / 1.0%)
    conv_idx = np.where(frr_arr <= 0.01)[0]
    conv_i = conv_idx[-1] if len(conv_idx) > 0 else 0
    conv_preset = {"threshold": float(thresholds[conv_i]), "far": float(far_arr[conv_i]), "frr": float(frr_arr[conv_i]), "tar": float(tar_arr[conv_i])}

    # sklearn metrics
    try:
        from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
        roc_auc = float(roc_auc_score(labels, scores))
        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = float(auc(recall, precision))
    except Exception:
        roc_auc = 0.0
        pr_auc = 0.0

    return {
        "eer": eer,
        "eer_thresh": eer_thresh,
        "d_prime": float(d_prime),
        "tar_at_far": tar_at_far,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "thresholds": thresholds,
        "far": far_arr,
        "frr": frr_arr,
        "tar": tar_arr,
        "gen_mean": gen_mean,
        "gen_std": gen_std,
        "imp_mean": imp_mean,
        "imp_std": imp_std,
        "presets": {
            "strict_security": sec_preset,
            "balanced_eer": bal_preset,
            "convenience": conv_preset,
        }
    }


# ─────────────────────────────────────────────
# 2. DATA PIPELINE & DEVICE AUGMENTATIONS
# ─────────────────────────────────────────────
class LFWPairDataset(Dataset):
    """สร้าง face pairs จาก LFW: positive (same person) / negative (different person)"""

    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path1, path2, label = self.pairs[idx]
        img1 = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, torch.tensor(label, dtype=torch.float32)


def build_identity_map(lfw_dir: str) -> dict:
    """สร้าง {identity_name: [list_of_image_paths]}"""
    identity_map = defaultdict(list)
    for person_dir in sorted(os.listdir(lfw_dir)):
        person_path = os.path.join(lfw_dir, person_dir)
        if not os.path.isdir(person_path):
            continue
        for img_file in sorted(os.listdir(person_path)):
            if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                identity_map[person_dir].append(
                    os.path.join(person_path, img_file)
                )
    return dict(identity_map)


def generate_pairs(identity_map: dict, pairs_per_id: int = 4) -> list:
    """สร้าง positive/negative pairs"""
    positive_pairs = []
    negative_pairs = []

    multi_ids = {k: v for k, v in identity_map.items() if len(v) >= 2}

    for name, paths in multi_ids.items():
        from itertools import combinations
        combos = list(combinations(paths, 2))
        random.shuffle(combos)
        if pairs_per_id is not None:
            combos = combos[:pairs_per_id]
        for p1, p2 in combos:
            positive_pairs.append((p1, p2, 1))

    all_paths_by_id = [(name, paths) for name, paths in identity_map.items() if len(paths) >= 1]
    target_neg = len(positive_pairs)

    while len(negative_pairs) < target_neg:
        id1, id2 = random.sample(range(len(all_paths_by_id)), 2)
        name1, paths1 = all_paths_by_id[id1]
        name2, paths2 = all_paths_by_id[id2]
        p1 = random.choice(paths1)
        p2 = random.choice(paths2)
        negative_pairs.append((p1, p2, 0))

    all_pairs = positive_pairs + negative_pairs
    random.shuffle(all_pairs)
    return all_pairs


def split_pairs(pairs, train_ratio=0.8, val_ratio=0.1):
    """Split pairs into train/val/test"""
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return pairs[:n_train], pairs[n_train:n_train+n_val], pairs[n_train+n_val:]


def get_transforms(training=True, device_augment=True):
    """
    Data Pipeline with Device Camera Domain Augmentation:
    Simulates motion blur, sensor noise, variable lighting, and perspective distortion.
    """
    if training:
        transform_list = [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(12),
        ]
        if device_augment:
            transform_list.extend([
                # 1. Device camera lighting & color shifts
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                # 2. Defocus & motion blur from shaky hands / lens
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0))], p=0.4),
                # 3. Compression & sharpness drop
                transforms.RandomAdjustSharpness(sharpness_factor=0.3, p=0.3),
                # 4. Handheld perspective tilt
                transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
            ])
        else:
            transform_list.append(
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
            )

        transform_list.extend([
            transforms.ToTensor(),
            # 5. Sensor noise simulation
            transforms.RandomApply([
                transforms.Lambda(lambda t: (t + torch.randn_like(t) * 0.02).clamp(0, 1))
            ], p=0.3),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        return transforms.Compose(transform_list)
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


# ─────────────────────────────────────────────
# 3. MODEL — Siamese Network
# ─────────────────────────────────────────────
class SiameseNetwork(nn.Module):
    """Siamese Network with MobileNetV3-Small backbone"""

    def __init__(self, embedding_dim=128):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.embedding = nn.Sequential(
            nn.Linear(576, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )

    def forward_one(self, x):
        """Extract L2 normalized embedding from one image"""
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.embedding(x)
        x = F.normalize(x, p=2, dim=1)  # L2 normalize
        return x

    def forward(self, img1, img2):
        """Forward pass for pair"""
        emb1 = self.forward_one(img1)
        emb2 = self.forward_one(img2)
        return emb1, emb2


# ─────────────────────────────────────────────
# 4. LOSS FUNCTION — Cosine Margin Loss with Hard Negative Mining
# ─────────────────────────────────────────────
class CosineMarginContrastiveLoss(nn.Module):
    """
    Cosine Similarity-based Margin Loss with Online Hard Negative Mining (OHNM).
    - Positive pair (label=1): Maximizes similarity towards 1.0
    - Negative pair (label=0): Pushes similarity below margin with hard negative weighting
    """

    def __init__(self, margin=0.3, hard_neg_weight=1.5):
        super().__init__()
        self.margin = margin
        self.hard_neg_weight = hard_neg_weight

    def forward(self, emb1, emb2, labels):
        cosine_sim = F.cosine_similarity(emb1, emb2)
        
        # Loss for same person: (1 - similarity)^2
        pos_loss = labels * (1.0 - cosine_sim).pow(2)
        
        # Loss for different person: max(0, similarity - margin)^2
        neg_loss = (1 - labels) * F.relu(cosine_sim - self.margin).pow(2)
        
        # Hard Negative Mining
        hard_neg_mask = (labels == 0) & (cosine_sim > self.margin)
        weights = torch.ones_like(labels)
        weights[hard_neg_mask] *= self.hard_neg_weight
        
        loss = (pos_loss + neg_loss) * weights
        return loss.mean()


# ─────────────────────────────────────────────
# 5. TRAINING & EVALUATION
# ─────────────────────────────────────────────
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_scores = []
    all_labels = []
    total = 0

    pbar = tqdm(dataloader, desc="Training", leave=False, ncols=80)
    for img1, img2, labels in pbar:
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)

        optimizer.zero_grad()
        emb1, emb2 = model(img1, img2)
        loss = criterion(emb1, emb2, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

        scores = F.cosine_similarity(emb1, emb2)
        all_scores.extend(scores.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    metrics = calculate_biometric_metrics(all_scores, all_labels)
    return total_loss / total, metrics


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_scores = []
    all_labels = []
    total = 0

    pbar = tqdm(dataloader, desc="Evaluating", leave=False, ncols=80)
    for img1, img2, labels in pbar:
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)

        emb1, emb2 = model(img1, img2)
        loss = criterion(emb1, emb2, labels)

        scores = F.cosine_similarity(emb1, emb2)
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

        all_scores.extend(scores.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    metrics = calculate_biometric_metrics(all_scores, all_labels)
    return total_loss / total, metrics, all_scores, all_labels


# ─────────────────────────────────────────────
# 6. VISUALIZATION & BIOMETRIC REPORTING
# ─────────────────────────────────────────────
def plot_training_report(history, test_scores, test_labels, test_metrics, output_dir):
    """Generates comprehensive Biometric Verification Report with FAR, FRR, EER, DET Curve, and Separability"""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("Twin Face Verification — Biometric Performance Report", fontsize=16, fontweight="bold")

    # 1. Loss & EER Convergence Curves
    ax = axes[0, 0]
    ax.plot(history["train_loss"], label="Train Loss", linewidth=2, color="crimson")
    ax.plot(history["val_loss"], label="Val Loss", linewidth=2, color="darkblue")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cosine Margin Loss")
    ax.set_title("Loss Convergence")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    ax_eer = ax.twinx()
    ax_eer.plot([m["eer"] * 100 for m in history["val_metrics"]], label="Val EER (%)", linewidth=2, color="forestgreen", linestyle="--")
    ax_eer.set_ylabel("Equal Error Rate (%)", color="forestgreen")
    ax_eer.tick_params(axis='y', labelcolor="forestgreen")
    ax_eer.legend(loc="lower left")

    # 2. Score Distribution & Operational Thresholds
    ax = axes[0, 1]
    gen_scores = test_scores[test_labels == 1]
    imp_scores = test_scores[test_labels == 0]
    
    ax.hist(gen_scores, bins=60, alpha=0.6, label=f"Genuine (Same) n={len(gen_scores)}", color="green", density=True)
    ax.hist(imp_scores, bins=60, alpha=0.6, label=f"Imposter (Diff) n={len(imp_scores)}", color="red", density=True)
    
    presets = test_metrics["presets"]
    ax.axvline(presets["strict_security"]["threshold"], color="purple", linestyle="--", linewidth=2,
               label=f"Strict Sec (FAR=0.1%, Th={presets['strict_security']['threshold']:.3f})")
    ax.axvline(presets["balanced_eer"]["threshold"], color="blue", linestyle="-", linewidth=2,
               label=f"Balanced EER ({test_metrics['eer']:.2%}, Th={test_metrics['eer_thresh']:.3f})")
    ax.axvline(presets["convenience"]["threshold"], color="orange", linestyle=":", linewidth=2,
               label=f"Convenience (FRR=1%, Th={presets['convenience']['threshold']:.3f})")

    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution (Separability d' = {test_metrics['d_prime']:.2f})")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    # 3. DET Curve (Decision Error Tradeoff - FRR vs FAR)
    ax = axes[1, 0]
    far_clean = np.maximum(test_metrics["far"], 1e-5)
    frr_clean = np.maximum(test_metrics["frr"], 1e-5)
    
    ax.plot(far_clean, frr_clean, color="darkorange", linewidth=2.5, label="DET Curve")
    ax.plot([1e-4, 1.0], [1e-4, 1.0], "k--", alpha=0.5, label="EER Line (FAR=FRR)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("False Acceptance Rate (FAR)")
    ax.set_ylabel("False Rejection Rate (FRR)")
    ax.set_title(f"DET Curve (EER = {test_metrics['eer']:.2%})")
    ax.legend(loc="upper right")
    ax.grid(True, which="both", alpha=0.3)

    # 4. TAR vs FAR Curve & ROC
    ax = axes[1, 1]
    ax.plot(test_metrics["far"], test_metrics["tar"], color="blue", linewidth=2.5, label=f"ROC (AUC = {test_metrics['roc_auc']:.4f})")
    
    tar_01 = test_metrics["tar_at_far"].get("TAR@FAR=0.001", 0.0)
    ax.scatter([0.001], [tar_01], color="red", s=80, zorder=5, label=f"TAR @ FAR 0.1% = {tar_01:.2%}")
    
    ax.set_xlabel("False Acceptance Rate (FAR)")
    ax.set_ylabel("True Acceptance Rate (TAR)")
    ax.set_title(f"TAR vs FAR Performance (PR-AUC = {test_metrics['pr_auc']:.4f})")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    report_path = os.path.join(output_dir, "training_report.png")
    plt.savefig(report_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {report_path}")

    # Save standalone biometric metrics JSON
    bio_path = os.path.join(output_dir, "biometric_metrics.json")
    bio_json = {
        "eer_percent": round(test_metrics["eer"] * 100, 2),
        "eer_threshold": round(test_metrics["eer_thresh"], 4),
        "d_prime_separability": round(test_metrics["d_prime"], 3),
        "roc_auc": round(test_metrics["roc_auc"], 4),
        "pr_auc": round(test_metrics["pr_auc"], 4),
        "tar_at_far": {k: round(v * 100, 2) for k, v in test_metrics["tar_at_far"].items()},
        "operational_presets": test_metrics["presets"],
        "genuine_distribution": test_metrics["gen_mean"],
        "imposter_distribution": test_metrics["imp_mean"],
    }
    with open(bio_path, "w", encoding="utf-8") as f:
        json.dump(bio_json, f, indent=2)
    print(f"  Saved: {bio_path}")


def plot_sample_predictions(model, dataset, best_thresh, device, output_dir, n=10):
    """Displays sample predictions using Cosine Similarity"""
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    inv_normalize = transforms.Compose([
        transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
    ])

    indices = random.sample(range(len(dataset)), min(n, len(dataset)))
    fig, axes = plt.subplots(n, 2, figsize=(8, 3 * n))
    fig.suptitle("Sample Verification Predictions (Cosine Similarity)", fontsize=14, fontweight="bold")

    for i, idx in enumerate(indices):
        img1, img2, label = dataset[idx]

        with torch.no_grad():
            emb1, emb2 = model(
                img1.unsqueeze(0).to(device),
                img2.unsqueeze(0).to(device)
            )
            sim = F.cosine_similarity(emb1, emb2).item()

        pred = "SAME" if sim >= best_thresh else "DIFF"
        actual = "SAME" if label.item() == 1 else "DIFF"
        correct = pred == actual

        img1_show = inv_normalize(img1).permute(1, 2, 0).clamp(0, 1).numpy()
        img2_show = inv_normalize(img2).permute(1, 2, 0).clamp(0, 1).numpy()

        axes[i, 0].imshow(img1_show)
        axes[i, 0].axis("off")
        axes[i, 1].imshow(img2_show)
        axes[i, 1].axis("off")

        color = "green" if correct else "red"
        symbol = "✓" if correct else "✗"
        axes[i, 0].set_title(
            f"[{symbol}] Cosine Sim={sim:.3f} | Pred={pred} | Actual={actual}",
            fontsize=9, color=color, fontweight="bold"
        )

    plt.tight_layout()
    path = os.path.join(output_dir, "sample_predictions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}")
    print(f"  TWIN FACE RECOGNITION — BIOMETRIC VERIFICATION PIPELINE")
    print(f"  Device: {device}")
    print(f"{'='*65}")

    # ── Step 1: Build identity map ──
    print("\n[1/6] Building identity map from LFW...")
    identity_map = build_identity_map(LFW_DIR)
    multi_ids = {k: v for k, v in identity_map.items() if len(v) >= 2}
    print(f"  Total identities: {len(identity_map):,}")
    print(f"  With 2+ images:   {len(multi_ids):,}")
    total_imgs = sum(len(v) for v in identity_map.values())
    print(f"  Total images:     {total_imgs:,}")

    # ── Step 2: Generate pairs ──
    print("\n[2/6] Generating face pairs...")
    all_pairs = generate_pairs(identity_map, pairs_per_id=PAIRS_PER_IDENTITY)
    train_pairs, val_pairs, test_pairs = split_pairs(all_pairs)
    pos_count = sum(1 for _, _, l in all_pairs if l == 1)
    neg_count = sum(1 for _, _, l in all_pairs if l == 0)
    print(f"  Positive pairs: {pos_count:,}")
    print(f"  Negative pairs: {neg_count:,}")
    print(f"  Train: {len(train_pairs):,} | Val: {len(val_pairs):,} | Test: {len(test_pairs):,}")

    # ── Step 3: Create datasets ──
    print("\n[3/6] Creating datasets with Device Camera Augmentation...")
    train_dataset = LFWPairDataset(train_pairs, transform=get_transforms(training=True, device_augment=True))
    val_dataset   = LFWPairDataset(val_pairs,   transform=get_transforms(training=False))
    test_dataset  = LFWPairDataset(test_pairs,  transform=get_transforms(training=False))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=0, pin_memory=False)
    print(f"  Train batches: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")

    # ── Step 4: Initialize model ──
    print("\n[4/6] Initializing Siamese Network & Cosine Margin Loss...")
    model = SiameseNetwork(embedding_dim=EMBEDDING_DIM).to(device)
    criterion = CosineMarginContrastiveLoss(margin=MARGIN, hard_neg_weight=1.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    param_count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {param_count:,} (trainable: {trainable:,})")

    # ── Step 5: Training ──
    print(f"\n[5/6] Training for {NUM_EPOCHS} epochs...")
    print(f"  {'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>8} | {'Val EER (%)':>11} | {'Val d\'':>7} | {'Val Thresh':>10} | {'Time':>6}")
    print(f"  {'-'*75}")

    history = {"train_loss": [], "val_loss": [], "val_metrics": []}
    best_val_eer = float("inf")
    best_model_state = None

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_metrics"].append(val_metrics)

        elapsed = time.time() - epoch_start
        print(f"  {epoch:>5} | {train_loss:>10.4f} | {val_loss:>8.4f} | {val_metrics['eer']*100:>10.2f}% | {val_metrics['d_prime']:>7.2f} | {val_metrics['eer_thresh']:>10.3f} | {elapsed:>5.1f}s")

        # Save best model based on Equal Error Rate (lower EER is better)
        if val_metrics["eer"] < best_val_eer:
            best_val_eer = val_metrics["eer"]
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, os.path.join(OUTPUT_DIR, "best_model.pth"))

    total_time = time.time() - start_time
    print(f"\n  Total training time: {total_time/60:.1f} minutes")
    print(f"  Best Validation EER: {best_val_eer:.2%}")

    # Load best model for evaluation
    model.load_state_dict(best_model_state)

    # ── Step 6: Test evaluation ──
    print(f"\n[6/6] Evaluating on test set with ISO/IEC Biometric Metrics...")
    test_loss, test_metrics, test_scores, test_labels = evaluate(model, test_loader, criterion, device)
    
    print(f"\n  BIOMETRIC EVALUATION RESULTS:")
    print(f"  -------------------------------------------------------------")
    print(f"  Equal Error Rate (EER):      {test_metrics['eer']:.2%}")
    print(f"  EER Threshold:               {test_metrics['eer_thresh']:.4f}")
    print(f"  Separability Index (d'):     {test_metrics['d_prime']:.2f}")
    print(f"  ROC-AUC:                     {test_metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:                      {test_metrics['pr_auc']:.4f}")
    print(f"  -------------------------------------------------------------")
    print(f"  TAR @ FAR Performance:")
    for key, val in test_metrics["tar_at_far"].items():
        print(f"    - {key}: {val:.2%}")
    print(f"  -------------------------------------------------------------")
    print(f"  Operational Presets:")
    print(f"    - Strict Security (FAR <= 0.1%): Thresh={test_metrics['presets']['strict_security']['threshold']:.3f} | FAR={test_metrics['presets']['strict_security']['far']:.3%} | FRR={test_metrics['presets']['strict_security']['frr']:.2%}")
    print(f"    - Balanced (EER):               Thresh={test_metrics['presets']['balanced_eer']['threshold']:.3f} | FAR={test_metrics['presets']['balanced_eer']['far']:.2%} | FRR={test_metrics['presets']['balanced_eer']['frr']:.2%}")
    print(f"    - Convenience (FRR <= 1%):      Thresh={test_metrics['presets']['convenience']['threshold']:.3f} | FAR={test_metrics['presets']['convenience']['far']:.2%} | FRR={test_metrics['presets']['convenience']['frr']:.2%}")

    # ── Generate reports ──
    print(f"\n{'='*65}")
    print(f"  GENERATING BIOMETRIC REPORTS")
    print(f"{'='*65}")

    plot_training_report(history, test_scores, test_labels, test_metrics, REPORT_DIR)
    plot_sample_predictions(model, test_dataset, test_metrics["eer_thresh"], device, REPORT_DIR, n=10)

    # Save upgraded model metadata
    metadata = {
        "architecture": "SiameseNetwork + MobileNetV3-Small",
        "loss_function": "CosineMarginContrastiveLoss",
        "embedding_dim": EMBEDDING_DIM,
        "image_size": IMG_SIZE,
        "device_augmentations": True,
        "biometric_metrics": {
            "equal_error_rate_eer_percent": round(test_metrics["eer"] * 100, 2),
            "eer_threshold": float(test_metrics["eer_thresh"]),
            "d_prime_separability": float(test_metrics["d_prime"]),
            "roc_auc": float(test_metrics["roc_auc"]),
            "pr_auc": float(test_metrics["pr_auc"]),
            "tar_at_far": test_metrics["tar_at_far"],
            "operational_presets": test_metrics["presets"],
        },
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "epochs": NUM_EPOCHS,
        "total_training_time_minutes": round(total_time / 60, 1),
    }
    meta_path = os.path.join(OUTPUT_DIR, "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Save full model artifact
    torch.save({
        "model_state_dict": best_model_state,
        "threshold": test_metrics["eer_thresh"],
        "presets": test_metrics["presets"],
        "embedding_dim": EMBEDDING_DIM,
        "img_size": IMG_SIZE,
        "metric_type": "cosine",
    }, os.path.join(OUTPUT_DIR, "twin_face_model.pth"))

    print(f"\n{'='*65}")
    print(f"  DONE!")
    print(f"{'='*65}")
    print(f"  Model Weight:      {OUTPUT_DIR}/twin_face_model.pth")
    print(f"  Biometric Report:  {REPORT_DIR}/training_report.png")
    print(f"  Biometric Metrics: {REPORT_DIR}/biometric_metrics.json")
    print(f"  Sample Predictions:{REPORT_DIR}/sample_predictions.png")
    print(f"  Metadata:          {meta_path}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
