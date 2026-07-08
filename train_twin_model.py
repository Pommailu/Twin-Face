"""
Twin Face Recognition Model
============================
Siamese Network + MobileNetV3 สำหรับ Face Verification
ใช้ LFW dataset ที่ clean แล้ว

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
MARGIN = 1.0                # Contrastive loss margin
PAIRS_PER_IDENTITY = None   # None = ใช้ทุกคู่ภาพที่เป็นไปได้ทั้งหมด (All dataset)
SEED = 42

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ─────────────────────────────────────────────
# 1. DATA PIPELINE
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
    """สร้าง positive/negative pairs
    - Positive: 2 รูปของคนเดียวกัน (label=1)
    - Negative: 2 รูปของคนต่างกัน (label=0)
    """
    positive_pairs = []
    negative_pairs = []

    # คนที่มี 2+ รูป → positive pairs
    multi_ids = {k: v for k, v in identity_map.items() if len(v) >= 2}
    all_ids = list(identity_map.keys())

    for name, paths in multi_ids.items():
        # สร้าง positive pairs (combinations)
        from itertools import combinations
        combos = list(combinations(paths, 2))
        random.shuffle(combos)
        if pairs_per_id is not None:
            combos = combos[:pairs_per_id]
        for p1, p2 in combos:
            positive_pairs.append((p1, p2, 1))

    # สร้าง negative pairs (จำนวนเท่ากับ positive)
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


def get_transforms(training=True):
    if training:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


# ─────────────────────────────────────────────
# 2. MODEL — Siamese Network
# ─────────────────────────────────────────────
class SiameseNetwork(nn.Module):
    """Siamese Network with MobileNetV3-Small backbone"""

    def __init__(self, embedding_dim=128):
        super().__init__()

        # Backbone: MobileNetV3-Small (pretrained)
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

        # ใช้ features ของ MobileNetV3 (ไม่รวม classifier)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Embedding head
        self.embedding = nn.Sequential(
            nn.Linear(576, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )

    def forward_one(self, x):
        """Extract embedding from one image"""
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
# 3. LOSS FUNCTION
# ─────────────────────────────────────────────
class ContrastiveLoss(nn.Module):
    """Contrastive Loss:
    - Same pair (label=1): minimize distance
    - Different pair (label=0): maximize distance (up to margin)
    """

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, labels):
        distances = F.pairwise_distance(emb1, emb2)
        # label=1 → same person → minimize distance
        # label=0 → different person → maximize distance (push apart)
        loss = labels * distances.pow(2) + \
               (1 - labels) * F.relu(self.margin - distances).pow(2)
        return loss.mean()


# ─────────────────────────────────────────────
# 4. TRAINING
# ─────────────────────────────────────────────
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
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

        # Accuracy (threshold = margin/2)
        distances = F.pairwise_distance(emb1, emb2)
        preds = (distances < MARGIN / 2).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.1%}")

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_distances = []
    all_labels = []
    total = 0

    pbar = tqdm(dataloader, desc="Evaluating", leave=False, ncols=80)
    for img1, img2, labels in pbar:
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)

        emb1, emb2 = model(img1, img2)
        loss = criterion(emb1, emb2, labels)

        distances = F.pairwise_distance(emb1, emb2)
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

        all_distances.extend(distances.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_distances = np.array(all_distances)
    all_labels = np.array(all_labels)

    # Find optimal threshold
    best_acc = 0
    best_thresh = 0
    for thresh in np.arange(0.0, 2.0, 0.01):
        preds = (all_distances < thresh).astype(float)
        acc = (preds == all_labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    return total_loss / total, best_acc, best_thresh, all_distances, all_labels


# ─────────────────────────────────────────────
# 5. VISUALIZATION
# ─────────────────────────────────────────────
def plot_training_report(history, test_distances, test_labels, best_thresh, output_dir):
    """สร้าง training report พร้อม ROC curve"""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("Twin Face Recognition — Training Report", fontsize=16, fontweight="bold")

    # 1. Loss curve
    ax = axes[0, 0]
    ax.plot(history["train_loss"], label="Train Loss", linewidth=2)
    ax.plot(history["val_loss"], label="Val Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Contrastive Loss")
    ax.set_title("Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Accuracy curve
    ax = axes[0, 1]
    ax.plot(history["train_acc"], label="Train Acc", linewidth=2)
    ax.plot(history["val_acc"], label="Val Acc", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Distance distribution
    ax = axes[1, 0]
    same_dist = test_distances[test_labels == 1]
    diff_dist = test_distances[test_labels == 0]
    ax.hist(same_dist, bins=50, alpha=0.6, label=f"Same Person (n={len(same_dist)})", color="green")
    ax.hist(diff_dist, bins=50, alpha=0.6, label=f"Different Person (n={len(diff_dist)})", color="red")
    ax.axvline(best_thresh, color="blue", linestyle="--", linewidth=2,
               label=f"Threshold = {best_thresh:.3f}")
    ax.set_xlabel("Embedding Distance")
    ax.set_ylabel("Count")
    ax.set_title("Distance Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. ROC Curve
    ax = axes[1, 1]
    from sklearn.metrics import roc_curve, auc as sk_auc
    # For ROC: positive = same person, score = -distance (lower distance = more likely same)
    fpr, tpr, _ = roc_curve(test_labels, -test_distances)
    roc_auc = sk_auc(fpr, tpr)
    ax.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    report_path = os.path.join(output_dir, "training_report.png")
    plt.savefig(report_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {report_path}")
    return roc_auc


def plot_sample_predictions(model, dataset, best_thresh, device, output_dir, n=10):
    """แสดงตัวอย่าง predictions"""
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
    fig.suptitle("Sample Predictions", fontsize=14, fontweight="bold")

    for i, idx in enumerate(indices):
        img1, img2, label = dataset[idx]

        with torch.no_grad():
            emb1, emb2 = model(
                img1.unsqueeze(0).to(device),
                img2.unsqueeze(0).to(device)
            )
            dist = F.pairwise_distance(emb1, emb2).item()

        pred = "SAME" if dist < best_thresh else "DIFF"
        actual = "SAME" if label.item() == 1 else "DIFF"
        correct = pred == actual

        # De-normalize for display
        img1_show = inv_normalize(img1).permute(1, 2, 0).clamp(0, 1).numpy()
        img2_show = inv_normalize(img2).permute(1, 2, 0).clamp(0, 1).numpy()

        axes[i, 0].imshow(img1_show)
        axes[i, 0].axis("off")
        axes[i, 1].imshow(img2_show)
        axes[i, 1].axis("off")

        color = "green" if correct else "red"
        symbol = "O" if correct else "X"
        axes[i, 0].set_title(
            f"[{symbol}] dist={dist:.3f} | pred={pred} | actual={actual}",
            fontsize=9, color=color, fontweight="bold"
        )

    plt.tight_layout()
    path = os.path.join(output_dir, "sample_predictions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  TWIN FACE RECOGNITION — TRAINING")
    print(f"  Device: {device}")
    print(f"{'='*60}")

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
    print("\n[3/6] Creating datasets and dataloaders...")
    train_dataset = LFWPairDataset(train_pairs, transform=get_transforms(training=True))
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
    print("\n[4/6] Initializing Siamese Network...")
    model = SiameseNetwork(embedding_dim=EMBEDDING_DIM).to(device)
    criterion = ContrastiveLoss(margin=MARGIN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    param_count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {param_count:,} (trainable: {trainable:,})")

    # ── Step 5: Training ──
    print(f"\n[5/6] Training for {NUM_EPOCHS} epochs...")
    print(f"  {'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>7} | {'Thresh':>6} | {'Time':>6}")
    print(f"  {'-'*70}")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0
    best_model_state = None

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_thresh, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - epoch_start
        print(f"  {epoch:>5} | {train_loss:>10.4f} | {train_acc:>8.1%} | {val_loss:>8.4f} | {val_acc:>6.1%} | {val_thresh:>6.3f} | {elapsed:>5.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, os.path.join(OUTPUT_DIR, "best_model.pth"))

    total_time = time.time() - start_time
    print(f"\n  Total training time: {total_time/60:.1f} minutes")
    print(f"  Best validation accuracy: {best_val_acc:.1%}")

    # Load best model for evaluation
    model.load_state_dict(best_model_state)

    # ── Step 6: Test evaluation ──
    print(f"\n[6/6] Evaluating on test set...")
    test_loss, test_acc, test_thresh, test_distances, test_labels = \
        evaluate(model, test_loader, criterion, device)
    print(f"  Test Accuracy:  {test_acc:.1%}")
    print(f"  Test Loss:      {test_loss:.4f}")
    print(f"  Best Threshold: {test_thresh:.3f}")

    # ── Generate reports ──
    print(f"\n{'='*60}")
    print(f"  GENERATING REPORTS")
    print(f"{'='*60}")

    # Install sklearn if needed
    try:
        from sklearn.metrics import roc_curve, auc as sk_auc
    except ImportError:
        print("  Installing scikit-learn...")
        os.system(f"{sys.executable} -m pip install -q scikit-learn")
        from sklearn.metrics import roc_curve, auc as sk_auc

    roc_auc = plot_training_report(history, test_distances, test_labels, test_thresh, REPORT_DIR)
    plot_sample_predictions(model, test_dataset, test_thresh, device, REPORT_DIR, n=10)

    # Save model metadata
    metadata = {
        "architecture": "SiameseNetwork + MobileNetV3-Small",
        "embedding_dim": EMBEDDING_DIM,
        "image_size": IMG_SIZE,
        "best_threshold": float(test_thresh),
        "test_accuracy": float(test_acc),
        "roc_auc": float(roc_auc),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "epochs": NUM_EPOCHS,
        "total_training_time_minutes": round(total_time / 60, 1),
    }
    meta_path = os.path.join(OUTPUT_DIR, "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Save full model for inference
    torch.save({
        "model_state_dict": best_model_state,
        "threshold": test_thresh,
        "embedding_dim": EMBEDDING_DIM,
        "img_size": IMG_SIZE,
    }, os.path.join(OUTPUT_DIR, "twin_face_model.pth"))

    print(f"\n{'='*60}")
    print(f"  DONE!")
    print(f"{'='*60}")
    print(f"  Model:   {OUTPUT_DIR}/twin_face_model.pth")
    print(f"  Report:  {REPORT_DIR}/training_report.png")
    print(f"  Samples: {REPORT_DIR}/sample_predictions.png")
    print(f"  Metadata: {meta_path}")
    print(f"\n  Test Accuracy: {test_acc:.1%}")
    print(f"  ROC-AUC:       {roc_auc:.4f}")
    print(f"  Threshold:     {test_thresh:.3f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
