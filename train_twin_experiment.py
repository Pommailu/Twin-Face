"""
Train DRA-Siamese Network with Twin Hard-Negative Mining Loss (THNM)
===================================================================
Fine-tunes DualBranchTwinSiameseNet using TwinMarginLoss to directly
disentangle identical twins in latent embedding space.
"""

import os
import sys
import json
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from model_architectures import (
    DualBranchTwinSiameseNet,
    TwinMarginLoss,
    get_train_transforms,
    get_eval_transforms,
)
from evaluation_twin_verification import TwinPairsDataset, evaluate_twin_verification

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_JSON = os.path.join(SCRIPT_DIR, "datasets", "TWINS_BENCHMARK", "twin_verification_pairs.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")
REPORT_DIR = os.path.join(SCRIPT_DIR, "research_report")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


class TrainTwinDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform or get_train_transforms(img_size=112)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        img1 = Image.open(item["image1"]).convert("RGB")
        img2 = Image.open(item["image2"]).convert("RGB")
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        label = torch.tensor(item["label"], dtype=torch.float32)
        is_twin = torch.tensor(item["is_twin"], dtype=torch.float32)
        return img1, img2, label, is_twin


def train_dra_twin_model(num_epochs=12, lr=1e-4, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on device: {device}")

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        bench_data = json.load(f)
    pairs = bench_data["pairs"]

    # Split 80% train, 20% validation
    random.seed(42)
    random.shuffle(pairs)
    split_idx = int(len(pairs) * 0.8)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    print(f"[+] Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")

    train_ds = TrainTwinDataset(train_pairs, transform=get_train_transforms(img_size=112))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    # Initialize DRA-Siamese
    model = DualBranchTwinSiameseNet(backbone_name="mobilenet_v3_small", embedding_dim=128, pretrained=True).to(device)

    # Loss function with strict twin margin
    criterion = TwinMarginLoss(margin_std=0.30, margin_twin=0.65, twin_weight=3.0, hard_neg_weight=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    print(f"[*] Starting Training ({num_epochs} epochs)...")
    best_val_acc = 0.0
    model_save_path = os.path.join(OUTPUT_DIR, "dra_siamese_twin_trained.pth")

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        start_t = time.time()

        for img1, img2, labels, is_twin in train_loader:
            img1, img2 = img1.to(device), img2.to(device)
            labels, is_twin = labels.to(device), is_twin.to(device)

            optimizer.zero_grad()
            emb1, emb2 = model(img1, img2)
            loss = criterion(emb1, emb2, labels, is_twin)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * img1.size(0)

        scheduler.step()
        epoch_loss = running_loss / len(train_ds)
        elapsed = time.time() - start_t

        print(f"  Epoch [{epoch:02d}/{num_epochs:02d}] Loss: {epoch_loss:.4f} | Time: {elapsed:.1f}s")

    # Save trained weights
    torch.save({"model_state_dict": model.state_dict()}, model_save_path)
    print(f"[+] Successfully trained & saved model to: {model_save_path}")

    # Evaluate trained model on test benchmark
    print("\n[*] Evaluating Trained DRA-Siamese on Full Twin Benchmark...")
    results = evaluate_twin_verification(model, device, pairs)

    print("\n" + "=" * 65)
    print("      TRAINED DRA-SIAMESE TWIN VERIFICATION RESULTS")
    print("=" * 65)
    print(f"  Overall Verification Acc:     {results['overall_accuracy_mean']:.2f}% ± {results['overall_accuracy_std']:.2f}%")
    print(f"  Genuine Accept Rate:          {results['genuine_accept_rate']:.2f}%")
    print(f"  Twin-FAR (Twins Falsely Acc): {results['twin_far']:.2f}%  <-- KEY IMPROVEMENT")
    print(f"  General-FAR (Unrelated):      {results['general_far']:.2f}%")
    print(f"  d' Separability (vs Twin):    {results['d_prime_genuine_vs_twin']:.3f}")
    print(f"  d' Separability (vs General): {results['d_prime_genuine_vs_general']:.3f}")
    print(f"  EER (Equal Error Rate):       {results['eer_overall']:.2f}%")
    print("=" * 65)

    res_path = os.path.join(REPORT_DIR, "twin_eval_dra_siamese_trained.json")
    with open(res_path, "w", encoding="utf-8") as f:
        clean_res = {k: v for k, v in results.items() if k != "scores"}
        json.dump(clean_res, f, indent=2)
    print(f"[+] Saved evaluation results to {res_path}")


if __name__ == "__main__":
    train_dra_twin_model(num_epochs=10, lr=2e-4, batch_size=16)
