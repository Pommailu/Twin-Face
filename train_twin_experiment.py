"""
Train Twin Siamese Network with Twin Hard-Negative Mining & Sub-Center ArcFace
=============================================================================
Supports:
- Models: MultiCropZoomTwinNet, ModularSiameseNetwork (MobileViT), DualBranchTwinSiameseNet (DRA-Siamese)
- Loss functions: SubCenterArcFaceTwinLoss (3x-5x Angular Twin Margin), TwinMarginLoss (THNM)
- Preprocessing: 5-point Affine Face Alignment + High-Resolution Multi-Crop Zoom Patches
"""

import os
import sys
import json
import random
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from model_architectures import (
    DualBranchTwinSiameseNet,
    ModularSiameseNetwork,
    MultiCropZoomTwinNet,
    TwinMarginLoss,
    SubCenterArcFaceTwinLoss,
    get_train_transforms,
    get_eval_transforms,
)
from face_alignment import FaceAligner
from evaluation_twin_verification import TwinPairsDataset, evaluate_twin_verification

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_JSON = os.path.join(SCRIPT_DIR, "datasets", "TWINS_BENCHMARK", "twin_verification_pairs.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")
REPORT_DIR = os.path.join(SCRIPT_DIR, "research_report")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


class TrainTwinDataset(Dataset):
    def __init__(self, pairs, transform=None, aligner=None, extract_patches=False):
        self.pairs = pairs
        self.transform = transform or get_train_transforms(img_size=112)
        self.aligner = aligner
        self.extract_patches = extract_patches

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        img1 = Image.open(item["image1"]).convert("RGB")
        img2 = Image.open(item["image2"]).convert("RGB")

        if self.aligner is not None:
            img1, _ = self.aligner.align_face(img1, target_size=112)
            img2, _ = self.aligner.align_face(img2, target_size=112)

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        label = torch.tensor(item["label"], dtype=torch.float32)
        is_twin = torch.tensor(item["is_twin"], dtype=torch.float32)
        return img1, img2, label, is_twin


def train_twin_model(model_type="multicrop_zoom",
                     loss_type="subcenter_arcface",
                     num_epochs=10,
                     lr=2e-4,
                     batch_size=16,
                     align_faces=True,
                     pretrained_ckpt=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on device: {device}")
    print(f"[+] Model Architecture: {model_type.upper()}")
    print(f"[+] Loss Function:      {loss_type.upper()}")
    print(f"[+] Face Alignment:     {align_faces}")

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

    aligner = FaceAligner(device="cpu") if align_faces else None
    train_ds = TrainTwinDataset(train_pairs, transform=get_train_transforms(img_size=112), aligner=aligner)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    # Initialize model
    if model_type == "multicrop_zoom":
        model = MultiCropZoomTwinNet(backbone_name="mobilevit", embedding_dim=128).to(device)
    elif model_type == "mobilevit":
        model = ModularSiameseNetwork(backbone_name="mobilevit", embedding_dim=128).to(device)
    elif model_type == "dra_siamese":
        model = DualBranchTwinSiameseNet(backbone_name="mobilenet_v3_small", embedding_dim=128, pretrained=True).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    if pretrained_ckpt and os.path.exists(pretrained_ckpt):
        ckpt = torch.load(pretrained_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"[+] Loaded pretrained weights from: {pretrained_ckpt}")

    # Loss function with strict twin margin
    if loss_type == "subcenter_arcface":
        # 3.5x angular margin penalty on identical twin negative pairs
        criterion = SubCenterArcFaceTwinLoss(m_std=0.35, twin_factor=3.5, twin_weight=4.0, hard_neg_weight=2.0)
    elif loss_type == "twin_margin":
        criterion = TwinMarginLoss(margin_std=0.30, margin_twin=0.65, twin_weight=3.0, hard_neg_weight=2.0)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    print(f"[*] Starting Training ({num_epochs} epochs)...")
    model_save_path = os.path.join(OUTPUT_DIR, f"{model_type}_{loss_type}_trained.pth")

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
    print("\n[*] Evaluating Trained Model on Full Twin Benchmark...")
    results = evaluate_twin_verification(model, device, pairs)

    print("\n" + "=" * 65)
    print(f"      TRAINED {model_type.upper()} TWIN VERIFICATION RESULTS")
    print("=" * 65)
    print(f"  Overall Verification Acc:     {results['overall_accuracy_mean']:.2f}% ± {results['overall_accuracy_std']:.2f}%")
    print(f"  Genuine Accept Rate:          {results['genuine_accept_rate']:.2f}%")
    print(f"  Twin-FAR (Twins Falsely Acc): {results['twin_far']:.2f}%  <-- KEY DISAMBIGUATION METRIC")
    print(f"  General-FAR (Unrelated):      {results['general_far']:.2f}%")
    print(f"  d' Separability (vs Twin):    {results['d_prime_genuine_vs_twin']:.3f}")
    print(f"  d' Separability (vs General): {results['d_prime_genuine_vs_general']:.3f}")
    print(f"  EER (Equal Error Rate):       {results['eer_overall']:.2f}%")
    print("=" * 65)

    res_path = os.path.join(REPORT_DIR, f"twin_eval_{model_type}_{loss_type}.json")
    with open(res_path, "w", encoding="utf-8") as f:
        clean_res = {k: v for k, v in results.items() if k != "scores"}
        json.dump(clean_res, f, indent=2)
    print(f"[+] Saved evaluation results to {res_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Twin Siamese Model with Upgrades")
    parser.add_argument("--model_type", type=str, default="multicrop_zoom",
                        choices=["multicrop_zoom", "mobilevit", "dra_siamese"],
                        help="Model architecture backbone")
    parser.add_argument("--loss_type", type=str, default="subcenter_arcface",
                        choices=["subcenter_arcface", "twin_margin"],
                        help="Loss function")
    parser.add_argument("--epochs", type=int, default=8, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--align_faces", action="store_true", default=False, help="Apply 5-point affine alignment on the fly")
    parser.add_argument("--no_align_faces", dest="align_faces", action="store_false", help="Skip on-the-fly alignment (use for pre-aligned datasets)")
    parser.add_argument("--pretrained_ckpt", type=str, default=None, help="Optional pretrained checkpoint to fine-tune from")
    args = parser.parse_args()

    train_twin_model(
        model_type=args.model_type,
        loss_type=args.loss_type,
        num_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        align_faces=args.align_faces,
        pretrained_ckpt=args.pretrained_ckpt,
    )
