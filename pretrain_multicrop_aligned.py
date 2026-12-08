"""
Pretrain MultiCropZoomTwinNet on Large 5-Point Aligned Dataset (LFW + CelebA)
=============================================================================
Solves two critical bottlenecks:
1. Pretrains MobileViT + High-Resolution Patch Encoder on 50,000+ 5-Point Aligned
   face pairs (strictly excluding CelebA test pairs to prevent data leakage).
2. Feeds true 224x224 high-resolution aligned crops into extract_highres_patches()
   (Periocular, Nasolabial, Jawline) instead of upscaling 112x112 crops.

Usage:
    python pretrain_multicrop_aligned.py --epochs 8 --num-pairs 50000
"""

import os
import json
import time
import random
import argparse
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from face_alignment import FaceAligner
from model_architectures import (
    MultiCropZoomTwinNet,
    SubCenterArcFaceTwinLoss,
    get_train_transforms,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DATA_DIR = os.path.join(SCRIPT_DIR, "datasets")
LFW_IMG_DIR = os.path.join(BASE_DATA_DIR, "LFW", "lfw-deepfunneled")
if os.path.isdir(os.path.join(LFW_IMG_DIR, "lfw-deepfunneled")):
    LFW_IMG_DIR = os.path.join(LFW_IMG_DIR, "lfw-deepfunneled")
CELEBA_IMG_DIR = os.path.join(BASE_DATA_DIR, "CelebA", "img_align_celeba", "img_align_celeba")
CELEBA_ID_FILE = os.path.join(BASE_DATA_DIR, "CelebA", "identity_CelebA.txt")
CELEBA_TEST_JSON = os.path.join(BASE_DATA_DIR, "CelebA", "celeba_test_pairs.json")

ALIGNED_CACHE_DIR = os.path.join(BASE_DATA_DIR, "ALIGNED_PRETRAIN_224")
MANIFEST_PATH = os.path.join(ALIGNED_CACHE_DIR, "manifest.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")
os.makedirs(ALIGNED_CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_aligned_pretrain_cache(max_lfw_imgs=6000, max_celeba_imgs=6000, seed=42):
    """
    Aligns LFW + CelebA training images to 224x224 using 5-point Umeyama affine transform.
    Strictly excludes all CelebA identities appearing in celeba_test_pairs.json.
    """
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if len(manifest.get("id_to_paths", {})) >= 500:
            total = sum(len(v) for v in manifest["id_to_paths"].values())
            print(f"[+] Loaded cached 5-point aligned pretrain set: {len(manifest['id_to_paths'])} IDs, {total} images")
            return manifest["id_to_paths"]

    random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    aligner = FaceAligner(device=device)

    # 1. Collect LFW identities with >= 2 images
    raw_id_to_imgs = {}
    if os.path.exists(LFW_IMG_DIR):
        lfw_count = 0
        for person in sorted(os.listdir(LFW_IMG_DIR)):
            p_dir = os.path.join(LFW_IMG_DIR, person)
            if not os.path.isdir(p_dir):
                continue
            imgs = [os.path.join(p_dir, f) for f in sorted(os.listdir(p_dir)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if len(imgs) >= 2:
                raw_id_to_imgs[f"lfw_{person}"] = imgs[:10]
                lfw_count += len(imgs[:10])
                if lfw_count >= max_lfw_imgs:
                    break
        print(f"[*] Selected LFW pretrain pool: {len(raw_id_to_imgs)} IDs ({lfw_count} images)")

    # 2. Exclude CelebA test images & identities
    excluded_basenames = set()
    if os.path.exists(CELEBA_TEST_JSON):
        with open(CELEBA_TEST_JSON, "r", encoding="utf-8") as f:
            test_pairs = json.load(f)
        for p1, p2, _ in test_pairs:
            excluded_basenames.add(os.path.basename(p1))
            excluded_basenames.add(os.path.basename(p2))

    celeba_by_id = defaultdict(list)
    excluded_pids = set()
    if os.path.exists(CELEBA_ID_FILE):
        with open(CELEBA_ID_FILE, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    img_name, pid = parts
                    if img_name in excluded_basenames:
                        excluded_pids.add(pid)
                    else:
                        full_path = os.path.join(CELEBA_IMG_DIR, img_name)
                        celeba_by_id[pid].append(full_path)

    celeba_count = 0
    celeba_ids_added = 0
    candidate_pids = [pid for pid, imgs in celeba_by_id.items() if pid not in excluded_pids and len(imgs) >= 4]
    random.shuffle(candidate_pids)
    for pid in candidate_pids:
        imgs = [p for p in celeba_by_id[pid][:8] if os.path.exists(p)]
        if len(imgs) >= 2:
            raw_id_to_imgs[f"celeba_{pid}"] = imgs
            celeba_count += len(imgs)
            celeba_ids_added += 1
            if celeba_count >= max_celeba_imgs:
                break
    print(f"[*] Selected CelebA pretrain pool (test-disjoint): {celeba_ids_added} IDs ({celeba_count} images)")

    # 3. Align all selected images to 224x224
    aligned_id_to_paths = defaultdict(list)
    total_target = sum(len(v) for v in raw_id_to_imgs.values())
    done = 0
    t0 = time.time()

    for uid, img_paths in raw_id_to_imgs.items():
        uid_dir = os.path.join(ALIGNED_CACHE_DIR, uid)
        os.makedirs(uid_dir, exist_ok=True)
        for idx, src_path in enumerate(img_paths):
            dst_path = os.path.join(uid_dir, f"{idx:02d}_224.jpg")
            if os.path.exists(dst_path):
                aligned_id_to_paths[uid].append(dst_path)
            else:
                try:
                    raw_pil = Image.open(src_path).convert("RGB")
                    aligned_224, _ = aligner.align_face(raw_pil, target_size=224)
                    if aligned_224 is not None:
                        aligned_224.save(dst_path, quality=92)
                        aligned_id_to_paths[uid].append(dst_path)
                except Exception:
                    pass
            done += 1
            if done % 1000 == 0:
                print(f"  Aligned {done}/{total_target} images ({time.time() - t0:.1f}s)...")

    # Keep only IDs with >= 2 aligned images
    clean_map = {k: v for k, v in aligned_id_to_paths.items() if len(v) >= 2}
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({"id_to_paths": clean_map}, f)
    total_saved = sum(len(v) for v in clean_map.values())
    print(f"[+] Saved {total_saved} 5-point aligned 224x224 images across {len(clean_map)} IDs in {time.time() - t0:.1f}s")
    return clean_map


def sample_pretrain_pairs(id_to_paths, num_pairs=50000, seed=42):
    """Generates balanced positive and negative pairs."""
    random.seed(seed)
    ids = list(id_to_paths.keys())
    half = num_pairs // 2
    pos_pairs = []
    neg_pairs = []

    while len(pos_pairs) < half:
        uid = random.choice(ids)
        imgs = id_to_paths[uid]
        p1, p2 = random.sample(imgs, 2)
        pos_pairs.append((p1, p2, 1))

    while len(neg_pairs) < half:
        u1, u2 = random.sample(ids, 2)
        p1 = random.choice(id_to_paths[u1])
        p2 = random.choice(id_to_paths[u2])
        neg_pairs.append((p1, p2, 0))

    pairs = pos_pairs + neg_pairs
    random.shuffle(pairs)
    return pairs


class HighResMultiCropPairDataset(Dataset):
    """
    Loads 224x224 5-point aligned images, produces:
    - global 112x112 tensor
    - 3 high-resolution 112x112 patches cropped from the 224x224 canvas
    """
    def __init__(self, pairs, aligner_helper, is_train=True):
        self.pairs = pairs
        self.aligner = aligner_helper
        if is_train:
            self.global_tf = get_train_transforms(img_size=112, device_augment=True)
            self.patch_tf = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.global_tf = transforms.Compose([
                transforms.Resize((112, 112)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            self.patch_tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.pairs)

    def _load_one(self, path_224):
        img_224 = Image.open(path_224).convert("RGB")
        g_tensor = self.global_tf(img_224)
        p_tensors = self.aligner.extract_highres_patch_tensors(img_224, self.patch_tf, patch_size=112)
        return g_tensor, p_tensors[0], p_tensors[1], p_tensors[2]

    def __getitem__(self, idx):
        p1, p2, lbl = self.pairs[idx]
        g1, p1_a, p1_b, p1_c = self._load_one(p1)
        g2, p2_a, p2_b, p2_c = self._load_one(p2)
        return (
            g1, p1_a, p1_b, p1_c,
            g2, p2_a, p2_b, p2_c,
            torch.tensor(lbl, dtype=torch.float32),
            torch.tensor(0.0, dtype=torch.float32),
        )


def pretrain_multicrop(epochs=8, num_pairs=50000, batch_size=64, lr=5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(" PRETRAINING MULTICROP_ZOOM (MOBILEVIT) ON 5-POINT ALIGNED LFW + CELEBA")
    print("=" * 70)
    print(f"[*] Device: {device} | Epochs: {epochs} | Pairs: {num_pairs:,} | Batch: {batch_size}")

    id_to_paths = build_aligned_pretrain_cache()
    pairs = sample_pretrain_pairs(id_to_paths, num_pairs=num_pairs)

    # Dummy FaceAligner instance just for extract_highres_patches (CPU, lightweight)
    patch_helper = FaceAligner(device="cpu")
    ds = HighResMultiCropPairDataset(pairs, patch_helper, is_train=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    model = MultiCropZoomTwinNet(backbone_name="mobilevit", embedding_dim=128).to(device)
    criterion = SubCenterArcFaceTwinLoss(m_std=0.35, twin_factor=3.5, twin_weight=4.0, hard_neg_weight=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    save_path = os.path.join(OUTPUT_DIR, "multicrop_zoom_aligned_pretrained.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        t0 = time.time()

        for g1, p1_a, p1_b, p1_c, g2, p2_a, p2_b, p2_c, labels, is_twin in loader:
            g1 = g1.to(device, non_blocking=True)
            g2 = g2.to(device, non_blocking=True)
            patches1 = [p1_a.to(device, non_blocking=True), p1_b.to(device, non_blocking=True), p1_c.to(device, non_blocking=True)]
            patches2 = [p2_a.to(device, non_blocking=True), p2_b.to(device, non_blocking=True), p2_c.to(device, non_blocking=True)]
            labels = labels.to(device, non_blocking=True)
            is_twin = is_twin.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                emb1, emb2 = model(g1, g2, patches1=patches1, patches2=patches2)
                loss = criterion(emb1, emb2, labels, is_twin)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * g1.size(0)

        scheduler.step()
        avg_loss = running_loss / (len(loader) * batch_size)
        print(f"  Epoch [{epoch:02d}/{epochs:02d}] Loss: {avg_loss:.4f} | Time: {time.time() - t0:.1f}s")

        # Save after each epoch so progress is never lost
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, save_path)

    print(f"[+] Pretrained MultiCropZoomTwinNet saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain MultiCropZoomTwinNet on 5-Point Aligned LFW+CelebA")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--num-pairs", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    pretrain_multicrop(
        epochs=args.epochs,
        num_pairs=args.num_pairs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
