"""
Real Celebrity Identical Twins Benchmark Evaluator
=================================================
Evaluates Face Verification on REAL Monozygotic Twins using:
  1. Baseline Siamese Network (Vanilla MobileNetV3)
  2. Proposed MultiCropZoomTwinNet (MobileViT Hybrid Backbone + Patch Zooming)
  3. MediaPipe 478 3D Craniofacial Asymmetry Engine (Measuring Epigenetic Divergence on Real Twins)
  4. Two-Factor Biometric Security Pipeline

Usage:
    python test_real_twins_benchmark.py
"""

import os
import sys
import json
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model_architectures import (
    ModularSiameseNetwork,
    MultiCropZoomTwinNet,
    DualBranchTwinSiameseNet,
    get_eval_transforms
)
from face_mesh_asymmetry import FaceMeshAsymmetryAnalyzer
from security_pipeline import TwoFactorBiometricPipeline

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_JSON = os.path.join(SCRIPT_DIR, "datasets", "REAL_TWINS", "real_twins_verification_pairs.json")
REPORT_DIR = os.path.join(SCRIPT_DIR, "research_report")
os.makedirs(REPORT_DIR, exist_ok=True)


class RealTwinPairsDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform or get_eval_transforms(img_size=112)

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


def evaluate_model_on_real_twins(model, device, pairs):
    model.eval()
    dataset = RealTwinPairsDataset(pairs)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    all_scores = []
    all_labels = []
    all_is_twin = []
    all_groups = []

    with torch.no_grad():
        for img1, img2, labels, is_twin, groups, _ in loader:
            img1, img2 = img1.to(device), img2.to(device)
            emb1, emb2 = model(img1, img2)
            sim = F.cosine_similarity(emb1, emb2).cpu().numpy()
            all_scores.extend(sim)
            all_labels.extend(labels.numpy())
            all_is_twin.extend(is_twin.numpy())
            all_groups.extend(groups)

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    all_is_twin = np.array(all_is_twin)

    # Calibrate optimal decision threshold
    thresholds = np.linspace(-1.0, 1.0, 1000)
    best_acc, best_th = 0.0, 0.0
    for th in thresholds:
        acc = np.mean((all_scores >= th) == all_labels)
        if acc > best_acc:
            best_acc, best_th = acc, th

    gen_scores = all_scores[all_labels == 1]
    twin_scores = all_scores[(all_labels == 0) & (all_is_twin == 1)]
    general_scores = all_scores[(all_labels == 0) & (all_is_twin == 0)]

    # Biometric Metrics
    twin_far = float(np.mean(twin_scores >= best_th) * 100.0) if len(twin_scores) > 0 else 0.0
    gen_far = float(np.mean(general_scores >= best_th) * 100.0) if len(general_scores) > 0 else 0.0
    gar = float(np.mean(gen_scores >= best_th) * 100.0) if len(gen_scores) > 0 else 0.0

    # Separability d'
    def calc_d_prime(pos, neg):
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        var_pool = 0.5 * (np.var(pos) + np.var(neg))
        return float(abs(np.mean(pos) - np.mean(neg)) / np.sqrt(var_pool)) if var_pool > 0 else 0.0

    d_prime_twin = calc_d_prime(gen_scores, twin_scores)
    d_prime_general = calc_d_prime(gen_scores, general_scores)

    return {
        "accuracy": round(float(best_acc * 100.0), 2),
        "threshold": round(float(best_th), 4),
        "genuine_accept_rate": round(gar, 2),
        "twin_far": round(twin_far, 2),
        "general_far": round(gen_far, 2),
        "d_prime_vs_twin": round(d_prime_twin, 3),
        "d_prime_vs_general": round(d_prime_general, 3),
    }


def run_real_twins_evaluation():
    if not os.path.exists(BENCHMARK_JSON):
        print(f"[-] Benchmark JSON not found at {BENCHMARK_JSON}.")
        print("[*] Running celebrity_twins_collector.py first...")
        from celebrity_twins_collector import build_real_twins_dataset
        build_real_twins_dataset()

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    pairs = data["pairs"]
    print(f"\n[*] Loaded {len(pairs)} Real Celebrity Twin Pairs ({data['metadata']['num_families']} Families)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Evaluate Vanilla Siamese Baseline
    print("\n[1/3] Evaluating Baseline Vanilla Siamese (MobileNetV3)...")
    vanilla_model = ModularSiameseNetwork(backbone_name="mobilenet_v3_small", embedding_dim=128).to(device)
    vanilla_ckpt = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
    if os.path.exists(vanilla_ckpt):
        ckpt = torch.load(vanilla_ckpt, map_location=device, weights_only=False)
        vanilla_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"  [+] Loaded Vanilla Siamese weights from {vanilla_ckpt}")
    vanilla_res = evaluate_model_on_real_twins(vanilla_model, device, pairs)

    # 2. Evaluate Proposed MultiCropZoomTwinNet (MobileViT)
    print("\n[2/3] Evaluating Proposed MultiCropZoomTwinNet (MobileViT + Local Patch Zooming)...")
    multicrop_model = MultiCropZoomTwinNet(backbone_name="mobilevit", embedding_dim=128).to(device)
    multicrop_ckpt = os.path.join(SCRIPT_DIR, "models", "multicrop_zoom_subcenter_arcface_trained.pth")
    if os.path.exists(multicrop_ckpt):
        ckpt = torch.load(multicrop_ckpt, map_location=device, weights_only=False)
        multicrop_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"  [+] Loaded Trained MultiCropZoom weights from {multicrop_ckpt}")
    else:
        print("  [!] Warning: Trained checkpoint not found, evaluating untrained MultiCropZoomTwinNet.")
    multicrop_res = evaluate_model_on_real_twins(multicrop_model, device, pairs)

    # 3. Evaluate 3D Craniofacial Asymmetry on Real Twins
    print("\n[3/3] Evaluating MediaPipe 478 3D Mesh Asymmetry on Real Twin Imposter Pairs...")
    mesh_analyzer = FaceMeshAsymmetryAnalyzer()
    twin_imposter_pairs = [p for p in pairs if p["is_twin"] == 1]

    asym_distances = []
    asym_discrepancies = []
    for item in twin_imposter_pairs[:50]:
        img1 = Image.open(item["image1"]).convert("RGB")
        img2 = Image.open(item["image2"]).convert("RGB")
        cmp_res = mesh_analyzer.compare_twin_asymmetry(img1, img2)
        if cmp_res["available"]:
            asym_distances.append(cmp_res["asymmetry_euclidean_dist"])
            asym_discrepancies.append(cmp_res["twin_asymmetry_discrepancy_score"])

    mean_asym_dist = float(np.mean(asym_distances)) if asym_distances else 0.0
    mean_asym_discrepancy = float(np.mean(asym_discrepancies)) if asym_discrepancies else 0.0

    print(f"  [+] Mean Real-Twin 3D Asymmetry Distance:    {mean_asym_dist:.4f}")
    print(f"  [+] Mean Real-Twin Epigenetic Discrepancy:   {mean_asym_discrepancy:.4f}")

    # Compile Final Report
    final_report = {
        "benchmark_metadata": data["metadata"],
        "models_evaluated": {
            "Vanilla_Siamese_MobileNetV3": vanilla_res,
            "Proposed_MultiCropZoom_MobileViT": multicrop_res,
        },
        "real_twin_3d_asymmetry": {
            "mean_euclidean_distance": round(mean_asym_dist, 4),
            "mean_epigenetic_discrepancy_score": round(mean_asym_discrepancy, 4),
            "epigenetic_divergence_verified": mean_asym_discrepancy > 0.30
        }
    }

    report_path = os.path.join(REPORT_DIR, "real_twins_benchmark_results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 70)
    print("      REAL CELEBRITY TWINS BENCHMARK EVALUATION RESULTS")
    print("=" * 70)
    print(f" Metric                      Vanilla Siamese    Proposed MultiCropZoom (Ours)")
    print("-" * 70)
    print(f" Overall Accuracy:           {vanilla_res['accuracy']:>6.2f}%            {multicrop_res['accuracy']:>6.2f}%")
    print(f" Genuine Accept Rate (GAR):  {vanilla_res['genuine_accept_rate']:>6.2f}%            {multicrop_res['genuine_accept_rate']:>6.2f}%")
    print(f" Twin-FAR (False Accept):    {vanilla_res['twin_far']:>6.2f}%            {multicrop_res['twin_far']:>6.2f}%  <-- KEY")
    print(f" General-FAR (Unrelated):    {vanilla_res['general_far']:>6.2f}%            {multicrop_res['general_far']:>6.2f}%")
    print(f" d' Separability (vs Twin):  {vanilla_res['d_prime_vs_twin']:>6.3f}             {multicrop_res['d_prime_vs_twin']:>6.3f}")
    print("=" * 70)
    print(f"[+] Full Real Twins Benchmark Results Saved to: {report_path}")

    return final_report


if __name__ == "__main__":
    run_real_twins_evaluation()
