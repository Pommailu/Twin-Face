"""
Identical Twin Face Verification — Baseline Benchmarking Engine
==============================================================
Head-to-head comparison across 3 architectural paradigms on Identical Twins:
  1. Established Heavyweight SOTA: Pretrained FaceNet (InceptionResnetV1, 27.9M params)
  2. Baseline Edge Siamese: Vanilla MobileNetV3-Small (1.1M params, Global AvgPool)
  3. Proposed Architecture: DRA-Siamese (Dual-Branch Region-Aware with CBAM, 1.3M params)

Compares:
  - Model Parameters & Memory Footprint
  - CPU Inference Latency (ms)
  - Twin-FAR (Proportion of identical twins falsely classified as same person)
  - General-FAR (Unrelated error rate)
  - Genuine Verification Accuracy (%)
  - d' Separability Index (Genuine vs Twin)
  - Equal Error Rate (EER)

Outputs:
  - research_report/twin_baseline_comparison.json
  - research_report/twin_baseline_tradeoff.png
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
from evaluation_twin_verification import TwinPairsDataset, evaluate_twin_verification

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_JSON = os.path.join(SCRIPT_DIR, "datasets", "TWINS_BENCHMARK", "twin_verification_pairs.json")
REPORT_DIR = os.path.join(SCRIPT_DIR, "research_report")


class FaceNetTwinWrapper(torch.nn.Module):
    """Wraps FaceNet InceptionResnetV1 for Twin Verification Evaluation"""
    def __init__(self, device):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def forward_one(self, x):
        emb = self.model(x)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, img1, img2):
        return self.forward_one(img1), self.forward_one(img2)


def measure_cpu_latency(model, img_size=112, n_warmup=10, n_runs=50):
    """Measures single-face embedding extraction latency on CPU (ms)"""
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = cpu_model.forward_one(dummy)
        timings = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = cpu_model.forward_one(dummy)
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000.0)
    return float(np.mean(timings))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def run_twin_baseline_benchmarks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Benchmarking on device: {device}")

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        bench_data = json.load(f)
    pairs = bench_data["pairs"]
    print(f"[+] Loaded {len(pairs)} twin verification pairs.")

    models_to_test = {}

    # 1. FaceNet SOTA
    print("[1/3] Loading FaceNet (InceptionResnetV1 pretrained on VGGFace2)...")
    facenet = FaceNetTwinWrapper(device)
    models_to_test["FaceNet (InceptionResnetV1)"] = facenet

    # 2. Vanilla MobileNetV3 Siamese (Original)
    print("[2/3] Loading Vanilla Siamese MobileNetV3 (Original baseline)...")
    vanilla_model = ModularSiameseNetwork(backbone_name="mobilenet_v3_small", embedding_dim=128, pretrained=True)
    base_ckpt = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
    if os.path.exists(base_ckpt):
        vanilla_model = load_model_checkpoint(vanilla_model, base_ckpt, device)
    vanilla_model = vanilla_model.to(device)
    models_to_test["Vanilla Siamese (MobileNetV3)"] = vanilla_model

    # 3. Proposed DRA-Siamese (Dual-Branch with CBAM Micro-Attention)
    print("[3/3] Loading Proposed DRA-Siamese (Dual-Branch Region-Aware)...")
    dra_model = DualBranchTwinSiameseNet(backbone_name="mobilenet_v3_small", embedding_dim=128, pretrained=True)
    dra_ckpt = os.path.join(SCRIPT_DIR, "models", "dra_siamese_twin_trained.pth")
    if os.path.exists(dra_ckpt):
        dra_model = load_model_checkpoint(dra_model, dra_ckpt, device)
    dra_model = dra_model.to(device)
    models_to_test["Proposed DRA-Siamese (Ours)"] = dra_model

    benchmark_summary = []

    for name, model in models_to_test.items():
        print(f"\n{'='*60}\n  Evaluating: {name}\n{'='*60}")
        model.eval()

        # Parameter and latency audit
        params = count_parameters(model)
        size_mb = (params * 4) / (1024 * 1024)
        print(f"  Parameters: {params:,} ({size_mb:.2f} MB)")

        print("  Measuring CPU latency...")
        cpu_latency = measure_cpu_latency(model)
        print(f"  CPU Latency: {cpu_latency:.2f} ms")

        # Put back on device for verification run
        model.to(device)
        eval_res = evaluate_twin_verification(model, device, pairs)

        record = {
            "model_name": name,
            "parameters": params,
            "size_mb": round(size_mb, 2),
            "cpu_latency_ms": round(cpu_latency, 2),
            "overall_accuracy": round(eval_res["overall_accuracy_mean"], 2),
            "overall_accuracy_std": round(eval_res["overall_accuracy_std"], 2),
            "twin_far": round(eval_res["twin_far"], 2),
            "general_far": round(eval_res["general_far"], 2),
            "d_prime_twin": round(eval_res["d_prime_genuine_vs_twin"], 3),
            "d_prime_general": round(eval_res["d_prime_genuine_vs_general"], 3),
            "eer_overall": round(eval_res["eer_overall"], 2),
            "tar_at_far_1_0": round(eval_res["tar_at_far_1_0"], 2),
        }
        benchmark_summary.append(record)

    # Save JSON summary
    summary_path = os.path.join(REPORT_DIR, "twin_baseline_comparison.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, indent=2)
    print(f"\n[+] Saved baseline comparison to: {summary_path}")

    # Generate Publication Trade-off Charts
    plot_baseline_tradeoff(benchmark_summary)


def plot_baseline_tradeoff(records):
    df = pd.DataFrame(records)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    colors = ["#7f8c8d", "#e67e22", "#27ae60"]

    # Chart 1: Twin-FAR Comparison (Lower is better!)
    ax1 = axes[0]
    bars1 = ax1.bar(df["model_name"], df["twin_far"], color=colors, edgecolor="black", width=0.5, alpha=0.85)
    ax1.set_title("Twin-FAR on Identical Twins\n(Lower = Better Disambiguation)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("False Acceptance Rate on Twins (%)", fontsize=11)
    ax1.set_ylim(0, max(df["twin_far"]) * 1.35)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2.0, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")
    ax1.set_xticklabels(df["model_name"], rotation=15, ha="right", fontsize=9)

    # Chart 2: d' Separability Index (Genuine vs Twin) (Higher is better!)
    ax2 = axes[1]
    bars2 = ax2.bar(df["model_name"], df["d_prime_twin"], color=colors, edgecolor="black", width=0.5, alpha=0.85)
    ax2.set_title("d' Separability Index (Genuine vs Twin)\n(Higher = Stronger Statistical Margin)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("d' Separability Index", fontsize=11)
    ax2.set_ylim(0, max(df["d_prime_twin"]) * 1.35)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2.0, h + 0.08, f"{h:.3f}", ha="center", va="bottom", fontweight="bold")
    ax2.set_xticklabels(df["model_name"], rotation=15, ha="right", fontsize=9)

    # Chart 3: Model Efficiency Frontier (Parameters vs CPU Latency)
    ax3 = axes[2]
    scatter_colors = ["#e74c3c", "#f39c12", "#2ecc71"]
    for i, r in df.iterrows():
        ax3.scatter(r["parameters"] / 1e6, r["cpu_latency_ms"], color=scatter_colors[i], s=160, label=r["model_name"], edgecolors="black", zorder=5)
        ax3.annotate(
            f"{r['model_name']}\n({r['parameters']/1e6:.1f}M, {r['cpu_latency_ms']:.1f}ms)",
            (r["parameters"] / 1e6, r["cpu_latency_ms"]),
            textcoords="offset points", xytext=(0, 12), ha="center", fontsize=8.5, fontweight="bold"
        )
    ax3.set_title("Edge Efficiency Pareto Frontier\n(Parameters vs Latency)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Model Parameters (Millions)", fontsize=11)
    ax3.set_ylabel("CPU Latency (ms / image)", fontsize=11)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.set_xlim(-2, max(df["parameters"]/1e6) * 1.25)
    ax3.set_ylim(0, max(df["cpu_latency_ms"]) * 1.3)

    plt.tight_layout()
    chart_path = os.path.join(REPORT_DIR, "twin_baseline_tradeoff.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[+] Saved baseline comparison chart to: {chart_path}")


if __name__ == "__main__":
    run_twin_baseline_benchmarks()
