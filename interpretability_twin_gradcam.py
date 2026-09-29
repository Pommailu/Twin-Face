"""
Identical Twin Explainability Engine — Comparative Siamese Grad-CAM
===================================================================
Visualizes spatial saliency heatmaps on Identical Twin Imposters:
Shows exactly which facial landmarks drive the verification decision.

Compares:
  - Vanilla Siamese Network (Global AvgPool - struggles to focus on micro-discrepancies)
  - Proposed DRA-Siamese Network (CBAM Micro-Attention - focuses sharply on periocular & nasolabial folds)

Outputs:
  - research_report/twin_gradcam_comparison.png
"""

import os
import sys
import json
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_architectures import (
    ModularSiameseNetwork,
    DualBranchTwinSiameseNet,
    get_eval_transforms,
    load_model_checkpoint
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_JSON = os.path.join(SCRIPT_DIR, "datasets", "TWINS_BENCHMARK", "twin_verification_pairs.json")
REPORT_DIR = os.path.join(SCRIPT_DIR, "research_report")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")


class TwinSiameseGradCAM:
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.target_layer = model.get_target_conv_layer()
        self.activations = None
        self.gradients = None

        self.fwd_hook = self.target_layer.register_forward_hook(self._fwd_hook)
        self.bwd_hook = self.target_layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.activations = out

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, img_tensor, other_emb):
        self.model.zero_grad()
        emb = self.model.forward_one(img_tensor)
        cos_sim = F.cosine_similarity(emb, other_emb)
        cos_sim.backward(retain_graph=True)

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(cam, size=(img_tensor.size(2), img_tensor.size(3)), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, cos_sim.item()


def overlay_cam(img_pil, cam, colormap=cv2.COLORMAP_JET):
    w, h = img_pil.size
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.float32(heatmap) / 255.0 * 0.45 + np.float32(img_pil) / 255.0 * 0.55
    overlay = np.clip(overlay, 0, 1)
    return overlay


def run_twin_gradcam_analysis():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running Twin Grad-CAM Analysis on {device}...")

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        bench_data = json.load(f)
    pairs = bench_data["pairs"]

    # Select representative pairs:
    # 1. Genuine Pair (Same person)
    # 2. Twin Imposter Pair (Identical Twins)
    # 3. General Imposter Pair (Unrelated)
    selected_pairs = {}
    for p in pairs:
        grp = p["group"]
        if grp not in selected_pairs:
            selected_pairs[grp] = p
        if len(selected_pairs) == 3:
            break

    # Load Baseline Vanilla Model
    vanilla = ModularSiameseNetwork("mobilenet_v3_small", 128, pretrained=True)
    base_ckpt = os.path.join(OUTPUT_DIR, "twin_face_model.pth")
    if os.path.exists(base_ckpt):
        vanilla = load_model_checkpoint(vanilla, base_ckpt, device)
    vanilla = vanilla.to(device)

    # Load Trained DRA-Siamese Model
    dra = DualBranchTwinSiameseNet("mobilenet_v3_small", 128, pretrained=True)
    dra_ckpt = os.path.join(OUTPUT_DIR, "dra_siamese_twin_trained.pth")
    if os.path.exists(dra_ckpt):
        dra = load_model_checkpoint(dra, dra_ckpt, device)
    dra = dra.to(device)

    transform = get_eval_transforms(112)

    cam_vanilla = TwinSiameseGradCAM(vanilla)
    cam_dra = TwinSiameseGradCAM(dra)

    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    titles = [
        "Image A (Input)",
        "Image B (Input)",
        "Vanilla Saliency (Global)",
        "DRA-Siamese Saliency (Micro-Attn)"
    ]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=10)

    row_labels = ["Genuine (Same Person)", "Identical Twins (Hard Neg)", "General Imposter (Unrelated)"]
    groups = ["genuine", "twin_imposter", "general_imposter"]

    for row_idx, grp in enumerate(groups):
        p = selected_pairs[grp]
        img1_pil = Image.open(p["image1"]).convert("RGB").resize((112, 112))
        img2_pil = Image.open(p["image2"]).convert("RGB").resize((112, 112))

        t1 = transform(img1_pil).unsqueeze(0).to(device)
        t2 = transform(img2_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            e1_v = vanilla.forward_one(t1)
            e2_v = vanilla.forward_one(t2)
            e1_d = dra.forward_one(t1)
            e2_d = dra.forward_one(t2)

        cam_map_v, sim_v = cam_vanilla.generate(t1, e2_v)
        cam_map_d, sim_d = cam_dra.generate(t1, e2_d)

        over_v = overlay_cam(img1_pil, cam_map_v)
        over_d = overlay_cam(img1_pil, cam_map_d)

        axes[row_idx, 0].imshow(img1_pil)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 0].set_ylabel(row_labels[row_idx], fontsize=11, fontweight="bold")

        axes[row_idx, 1].imshow(img2_pil)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(over_v)
        axes[row_idx, 2].axis("off")
        axes[row_idx, 2].set_xlabel(f"Sim: {sim_v:.3f}", fontsize=10)

        axes[row_idx, 3].imshow(over_d)
        axes[row_idx, 3].axis("off")
        axes[row_idx, 3].set_xlabel(f"Sim: {sim_d:.3f}", fontsize=10)

    plt.suptitle("Explainable Biometrics: Siamese Grad-CAM on Identical Twins", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    out_path = os.path.join(REPORT_DIR, "twin_gradcam_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[+] Saved comparative Grad-CAM figure to: {out_path}")


if __name__ == "__main__":
    run_twin_gradcam_analysis()
