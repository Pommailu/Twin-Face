"""
Visual Interpretability via Siamese Grad-CAM Engine
===================================================
Applies Gradient-weighted Class Activation Mapping (Grad-CAM) to the Siamese Network:
- Hooks into the final convolutional feature maps of the backbone
- Backpropagates pairwise cosine similarity score: s = cos(z_A, z_B)
- Generates spatial heatmaps showing which facial landmarks (eyes, nose, mouth contour)
  drive the SAME or DIFFERENT verification decision.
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

from model_architectures import ModularSiameseNetwork, get_eval_transforms, load_model_checkpoint
from evaluation_lfw_10fold import load_lfw_10fold_pairs

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "research_report")


class SiameseGradCAM:
    """
    Grad-CAM implementation tailored for Siamese pairwise face verification.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else model.get_target_conv_layer()

        self.activations = None
        self.gradients = None

        # Register forward & backward hooks
        self.fwd_hook = self.target_layer.register_forward_hook(self._save_activations)
        self.bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, out):
        self.activations = out

    def _save_gradients(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate_heatmap(self, img_tensor, other_emb, maximize=True):
        """
        Computes Grad-CAM heatmap for a single image tensor with respect to the similarity
        with other_emb.
        maximize=True: highlights regions increasing similarity (SAME evidence)
        maximize=False: highlights regions decreasing similarity (DIFFERENT evidence)
        """
        self.model.zero_grad()
        emb = self.model.forward_one(img_tensor)
        sim = F.cosine_similarity(emb, other_emb)

        target_score = sim if maximize else -sim
        target_score.backward(retain_graph=True)

        # Gradients & Activations shape: [1, C, H, W]
        grads = self.gradients
        acts = self.activations

        # Global average pooling of gradients: weights alpha_k
        weights = torch.mean(grads, dim=(2, 3), keepdim=True)
        # Weighted linear combination
        cam = torch.sum(weights * acts, dim=1, keepdim=True)
        # Apply ReLU
        cam = F.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()
        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, float(sim.item())

    def close(self):
        self.fwd_hook.remove()
        self.bwd_hook.remove()


def overlay_heatmap_on_image(img_pil, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlays a normalized 2D heatmap onto the original PIL image.
    """
    img_np = np.array(img_pil.convert("RGB"))
    h, w = img_np.shape[:2]

    # Resize heatmap to match image dimensions
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # Colorize
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend
    blended = np.uint8(alpha * heatmap_color + (1.0 - alpha) * img_np)
    return blended, heatmap_color


def run_interpretability_study(model, device, output_dir=OUTPUT_DIR):
    """
    Runs Grad-CAM interpretability on sample Genuine, Imposter, and Borderline pairs.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*70}")
    print("  VISUAL INTERPRETABILITY VIA SIAMESE GRAD-CAM")
    print(f"{'='*70}")

    transform = get_eval_transforms(img_size=112)
    grad_cam = SiameseGradCAM(model)

    # Load pairs from LFW
    folds = load_lfw_10fold_pairs()
    all_pairs = [p for f in folds for p in f]

    # Pick representative pairs:
    # 1. Clear Genuine Match (Same person, clear images)
    # 2. Clear Imposter Pair (Different people)
    # 3. Hard / Challenging Pair
    gen_candidates = [p for p in all_pairs if p[2] == 1 and p[3] == "clean"]
    imp_candidates = [p for p in all_pairs if p[2] == 0 and p[3] == "clean"]
    hard_candidates = [p for p in all_pairs if p[3] == "hard"]

    test_cases = [
        ("Genuine Match (Same Identity)", gen_candidates[0], True),
        ("Imposter Pair (Different Identity)", imp_candidates[0], False),
        ("Hard Robustness Case (Challenging Conditions)", hard_candidates[0] if hard_candidates else gen_candidates[1], True),
    ]

    fig, axes = plt.subplots(len(test_cases), 4, figsize=(14, 3.8 * len(test_cases)), dpi=150)
    fig.suptitle("Siamese Grad-CAM Saliency: Facial Regions Driving Verification Decisions",
                 fontsize=14, fontweight="bold")

    results_meta = []

    for row, (case_title, pair_info, is_genuine) in enumerate(test_cases):
        p1, p2, label, quality = pair_info
        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")

        t1 = transform(img1).unsqueeze(0).to(device)
        t2 = transform(img2).unsqueeze(0).to(device)

        # Extract embeddings
        with torch.no_grad():
            emb1 = model.forward_one(t1)
            emb2 = model.forward_one(t2)
            cosine_sim = float(F.cosine_similarity(emb1, emb2).item())

        # Generate Grad-CAM heatmaps
        cam1, _ = grad_cam.generate_heatmap(t1, emb2, maximize=is_genuine)
        cam2, _ = grad_cam.generate_heatmap(t2, emb1, maximize=is_genuine)

        overlay1, _ = overlay_heatmap_on_image(img1, cam1, alpha=0.55)
        overlay2, _ = overlay_heatmap_on_image(img2, cam2, alpha=0.55)

        # Plot Row:
        # Col 0: Image 1 Original
        axes[row, 0].imshow(img1)
        axes[row, 0].axis("off")
        axes[row, 0].set_title(f"Subject A\n({os.path.basename(os.path.dirname(p1))})", fontsize=9, fontweight="bold")

        # Col 1: Image 1 Saliency Overlay
        axes[row, 1].imshow(overlay1)
        axes[row, 1].axis("off")
        axes[row, 1].set_title(f"Saliency A (Decision Focus)", fontsize=9, fontweight="bold", color="darkblue")

        # Col 2: Image 2 Original
        axes[row, 2].imshow(img2)
        axes[row, 2].axis("off")
        axes[row, 2].set_title(f"Subject B\n({os.path.basename(os.path.dirname(p2))})", fontsize=9, fontweight="bold")

        # Col 3: Image 2 Saliency Overlay
        axes[row, 3].imshow(overlay2)
        axes[row, 3].axis("off")
        axes[row, 3].set_title(f"Saliency B (Decision Focus)", fontsize=9, fontweight="bold", color="darkblue")

        pred_str = "SAME" if cosine_sim >= 0.53 else "DIFF"
        verdict_color = "darkgreen" if (pred_str == "SAME") == (label == 1) else "crimson"
        row_label = f"[{case_title}]\nCosine Sim: {cosine_sim:.3f} | Pred: {pred_str} | Ground Truth: {'SAME' if label == 1 else 'DIFF'}"
        axes[row, 0].text(-0.1, 0.5, row_label, transform=axes[row, 0].transAxes,
                          fontsize=9, fontweight="bold", rotation=90, va="center", ha="right", color=verdict_color)

        results_meta.append({
            "case": case_title,
            "image1": p1,
            "image2": p2,
            "cosine_similarity": round(cosine_sim, 4),
            "prediction": pred_str,
            "ground_truth": "SAME" if label == 1 else "DIFF",
            "quality": quality,
        })
        print(f"  Processed: {case_title} | Cosine Sim = {cosine_sim:.3f}")

    grad_cam.close()

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "gradcam_visualizations.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved Grad-CAM Plot: {plot_path}")

    # Save JSON summary
    json_path = os.path.join(output_dir, "gradcam_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_meta, f, indent=2)
    print(f"  Saved JSON: {json_path}")

    return results_meta


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Grad-CAM Interpretability on {device}...")

    model = ModularSiameseNetwork(backbone_name="mobilenet_v3_small", embedding_dim=128).to(device)
    model_path = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(SCRIPT_DIR, "models", "best_model.pth")

    print(f"Loading trained weights from {model_path}...")
    model = load_model_checkpoint(model, model_path, device)

    run_interpretability_study(model, device)
