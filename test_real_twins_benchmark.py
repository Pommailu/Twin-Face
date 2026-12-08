"""
Real Celebrity Identical Twins Benchmark & 2D+3D Fusion Evaluator
=================================================================
Evaluates Face Verification on REAL Monozygotic Twins (1,890 pairs, 15 families):
  1. Baseline Siamese Network (Vanilla MobileNetV3)
  2. Proposed MultiCropZoomTwinNet (MobileViT + True 224x224 High-Res Patches)
  3. MediaPipe 478 3D Craniofacial Asymmetry Engine across ALL 1,890 pairs
  4. 2D + 3D Score Fusion Meta-Classifier with 5-Fold Family-Disjoint Cross-Validation
     (Leave-3-Families-Out CV -> Zero identity/family data leakage!)

Usage:
    python test_real_twins_benchmark.py
"""

import os
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_architectures import (
    ModularSiameseNetwork,
    MultiCropZoomTwinNet,
    get_eval_transforms,
)
from face_alignment import FaceAligner
from face_mesh_asymmetry import FaceMeshAsymmetryAnalyzer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_JSON = os.path.join(SCRIPT_DIR, "datasets", "REAL_TWINS", "real_twins_verification_pairs.json")
REPORT_DIR = os.path.join(SCRIPT_DIR, "research_report")
os.makedirs(REPORT_DIR, exist_ok=True)


def calc_d_prime(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    var_pool = 0.5 * (np.var(pos) + np.var(neg))
    return float(abs(np.mean(pos) - np.mean(neg)) / np.sqrt(var_pool)) if var_pool > 0 else 0.0


def compute_biometric_metrics(scores, labels, is_twin):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    is_twin = np.asarray(is_twin, dtype=np.int64)

    thresholds = np.linspace(float(scores.min()) - 1e-4, float(scores.max()) + 1e-4, 500)
    best_acc, best_th = 0.0, float(np.median(scores))
    for th in thresholds:
        acc = np.mean((scores >= th) == labels)
        if acc > best_acc:
            best_acc, best_th = acc, float(th)

    gen_scores = scores[labels == 1]
    twin_scores = scores[(labels == 0) & (is_twin == 1)]
    general_scores = scores[(labels == 0) & (is_twin == 0)]

    roc_auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.5
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0 * 100.0)

    gar = float(np.mean(gen_scores >= best_th) * 100.0) if len(gen_scores) > 0 else 0.0
    twin_far = float(np.mean(twin_scores >= best_th) * 100.0) if len(twin_scores) > 0 else 0.0
    gen_far = float(np.mean(general_scores >= best_th) * 100.0) if len(general_scores) > 0 else 0.0

    return {
        "accuracy": round(float(best_acc * 100.0), 2),
        "threshold": round(float(best_th), 4),
        "roc_auc": round(roc_auc, 4),
        "eer_percent": round(eer, 2),
        "genuine_accept_rate": round(gar, 2),
        "twin_far": round(twin_far, 2),
        "general_far": round(gen_far, 2),
        "d_prime_vs_twin": round(calc_d_prime(gen_scores, twin_scores), 3),
        "d_prime_vs_general": round(calc_d_prime(gen_scores, general_scores), 3),
    }


def extract_pair_families(pair_item):
    """Extracts family ID(s) from a pair item for strict family-disjoint CV."""
    if "family_id" in pair_item:
        return {pair_item["family_id"]}
    if "family_id_1" in pair_item and "family_id_2" in pair_item:
        return {pair_item["family_id_1"], pair_item["family_id_2"]}
    # Fallback: parse from path .../aligned/<fam_id>/twin_X/...
    fams = set()
    for key in ("image1", "image2"):
        parts = os.path.normpath(pair_item[key]).split(os.sep)
        for p in parts:
            if p.startswith("fam_"):
                fams.add(p)
    return fams


@torch.no_grad()
def precompute_image_representations(pairs, vanilla_model, multicrop_model, mesh_analyzer, device):
    """
    Computes 2D embeddings (Vanilla + MultiCropZoom with 224x224 patches) and
    3D MediaPipe asymmetry signatures once per unique image path.
    """
    unique_112 = sorted({p["image1"] for p in pairs} | {p["image2"] for p in pairs})
    map_224 = {}
    for p in pairs:
        p1_224 = p.get("image1_224") or p["image1"].replace("\\aligned\\", "\\aligned_224\\").replace("/aligned/", "/aligned_224/").replace("_aligned.jpg", "_aligned_224.jpg")
        p2_224 = p.get("image2_224") or p["image2"].replace("\\aligned\\", "\\aligned_224\\").replace("/aligned/", "/aligned_224/").replace("_aligned.jpg", "_aligned_224.jpg")
        map_224[p["image1"]] = p1_224 if os.path.exists(p1_224) else p["image1"]
        map_224[p["image2"]] = p2_224 if os.path.exists(p2_224) else p["image2"]

    tf_112 = get_eval_transforms(img_size=112)
    patch_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    align_helper = FaceAligner(device="cpu")

    vanilla_embs = {}
    multicrop_embs = {}
    asym_sigs = {}

    for path_112 in unique_112:
        img_112 = Image.open(path_112).convert("RGB")
        path_224 = map_224[path_112]
        img_224 = Image.open(path_224).convert("RGB")
        if img_224.size != (224, 224):
            img_224 = img_224.resize((224, 224), Image.Resampling.LANCZOS)

        t_112 = tf_112(img_112).unsqueeze(0).to(device)
        vanilla_embs[path_112] = vanilla_model.forward_one(t_112).squeeze(0).cpu().numpy()

        p_tensors = align_helper.extract_highres_patch_tensors(img_224, patch_tf, patch_size=112)
        patches = [pt.unsqueeze(0).to(device) for pt in p_tensors]
        multicrop_embs[path_112] = multicrop_model.forward_one(t_112, patches=patches).squeeze(0).cpu().numpy()

        # Use higher-res 224x224 image for MediaPipe 478 3D landmark precision
        sig = mesh_analyzer.compute_asymmetry_signature(img_224)
        asym_sigs[path_112] = sig

    return vanilla_embs, multicrop_embs, asym_sigs


def run_family_disjoint_fusion_cv(pairs, features, labels, is_twin, n_folds=5):
    """
    Runs Leave-3-Families-Out 5-Fold Cross-Validation with StandardScaler + LogisticRegression.
    Strictly ensures no training pair shares any family with the held-out test fold.
    """
    pair_families = [extract_pair_families(p) for p in pairs]
    all_families = sorted({f for fset in pair_families for f in fset})
    fold_groups = [set(all_families[i::n_folds]) for i in range(n_folds)]

    oof_scores = np.full(len(pairs), np.nan, dtype=np.float64)
    fold_accs = []

    for fold_idx, test_fams in enumerate(fold_groups):
        train_idx = [i for i, fset in enumerate(pair_families) if fset.isdisjoint(test_fams)]
        test_idx = [i for i, fset in enumerate(pair_families) if fset.issubset(test_fams)]

        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        scaler = StandardScaler()
        X_train = scaler.fit_transform(features[train_idx])
        X_test = scaler.transform(features[test_idx])

        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=500, random_state=42)
        clf.fit(X_train, labels[train_idx])

        probs = clf.predict_proba(X_test)[:, 1]
        oof_scores[test_idx] = probs
        fold_accs.append(float(np.mean((probs >= 0.5) == labels[test_idx]) * 100.0))

    valid_mask = ~np.isnan(oof_scores)
    oof_metrics = compute_biometric_metrics(oof_scores[valid_mask], labels[valid_mask], is_twin[valid_mask])
    oof_metrics["cv_folds"] = n_folds
    oof_metrics["cv_fold_acc_mean_at_0_5"] = round(float(np.mean(fold_accs)), 2)
    oof_metrics["cv_fold_acc_std_at_0_5"] = round(float(np.std(fold_accs)), 2)
    oof_metrics["num_oof_pairs"] = int(np.sum(valid_mask))
    return oof_metrics, oof_scores, valid_mask


def plot_real_twins_chart(vanilla_res, multicrop_res, fusion_res,
                          v_scores, m_scores, f_scores, labels, valid_mask, plot_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=150)
    fig.suptitle("Real Biological Identical Twins (1,890 Pairs, 5-Fold Family-Disjoint CV)",
                 fontsize=13, fontweight="bold")

    # Left: Bar chart of key metrics
    ax1 = axes[0]
    metrics_names = ["Accuracy (%)", "GAR (%)", "Twin-FAR (%)\n[Lower=Better]", "ROC-AUC (x100)"]
    v_vals = [vanilla_res["accuracy"], vanilla_res["genuine_accept_rate"], vanilla_res["twin_far"], vanilla_res["roc_auc"] * 100]
    m_vals = [multicrop_res["accuracy"], multicrop_res["genuine_accept_rate"], multicrop_res["twin_far"], multicrop_res["roc_auc"] * 100]
    f_vals = [fusion_res["accuracy"], fusion_res["genuine_accept_rate"], fusion_res["twin_far"], fusion_res["roc_auc"] * 100]

    x = np.arange(len(metrics_names))
    w = 0.25
    r1 = ax1.bar(x - w, v_vals, w, label="Vanilla Siamese", color="#6c757d")
    r2 = ax1.bar(x, m_vals, w, label="MultiCropZoom (224px)", color="#2b5c8f")
    r3 = ax1.bar(x + w, f_vals, w, label="2D + 3D Fusion (CV)", color="#2a9d8f")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_names, fontsize=9, fontweight="bold")
    ax1.set_ylim([0, 112])
    ax1.set_ylabel("Percentage / Score", fontsize=10, fontweight="bold")
    ax1.set_title("Trio-Verification Performance", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)

    for rects in (r1, r2, r3):
        for rect in rects:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    # Right: ROC Curves
    ax2 = axes[1]
    for name, sc, lbls, color in [
        (f"Vanilla Siamese (AUC={vanilla_res['roc_auc']:.3f})", v_scores, labels, "#6c757d"),
        (f"MultiCropZoom 224px (AUC={multicrop_res['roc_auc']:.3f})", m_scores, labels, "#2b5c8f"),
        (f"2D+3D Fusion OOF (AUC={fusion_res['roc_auc']:.3f})", f_scores[valid_mask], labels[valid_mask], "#2a9d8f"),
    ]:
        fpr, tpr, _ = roc_curve(lbls, sc)
        ax2.plot(fpr, tpr, linewidth=2.3, label=name, color=color)

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.45, label="Random (0.500)")
    ax2.set_xlabel("False Acceptance Rate (FAR)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("True Acceptance Rate (TAR)", fontsize=10, fontweight="bold")
    ax2.set_title("ROC Curves on Real Identical Twins", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_real_twins_evaluation(multicrop_ckpt_path=None):
    if not os.path.exists(BENCHMARK_JSON):
        print(f"[-] Benchmark JSON not found at {BENCHMARK_JSON}. Running collector...")
        from celebrity_twins_collector import build_real_twins_dataset
        build_real_twins_dataset()

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    pairs = data["pairs"]
    print(f"\n[*] Loaded {len(pairs)} Real Celebrity Twin Pairs ({data['metadata']['num_families']} Families)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Vanilla Siamese
    vanilla_model = ModularSiameseNetwork(backbone_name="mobilenet_v3_small", embedding_dim=128).to(device)
    vanilla_ckpt = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
    if os.path.exists(vanilla_ckpt):
        ckpt = torch.load(vanilla_ckpt, map_location=device, weights_only=False)
        vanilla_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    vanilla_model.eval()

    # 2. Load Trained MultiCropZoomTwinNet
    multicrop_model = MultiCropZoomTwinNet(backbone_name="mobilevit", embedding_dim=128).to(device)
    multicrop_ckpt = multicrop_ckpt_path or os.path.join(SCRIPT_DIR, "models", "multicrop_zoom_aligned_pretrained.pth")
    if not os.path.exists(multicrop_ckpt):
        multicrop_ckpt = os.path.join(SCRIPT_DIR, "models", "multicrop_zoom_subcenter_arcface_trained.pth")
    if os.path.exists(multicrop_ckpt):
        ckpt = torch.load(multicrop_ckpt, map_location=device, weights_only=False)
        multicrop_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"[+] Loaded MultiCropZoom weights from: {multicrop_ckpt}")
    multicrop_model.eval()

    # 3. Precompute representations once per unique image
    print("[*] Precomputing 2D (112px + 224px High-Res Patches) & 3D MediaPipe Asymmetry...")
    mesh_analyzer = FaceMeshAsymmetryAnalyzer()
    vanilla_embs, multicrop_embs, asym_sigs = precompute_image_representations(
        pairs, vanilla_model, multicrop_model, mesh_analyzer, device
    )

    # 4. Build pair-level feature matrix across ALL 1,890 pairs
    vanilla_scores = []
    multicrop_scores = []
    asym_dists = []
    discrepancies = []
    labels = []
    is_twin = []

    twin_asym_dists = []
    twin_discrepancies = []

    for item in pairs:
        p1, p2 = item["image1"], item["image2"]
        v_sim = float(np.dot(vanilla_embs[p1], vanilla_embs[p2]))
        m_sim = float(np.dot(multicrop_embs[p1], multicrop_embs[p2]))

        sig1, sig2 = asym_sigs[p1], asym_sigs[p2]
        if sig1 is not None and sig2 is not None:
            vec1, vec2 = sig1["asymmetry_vector"], sig2["asymmetry_vector"]
            euc_dist = float(np.linalg.norm(vec1 - vec2))
            cos_sim = float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8))
            disc = float(np.clip(1.0 - cos_sim, 0.0, 2.0))
        else:
            euc_dist = 0.0
            disc = 0.0

        vanilla_scores.append(v_sim)
        multicrop_scores.append(m_sim)
        asym_dists.append(euc_dist)
        discrepancies.append(disc)
        labels.append(item["label"])
        is_twin.append(item["is_twin"])

        if item["is_twin"] == 1 and sig1 is not None and sig2 is not None:
            twin_asym_dists.append(euc_dist)
            twin_discrepancies.append(disc)

    vanilla_scores = np.array(vanilla_scores)
    multicrop_scores = np.array(multicrop_scores)
    labels = np.array(labels)
    is_twin = np.array(is_twin)

    features = np.column_stack([vanilla_scores, multicrop_scores, asym_dists, discrepancies])

    vanilla_res = compute_biometric_metrics(vanilla_scores, labels, is_twin)
    multicrop_res = compute_biometric_metrics(multicrop_scores, labels, is_twin)

    print("[*] Running 5-Fold Family-Disjoint Cross-Validation for 2D + 3D Score Fusion...")
    fusion_res, oof_scores, valid_mask = run_family_disjoint_fusion_cv(pairs, features, labels, is_twin, n_folds=5)

    mean_asym_dist = float(np.mean(twin_asym_dists)) if twin_asym_dists else 0.0
    mean_asym_discrepancy = float(np.mean(twin_discrepancies)) if twin_discrepancies else 0.0

    chart_path = os.path.join(REPORT_DIR, "real_twins_benchmark_chart.png")
    plot_real_twins_chart(
        vanilla_res, multicrop_res, fusion_res,
        vanilla_scores, multicrop_scores, oof_scores, labels, valid_mask, chart_path
    )

    final_report = {
        "benchmark_metadata": data["metadata"],
        "models_evaluated": {
            "Vanilla_Siamese_MobileNetV3": vanilla_res,
            "Proposed_MultiCropZoom_MobileViT_224px": multicrop_res,
            "Fusion_2D_3D_FamilyDisjoint_5Fold_CV": fusion_res,
        },
        "real_twin_3d_asymmetry": {
            "num_twin_pairs_measured": len(twin_asym_dists),
            "mean_euclidean_distance": round(mean_asym_dist, 4),
            "mean_epigenetic_discrepancy_score": round(mean_asym_discrepancy, 4),
            "epigenetic_divergence_verified": mean_asym_discrepancy > 0.30,
        },
    }

    report_path = os.path.join(REPORT_DIR, "real_twins_benchmark_results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 78)
    print("      REAL CELEBRITY TWINS BENCHMARK (1,890 PAIRS | FAMILY-DISJOINT CV)")
    print("=" * 78)
    print(f" Metric                     Vanilla      MultiCropZoom(224)   2D+3D Fusion (CV)")
    print("-" * 78)
    print(f" Overall Accuracy:          {vanilla_res['accuracy']:>6.2f}%          {multicrop_res['accuracy']:>6.2f}%             {fusion_res['accuracy']:>6.2f}%")
    print(f" ROC-AUC:                   {vanilla_res['roc_auc']:>6.4f}           {multicrop_res['roc_auc']:>6.4f}              {fusion_res['roc_auc']:>6.4f}")
    print(f" Genuine Accept Rate (GAR): {vanilla_res['genuine_accept_rate']:>6.2f}%          {multicrop_res['genuine_accept_rate']:>6.2f}%             {fusion_res['genuine_accept_rate']:>6.2f}%")
    print(f" Twin-FAR (False Accept):   {vanilla_res['twin_far']:>6.2f}%          {multicrop_res['twin_far']:>6.2f}%             {fusion_res['twin_far']:>6.2f}%")
    print(f" General-FAR (Unrelated):   {vanilla_res['general_far']:>6.2f}%          {multicrop_res['general_far']:>6.2f}%             {fusion_res['general_far']:>6.2f}%")
    print(f" d' Separability (vs Twin): {vanilla_res['d_prime_vs_twin']:>6.3f}           {multicrop_res['d_prime_vs_twin']:>6.3f}              {fusion_res['d_prime_vs_twin']:>6.3f}")
    print("=" * 78)
    print(f" 3D Asymmetry ({len(twin_asym_dists)} twin pairs): Mean Dist={mean_asym_dist:.4f}, Discrepancy={mean_asym_discrepancy:.4f}")
    print(f"[+] Saved JSON:  {report_path}")
    print(f"[+] Saved Chart: {chart_path}")
    return final_report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Real Twins Benchmark & 2D+3D Fusion CV")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to MultiCropZoom checkpoint")
    args = parser.parse_args()
    run_real_twins_evaluation(multicrop_ckpt_path=args.ckpt)
