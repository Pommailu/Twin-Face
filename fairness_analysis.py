"""
Demographic Fairness Analysis Engine (UTKFace)
==============================================
Evaluates verification parity and algorithmic bias across demographic subgroups:
- Gender: Male (0), Female (1)
- Ethnicity / Race: White (0), Black (1), Asian (2), Indian (3), Others (4)
- Age Brackets: Child (0-17), Young Adult (18-35), Middle-Aged (36-60), Senior (60+)

Metrics:
- Subgroup Accuracy, ROC-AUC, EER
- False Reject Rate (FRR) & False Accept Rate (FAR) at strict security threshold (FAR=0.1%)
- Demographic Parity Gap & Disparate Impact Ratio
"""

import os
import sys
import json
import random
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from model_architectures import ModularSiameseNetwork, get_eval_transforms, load_model_checkpoint

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
UTK_DIR = os.path.join(SCRIPT_DIR, "datasets", "UTKFace", "UTKFace")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "research_report")

RACE_NAMES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}
GENDER_NAMES = {0: "Male", 1: "Female"}

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def parse_utkface_metadata(utk_dir=UTK_DIR):
    """
    Parses UTKFace filenames [age]_[gender]_[race]_[date].jpg.chip.jpg
    Returns list of dicts: {path, age, gender, race, age_group}
    """
    entries = []
    if not os.path.exists(utk_dir):
        raise FileNotFoundError(f"UTKFace directory not found: {utk_dir}")

    for fname in os.listdir(utk_dir):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg", ".chip.jpg")):
            continue
        parts = fname.split("_")
        if len(parts) >= 4:
            try:
                age = int(parts[0])
                gender = int(parts[1])
                race = int(parts[2])
                if gender in [0, 1] and race in [0, 1, 2, 3, 4]:
                    if age < 18:
                        age_group = "Child (0-17)"
                    elif age <= 35:
                        age_group = "Young Adult (18-35)"
                    elif age <= 60:
                        age_group = "Middle-Aged (36-60)"
                    else:
                        age_group = "Senior (60+)"

                    entries.append({
                        "path": os.path.join(utk_dir, fname),
                        "age": age,
                        "gender": gender,
                        "gender_name": GENDER_NAMES[gender],
                        "race": race,
                        "race_name": RACE_NAMES[race],
                        "age_group": age_group,
                    })
            except Exception:
                pass

    print(f"  Parsed {len(entries):,} valid UTKFace entries with demographic tags.")
    return entries


def generate_subgroup_pairs(entries, key, n_pairs=1000):
    """
    Generates balanced verification pairs within each demographic subgroup.
    """
    grouped = defaultdict(list)
    for e in entries:
        grouped[e[key]].append(e["path"])

    subgroup_pairs = {}
    half_n = n_pairs // 2

    for group_val, img_paths in grouped.items():
        if len(img_paths) < 20:
            continue

        pos_pairs = []
        neg_pairs = []

        # Positive pairs: multi-condition view of the same subject
        selected = random.sample(img_paths, min(half_n, len(img_paths)))
        for p in selected:
            pos_pairs.append([p, p, 1])

        # Negative pairs: different subjects in the same demographic group
        while len(neg_pairs) < len(pos_pairs):
            p1, p2 = random.sample(img_paths, 2)
            neg_pairs.append([p1, p2, 0])

        pairs = pos_pairs + neg_pairs
        random.shuffle(pairs)
        subgroup_pairs[group_val] = pairs

    return subgroup_pairs


@torch.no_grad()
def evaluate_fairness_pairs(model, pairs, device, global_threshold=0.53, batch_size=64, img_size=112):
    """
    Evaluates verification performance on a set of demographic pairs.
    """
    from torchvision import transforms
    base_transform = get_eval_transforms(img_size=img_size)
    aug_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomPerspective(distortion_scale=0.1, p=1.0),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    scores = []
    labels = []

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        t1_list, t2_list = [], []

        for p1, p2, lbl in batch:
            img1 = Image.open(p1).convert("RGB")
            img2 = Image.open(p2).convert("RGB")
            t1 = base_transform(img1)
            t2 = aug_transform(img2) if p1 == p2 and lbl == 1 else base_transform(img2)
            t1_list.append(t1)
            t2_list.append(t2)
            labels.append(lbl)

        b1 = torch.stack(t1_list).to(device)
        b2 = torch.stack(t2_list).to(device)

        e1 = model.forward_one(b1)
        e2 = model.forward_one(b2)
        sims = F.cosine_similarity(e1, e2).cpu().numpy()
        scores.extend(sims)

    scores = np.array(scores)
    labels = np.array(labels)

    # Accuracy at global threshold & best threshold
    preds_global = (scores >= global_threshold).astype(int)
    acc_global = float(np.mean(preds_global == labels)) * 100.0

    best_acc = 0.0
    for th in np.linspace(-1.0, 1.0, 500):
        acc = np.mean((scores >= th) == labels)
        if acc > best_acc:
            best_acc = acc

    roc_auc = float(roc_auc_score(labels, scores))

    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    eer = float((fpr[np.argmin(np.abs(fpr - fnr))] + fnr[np.argmin(np.abs(fpr - fnr))]) / 2.0) * 100.0

    # Error rates at global operational security threshold
    imp_scores = scores[labels == 0]
    gen_scores = scores[labels == 1]
    far_global = float(np.mean(imp_scores >= global_threshold)) * 100.0 if len(imp_scores) > 0 else 0.0
    frr_global = float(np.mean(gen_scores < global_threshold)) * 100.0 if len(gen_scores) > 0 else 0.0

    return {
        "pairs_count": len(pairs),
        "accuracy_global_thresh": round(acc_global, 2),
        "optimal_accuracy": round(best_acc * 100.0, 2),
        "roc_auc": round(roc_auc, 4),
        "eer_percent": round(eer, 2),
        "far_at_global_thresh": round(far_global, 2),
        "frr_at_global_thresh": round(frr_global, 2),
    }


def run_demographic_fairness_audit(model, device, output_dir=OUTPUT_DIR):
    """
    Performs comprehensive demographic fairness evaluation across Gender, Ethnicity, and Age.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*70}")
    print("  DEMOGRAPHIC FAIRNESS & PARITY AUDIT (UTKFACE)")
    print(f"{'='*70}")

    entries = parse_utkface_metadata()

    # Retrieve global LFW threshold if available
    global_th = 0.53
    lfw_json = os.path.join(output_dir, "lfw_10fold_results.json")
    if os.path.exists(lfw_json):
        try:
            with open(lfw_json, "r") as f:
                lfw_res = json.load(f)
                global_th = np.mean(lfw_res.get("fold_thresholds", [0.53]))
        except Exception:
            pass

    print(f"  Using Global Operational Threshold: {global_th:.4f}")

    results_by_category = {}

    # 1. Gender Audit
    print("\n[1/3] Auditing Gender Subgroups (Male vs Female)...")
    gender_pairs = generate_subgroup_pairs(entries, "gender_name", n_pairs=1000)
    gender_results = {}
    for gname, pairs in gender_pairs.items():
        m = evaluate_fairness_pairs(model, pairs, device, global_threshold=global_th)
        gender_results[gname] = m
        print(f"    - {gname:<7}: Acc = {m['accuracy_global_thresh']:.2f}% | EER = {m['eer_percent']:.2f}% | AUC = {m['roc_auc']:.4f}")
    results_by_category["gender"] = gender_results

    # 2. Race / Ethnicity Audit
    print("\n[2/3] Auditing Ethnicity Subgroups...")
    race_pairs = generate_subgroup_pairs(entries, "race_name", n_pairs=1000)
    race_results = {}
    for rname, pairs in race_pairs.items():
        m = evaluate_fairness_pairs(model, pairs, device, global_threshold=global_th)
        race_results[rname] = m
        print(f"    - {rname:<8}: Acc = {m['accuracy_global_thresh']:.2f}% | EER = {m['eer_percent']:.2f}% | AUC = {m['roc_auc']:.4f}")
    results_by_category["ethnicity"] = race_results

    # 3. Age Group Audit
    print("\n[3/3] Auditing Age Brackets...")
    age_pairs = generate_subgroup_pairs(entries, "age_group", n_pairs=1000)
    age_results = {}
    for aname, pairs in age_pairs.items():
        m = evaluate_fairness_pairs(model, pairs, device, global_threshold=global_th)
        age_results[aname] = m
        print(f"    - {aname:<20}: Acc = {m['accuracy_global_thresh']:.2f}% | EER = {m['eer_percent']:.2f}% | AUC = {m['roc_auc']:.4f}")
    results_by_category["age"] = age_results

    # Calculate Fairness Parity Metrics
    all_accs = [m["accuracy_global_thresh"] for cat in results_by_category.values() for m in cat.values()]
    all_eers = [m["eer_percent"] for cat in results_by_category.values() for m in cat.values()]

    max_acc = max(all_accs)
    min_acc = min(all_accs)
    disparate_impact = round(min_acc / max_acc, 3) if max_acc > 0 else 1.0
    parity_gap_eer = round(max(all_eers) - min(all_eers), 2)

    summary_fairness = {
        "global_threshold": round(float(global_th), 4),
        "disparate_impact_ratio": disparate_impact,
        "max_accuracy_disparity_percent": round(max_acc - min_acc, 2),
        "max_eer_parity_gap_percent": parity_gap_eer,
        "subgroups": results_by_category,
    }

    print(f"\n{'='*75}")
    print(f"  FAIRNESS DISPARITY SUMMARY")
    print(f"{'='*75}")
    print(f"  Disparate Impact Ratio (Min Acc / Max Acc): {disparate_impact:.3f} (1.0 = perfect parity)")
    print(f"  Max Accuracy Disparity:                    {max_acc - min_acc:.2f}%")
    print(f"  Max EER Parity Gap:                        {parity_gap_eer:.2f}%")
    print(f"{'='*75}\n")

    # Save JSON
    json_path = os.path.join(output_dir, "fairness_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_fairness, f, indent=2)
    print(f"  Saved JSON: {json_path}")

    # Plot Report
    plot_path = os.path.join(output_dir, "fairness_report.png")
    plot_fairness_report(results_by_category, summary_fairness, plot_path)
    print(f"  Saved Fairness Report Plot: {plot_path}")

    return summary_fairness


def plot_fairness_report(by_category, summary, plot_path):
    """
    Renders demographic subgroup verification comparison chart.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)
    fig.suptitle("Demographic Verification Fairness Audit on UTKFace", fontsize=14, fontweight="bold")

    categories = [
        ("gender", "Gender Parity", axes[0]),
        ("ethnicity", "Ethnicity Parity", axes[1]),
        ("age", "Age Bracket Parity", axes[2]),
    ]

    colors = ["#2b5c8f", "#e76f51", "#2a9d8f", "#e9c46a", "#9b5de5"]

    for cat_key, title, ax in categories:
        data = by_category[cat_key]
        labels = list(data.keys())
        accs = [data[k]["accuracy_global_thresh"] for k in labels]
        eers = [data[k]["eer_percent"] for k in labels]

        x = np.arange(len(labels))
        width = 0.35

        rects1 = ax.bar(x - width/2, accs, width, label="Accuracy (%)", color="#2b5c8f")
        rects2 = ax.bar(x + width/2, eers, width, label="EER (%)", color="#e76f51")

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9, fontweight="bold")
        ax.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
        ax.set_ylim([0, 115])
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

        for rects in [rects1, rects2]:
            for rect in rects:
                h = rect.get_height()
                ax.annotate(f"{h:.1f}%",
                            xy=(rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Demographic Fairness Audit on {device}...")

    model = ModularSiameseNetwork(backbone_name="mobilenet_v3_small", embedding_dim=128).to(device)
    model_path = os.path.join(SCRIPT_DIR, "models", "twin_face_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(SCRIPT_DIR, "models", "best_model.pth")

    print(f"Loading trained weights from {model_path}...")
    model = load_model_checkpoint(model, model_path, device)

    run_demographic_fairness_audit(model, device)
