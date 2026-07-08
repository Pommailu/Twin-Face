"""
Face Dataset Quality Check Tool
================================
รวมหลาย dataset แล้วเช็คคุณภาพข้อมูลว่า clean แค่ไหน
รองรับ: CelebA, LFW, UTKFace, FER2013, ND-TWINS, custom folder

ติดตั้ง dependencies:
    pip install opencv-python pillow numpy pandas matplotlib seaborn tqdm deepface
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import json
import hashlib
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG — แก้ตรงนี้ให้ตรงกับโฟลเดอร์ของคุณ
# ─────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
DATASETS = {
    "CelebA":   os.path.join(BASE_DIR, "CelebA", "img_align_celeba"),
    "LFW":      os.path.join(BASE_DIR, "LFW", "lfw-deepfunneled"),
    "UTKFace":  os.path.join(BASE_DIR, "UTKFace", "UTKFace"),
    "FER2013":  os.path.join(BASE_DIR, "FER2013", "train"),
    # "FFHQ":  os.path.join(BASE_DIR, "FFHQ"),
}
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qc_report")
QUARANTINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quarantine")
SAMPLE_SIZE = 500          # จำนวนรูปที่ sample ต่อ dataset (ใส่ None = ทั้งหมด)
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def collect_image_paths(root: str, max_samples=None) -> list:
    paths = []
    for r, _, files in os.walk(root):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTENSIONS:
                paths.append(os.path.join(r, f))
    if max_samples and len(paths) > max_samples:
        np.random.seed(42)
        paths = list(np.random.choice(paths, max_samples, replace=False))
    return paths


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def check_image(path: str) -> dict:
    result = {
        "path": path,
        "filename": os.path.basename(path),
        "size_kb": round(os.path.getsize(path) / 1024, 2),
        "corrupted": False,
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "channels": None,
        "is_grayscale": False,
        "is_too_small": False,      # < 32x32
        "is_too_dark": False,       # mean brightness < 30
        "is_too_bright": False,     # mean brightness > 225
        "is_blurry": False,         # laplacian var < 50
        "blur_score": None,
        "brightness": None,
        "hash": None,
        "has_face": None,           # ถ้า enable face detection
    }
    try:
        img = cv2.imread(path)
        if img is None:
            result["corrupted"] = True
            return result

        h, w = img.shape[:2]
        result["width"] = w
        result["height"] = h
        result["aspect_ratio"] = round(w / h, 3)
        result["channels"] = img.shape[2] if len(img.shape) == 3 else 1
        result["hash"] = file_hash(path)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        result["brightness"] = round(float(gray.mean()), 2)
        result["blur_score"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)

        result["is_grayscale"] = (result["channels"] == 1) or (
            np.allclose(img[:,:,0], img[:,:,1], atol=5) and
            np.allclose(img[:,:,1], img[:,:,2], atol=5)
        )
        result["is_too_small"]  = w < 32 or h < 32
        result["is_too_dark"]   = result["brightness"] < 30
        result["is_too_bright"] = result["brightness"] > 225
        result["is_blurry"]     = result["blur_score"] < 50

    except Exception as e:
        result["corrupted"] = True
    return result


def detect_faces_opencv(path: str) -> int:
    """ใช้ OpenCV Haar Cascade นับจำนวนหน้าในภาพ"""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    img = cv2.imread(path)
    if img is None:
        return -1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
    return len(faces)


# ─────────────────────────────────────────────
# MAIN QC PIPELINE
# ─────────────────────────────────────────────
def run_qc(datasets: dict, output_dir: str, sample_size=500):
    os.makedirs(output_dir, exist_ok=True)
    all_results = []
    dataset_summary = {}

    print("=" * 60)
    print("  FACE DATASET QUALITY CHECK")
    print("=" * 60)

    for ds_name, ds_path in datasets.items():
        if not os.path.exists(ds_path):
            print(f"\n⚠️  [{ds_name}] ไม่พบ path: {ds_path} — ข้าม")
            continue

        print(f"\n📂 กำลังสแกน: {ds_name}")
        paths = collect_image_paths(ds_path, max_samples=sample_size)
        print(f"   พบ {len(paths):,} รูป (sample)")

        rows = []
        for p in tqdm(paths, desc=f"   เช็ค {ds_name}", ncols=70):
            r = check_image(p)
            r["dataset"] = ds_name
            rows.append(r)

        df = pd.DataFrame(rows)

        # Duplicate detection
        dup_hashes = df[df["hash"].notna()]["hash"].duplicated(keep=False)
        df["is_duplicate"] = dup_hashes.reindex(df.index, fill_value=False)

        all_results.append(df)

        # สรุปต่อ dataset
        n = len(df)
        issues = {
            "total":        n,
            "corrupted":    int(df["corrupted"].sum()),
            "duplicate":    int(df["is_duplicate"].sum()),
            "too_small":    int(df["is_too_small"].sum()),
            "too_dark":     int(df["is_too_dark"].sum()),
            "too_bright":   int(df["is_too_bright"].sum()),
            "blurry":       int(df["is_blurry"].sum()),
            "grayscale":    int(df["is_grayscale"].sum()),
        }
        # นับรูปที่มี "ปัญหาใดๆ" (ไม่นับ grayscale เพราะไม่ใช่ข้อเสีย)
        bad_mask = (
            df["corrupted"] | df["is_duplicate"] |
            df["is_too_small"] | df["is_too_dark"] |
            df["is_too_bright"] | df["is_blurry"]
        )
        issues["clean_count"] = int((~bad_mask).sum())
        issues["clean_pct"] = round(issues["clean_count"] / n * 100, 1) if n else 0
        dataset_summary[ds_name] = issues

        print(f"   ✅ Clean: {issues['clean_pct']}%  "
              f"| 🗑️ Corrupt: {issues['corrupted']}  "
              f"| 👯 Dup: {issues['duplicate']}  "
              f"| 🌫️ Blurry: {issues['blurry']}  "
              f"| 🌑 Dark: {issues['too_dark']}")

    if not all_results:
        print("\n❌ ไม่มี dataset ให้ประมวลผล")
        return

    combined = pd.concat(all_results, ignore_index=True)
    csv_path = os.path.join(output_dir, "qc_results.csv")
    combined.to_csv(csv_path, index=False)
    print(f"\n💾 บันทึก CSV: {csv_path}")

    # JSON summary
    summary_path = os.path.join(output_dir, "qc_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2, ensure_ascii=False)
    print(f"💾 บันทึก Summary: {summary_path}")

    # ─── PLOT REPORT ───
    generate_report(combined, dataset_summary, output_dir)
    print(f"\n📊 บันทึก Report: {output_dir}/qc_report.png")
    print("\n" + "=" * 60)
    print("  OVERALL SUMMARY")
    print("=" * 60)
    for ds, s in dataset_summary.items():
        print(f"  {ds:12s} | {s['total']:>6,} รูป | clean {s['clean_pct']:>5.1f}%")
    print("=" * 60)


# ─────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────
def generate_report(df: pd.DataFrame, summary: dict, output_dir: str):
    sns.set_theme(style="whitegrid", palette="muted")
    fig = plt.figure(figsize=(20, 22))
    fig.suptitle("Face Dataset — Quality Check Report", fontsize=18, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

    datasets = list(summary.keys())
    colors = sns.color_palette("Set2", len(datasets))
    ds_color = {d: c for d, c in zip(datasets, colors)}

    # 1. Clean % per dataset (bar)
    ax1 = fig.add_subplot(gs[0, :2])
    clean_pcts = [summary[d]["clean_pct"] for d in datasets]
    bars = ax1.barh(datasets, clean_pcts, color=[ds_color[d] for d in datasets], edgecolor="white")
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Clean %")
    ax1.set_title("🟢 Clean Percentage per Dataset")
    for bar, pct in zip(bars, clean_pcts):
        ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{pct}%", va="center", fontsize=10)
    ax1.axvline(90, color="green", linestyle="--", alpha=0.5, label="90% threshold")
    ax1.legend()

    # 2. Issue breakdown (stacked bar)
    ax2 = fig.add_subplot(gs[0, 2])
    issue_keys = ["corrupted", "duplicate", "too_small", "too_dark", "too_bright", "blurry", "grayscale"]
    issue_labels = ["Corrupt", "Duplicate", "Too Small", "Too Dark", "Too Bright", "Blurry", "Grayscale"]
    issue_colors = ["#e74c3c", "#e67e22", "#f39c12", "#1abc9c", "#3498db", "#9b59b6", "#95a5a6"]
    bottoms = np.zeros(len(datasets))
    for key, label, color in zip(issue_keys, issue_labels, issue_colors):
        vals = [summary[d].get(key, 0) for d in datasets]
        ax2.barh(datasets, vals, left=bottoms, label=label, color=color, alpha=0.85)
        bottoms += np.array(vals)
    ax2.set_xlabel("จำนวนรูป")
    ax2.set_title("⚠️ Issues Breakdown")
    ax2.legend(fontsize=7, loc="lower right")

    # 3. Resolution distribution
    ax3 = fig.add_subplot(gs[1, 0])
    for ds in datasets:
        sub = df[df["dataset"] == ds].dropna(subset=["width"])
        ax3.hist(sub["width"], bins=30, alpha=0.6, label=ds, color=ds_color[ds])
    ax3.set_xlabel("Width (px)")
    ax3.set_title("📐 Image Width Distribution")
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    for ds in datasets:
        sub = df[df["dataset"] == ds].dropna(subset=["height"])
        ax4.hist(sub["height"], bins=30, alpha=0.6, label=ds, color=ds_color[ds])
    ax4.set_xlabel("Height (px)")
    ax4.set_title("📐 Image Height Distribution")
    ax4.legend(fontsize=8)

    # 4. Brightness distribution
    ax5 = fig.add_subplot(gs[1, 2])
    for ds in datasets:
        sub = df[df["dataset"] == ds].dropna(subset=["brightness"])
        ax5.hist(sub["brightness"], bins=30, alpha=0.6, label=ds, color=ds_color[ds])
    ax5.axvline(30, color="blue", linestyle="--", alpha=0.7, label="Too Dark (<30)")
    ax5.axvline(225, color="red", linestyle="--", alpha=0.7, label="Too Bright (>225)")
    ax5.set_xlabel("Brightness")
    ax5.set_title("💡 Brightness Distribution")
    ax5.legend(fontsize=7)

    # 5. Blur score distribution
    ax6 = fig.add_subplot(gs[2, 0])
    for ds in datasets:
        sub = df[df["dataset"] == ds].dropna(subset=["blur_score"])
        sub_clip = sub["blur_score"].clip(0, 500)
        ax6.hist(sub_clip, bins=30, alpha=0.6, label=ds, color=ds_color[ds])
    ax6.axvline(50, color="red", linestyle="--", alpha=0.7, label="Blurry threshold (<50)")
    ax6.set_xlabel("Blur Score (Laplacian var)")
    ax6.set_title("🌫️ Blur Score Distribution")
    ax6.legend(fontsize=8)

    # 6. File size distribution
    ax7 = fig.add_subplot(gs[2, 1])
    for ds in datasets:
        sub = df[df["dataset"] == ds].dropna(subset=["size_kb"])
        ax7.hist(sub["size_kb"].clip(0, 500), bins=30, alpha=0.6, label=ds, color=ds_color[ds])
    ax7.set_xlabel("File Size (KB)")
    ax7.set_title("💾 File Size Distribution")
    ax7.legend(fontsize=8)

    # 7. Aspect ratio
    ax8 = fig.add_subplot(gs[2, 2])
    for ds in datasets:
        sub = df[df["dataset"] == ds].dropna(subset=["aspect_ratio"])
        ax8.hist(sub["aspect_ratio"].clip(0.3, 3), bins=30, alpha=0.6, label=ds, color=ds_color[ds])
    ax8.axvline(1.0, color="green", linestyle="--", alpha=0.7, label="Square (1:1)")
    ax8.set_xlabel("Aspect Ratio (W/H)")
    ax8.set_title("🔲 Aspect Ratio Distribution")
    ax8.legend(fontsize=8)

    # 8. Summary table
    ax9 = fig.add_subplot(gs[3, :])
    ax9.axis("off")
    table_data = []
    col_labels = ["Dataset", "Total", "Clean%", "Corrupt", "Duplicate", "Too Small", "Too Dark", "Too Bright", "Blurry", "Grayscale"]
    for ds in datasets:
        s = summary[ds]
        table_data.append([
            ds, f"{s['total']:,}", f"{s['clean_pct']}%",
            s["corrupted"], s["duplicate"], s["too_small"],
            s["too_dark"], s["too_bright"], s["blurry"], s["grayscale"]
        ])
    table = ax9.table(cellText=table_data, colLabels=col_labels,
                      cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#ecf0f1")
    ax9.set_title("📋 Full Summary Table", fontsize=11, fontweight="bold", pad=10)

    plt.savefig(os.path.join(output_dir, "qc_report.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────
# OPTIONAL: Export problematic files list
# ─────────────────────────────────────────────
def export_bad_files(csv_path: str, output_dir: str):
    """อ่าน qc_results.csv แล้ว export รายการที่มีปัญหาแยกตาม issue"""
    df = pd.read_csv(csv_path)
    issues = {
        "corrupted":    df[df["corrupted"] == True],
        "duplicate":    df[df["is_duplicate"] == True],
        "too_small":    df[df["is_too_small"] == True],
        "too_dark":     df[df["is_too_dark"] == True],
        "too_bright":   df[df["is_too_bright"] == True],
        "blurry":       df[df["is_blurry"] == True],
    }
    for issue_name, issue_df in issues.items():
        if len(issue_df) > 0:
            out_path = os.path.join(output_dir, f"bad_{issue_name}.csv")
            issue_df[["dataset", "path", "filename"]].to_csv(out_path, index=False)
            print(f"  📋 {issue_name}: {len(issue_df):,} ไฟล์ → {out_path}")


# ─────────────────────────────────────────────
# CLEANING: ย้ายรูปที่มีปัญหาไป quarantine
# ─────────────────────────────────────────────
import shutil

def clean_datasets(datasets: dict, quarantine_dir: str):
    """สแกนรูปทั้งหมด (ไม่ sample) แล้วย้ายรูปที่มีปัญหาไป quarantine"""
    os.makedirs(quarantine_dir, exist_ok=True)
    total_moved = 0

    print("\n" + "=" * 60)
    print("  CLEANING DATASETS — ย้ายรูปที่มีปัญหาไป quarantine")
    print("=" * 60)

    for ds_name, ds_path in datasets.items():
        if not os.path.exists(ds_path):
            continue

        print(f"\n🧹 กำลัง clean: {ds_name}")
        paths = collect_image_paths(ds_path, max_samples=None)  # สแกนทั้งหมด
        print(f"   พบ {len(paths):,} รูป (ทั้งหมด)")

        # เช็คคุณภาพทุกรูป
        rows = []
        for p in tqdm(paths, desc=f"   สแกน {ds_name}", ncols=70):
            r = check_image(p)
            r["dataset"] = ds_name
            rows.append(r)

        df = pd.DataFrame(rows)

        # Duplicate detection (เก็บ 1 ตัว ลบที่เหลือ)
        dup_hashes = df[df["hash"].notna()]["hash"].duplicated(keep="first")
        df["is_duplicate"] = dup_hashes.reindex(df.index, fill_value=False)

        # หา bad files
        bad_mask = (
            df["corrupted"] | df["is_duplicate"] |
            df["is_too_small"] | df["is_too_dark"] |
            df["is_too_bright"] | df["is_blurry"]
        )
        bad_df = df[bad_mask]
        moved = 0

        if len(bad_df) > 0:
            ds_quarantine = os.path.join(quarantine_dir, ds_name)
            os.makedirs(ds_quarantine, exist_ok=True)

            for _, row in bad_df.iterrows():
                src = row["path"]
                if os.path.exists(src):
                    # สร้าง reason tag ในชื่อไฟล์
                    reasons = []
                    if row["corrupted"]:    reasons.append("corrupt")
                    if row["is_duplicate"]: reasons.append("dup")
                    if row["is_too_small"]: reasons.append("small")
                    if row["is_too_dark"]:  reasons.append("dark")
                    if row["is_too_bright"]:reasons.append("bright")
                    if row["is_blurry"]:    reasons.append("blurry")
                    tag = "_".join(reasons)
                    base, ext = os.path.splitext(row["filename"])
                    dest = os.path.join(ds_quarantine, f"{base}__{tag}{ext}")
                    shutil.move(src, dest)
                    moved += 1

            total_moved += moved
            print(f"   🚮 ย้าย {moved:,} รูปไป {ds_quarantine}")
        else:
            print(f"   ✅ ไม่มีรูปที่มีปัญหา — สะอาดอยู่แล้ว")

    print(f"\n📦 รวมย้ายทั้งหมด: {total_moved:,} รูป → {quarantine_dir}")
    return total_moved


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # ── Phase 1: QC ก่อน clean (sample) ──
    print("\n" + "#" * 60)
    print("  PHASE 1: QC ก่อน clean (sample)")
    print("#" * 60)
    run_qc(DATASETS, OUTPUT_DIR, sample_size=SAMPLE_SIZE)

    print("\n🔍 กำลัง export รายการปัญหา...")
    export_bad_files(
        os.path.join(OUTPUT_DIR, "qc_results.csv"),
        OUTPUT_DIR
    )

    # ── Phase 2: Clean — ย้ายรูปที่มีปัญหาทั้งหมด ──
    print("\n" + "#" * 60)
    print("  PHASE 2: CLEANING (สแกนทั้งหมด)")
    print("#" * 60)
    moved = clean_datasets(DATASETS, QUARANTINE_DIR)

    # ── Phase 3: QC หลัง clean (verify) ──
    if moved > 0:
        print("\n" + "#" * 60)
        print("  PHASE 3: QC หลัง clean (verify)")
        print("#" * 60)
        output_after = os.path.join(OUTPUT_DIR, "after_clean")
        run_qc(DATASETS, output_after, sample_size=SAMPLE_SIZE)
        print("\n🎉 ดูผล before/after ได้ที่:")
        print(f"   Before: {OUTPUT_DIR}")
        print(f"   After:  {output_after}")
    else:
        print("\n🎉 ไม่มีรูปที่ต้อง clean — dataset สะอาดอยู่แล้ว!")

    print("\n✅ เสร็จสิ้น!")
