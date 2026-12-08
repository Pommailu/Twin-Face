"""
Automated Celebrity Twins Collector & Benchmark Builder
======================================================
Collects high-resolution authentic photographs of famous identical twins
from Wikimedia Commons (Public Domain / Creative Commons), automatically
crops and aligns faces using 5-Point Affine Transformation, and builds
the Trio-Verification benchmark dataset for real-world identical twin evaluation.

Features:
- Curated list of 15 identical twin celebrity pairs (30 unique individuals)
- Automated Wikimedia Commons image extraction with rate-limiting
- MTCNN-based face detection and quality filtering (rejects non-faces or poor crops)
- 5-Point Affine Canonical Alignment (112x112 and 224x224)
- Automated Generation of Trio-Verification Benchmark JSON:
    * Genuine Pairs (Same twin, different photos)
    * Twin Imposter Pairs (Twin A vs Twin B - Extreme Hard Negative)
    * General Imposter Pairs (Twin vs Unrelated Celebrity)

Usage:
    python celebrity_twins_collector.py
"""

import os
import sys
import time
import json
import hashlib
import argparse
import urllib.request
import urllib.parse
from PIL import Image
import numpy as np
import cv2
import torch

from face_alignment import FaceAligner

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "datasets")
REAL_TWINS_DIR = os.path.join(BASE_DIR, "REAL_TWINS")
RAW_IMG_DIR = os.path.join(REAL_TWINS_DIR, "raw")
ALIGNED_IMG_DIR = os.path.join(REAL_TWINS_DIR, "aligned")
ALIGNED_224_DIR = os.path.join(REAL_TWINS_DIR, "aligned_224")
PAIRS_JSON_PATH = os.path.join(REAL_TWINS_DIR, "real_twins_verification_pairs.json")

# 15 Curated Identical Twin Celebrity Pairs (Monozygotic Twins)
CELEBRITY_TWIN_PAIRS = [
    {
        "family_id": "fam_sprouse",
        "twin_a_name": "Cole Sprouse",
        "twin_b_name": "Dylan Sprouse",
        "occupation": "Actor"
    },
    {
        "family_id": "fam_winklevoss",
        "twin_a_name": "Cameron Winklevoss",
        "twin_b_name": "Tyler Winklevoss",
        "occupation": "Entrepreneur / Athlete"
    },
    {
        "family_id": "fam_phelps",
        "twin_a_name": "James Phelps",
        "twin_b_name": "Oliver Phelps",
        "occupation": "Actor (Harry Potter Weasley Twins)"
    },
    {
        "family_id": "fam_olsen",
        "twin_a_name": "Mary-Kate Olsen",
        "twin_b_name": "Ashley Olsen",
        "occupation": "Designer / Actress"
    },
    {
        "family_id": "fam_bella",
        "twin_a_name": "Brie Bella",
        "twin_b_name": "Nikki Bella",
        "occupation": "WWE Wrestler / TV Personality"
    },
    {
        "family_id": "fam_mowry",
        "twin_a_name": "Tia Mowry",
        "twin_b_name": "Tamera Mowry",
        "occupation": "Actress"
    },
    {
        "family_id": "fam_ashmore",
        "twin_a_name": "Shawn Ashmore",
        "twin_b_name": "Aaron Ashmore",
        "occupation": "Actor (X-Men / Smallville)"
    },
    {
        "family_id": "fam_carver",
        "twin_a_name": "Charlie Carver",
        "twin_b_name": "Max Carver",
        "occupation": "Actor (Teen Wolf)"
    },
    {
        "family_id": "fam_madden",
        "twin_a_name": "Joel Madden",
        "twin_b_name": "Benji Madden",
        "occupation": "Musician (Good Charlotte)"
    },
    {
        "family_id": "fam_london",
        "twin_a_name": "Jason London",
        "twin_b_name": "Jeremy London",
        "occupation": "Actor (Dazed and Confused)"
    },
    {
        "family_id": "fam_barber",
        "twin_a_name": "Ronde Barber",
        "twin_b_name": "Tiki Barber",
        "occupation": "NFL Football Player"
    },
    {
        "family_id": "fam_morris",
        "twin_a_name": "Marcus Morris",
        "twin_b_name": "Markieff Morris",
        "occupation": "NBA Basketball Player"
    },
    {
        "family_id": "fam_hennessy",
        "twin_a_name": "Jill Hennessy",
        "twin_b_name": "Jacqueline Hennessy",
        "occupation": "Actress / Journalist"
    },
    {
        "family_id": "fam_goss",
        "twin_a_name": "Luke Goss",
        "twin_b_name": "Matt Goss",
        "occupation": "Musician / Actor (Bros)"
    },
    {
        "family_id": "fam_bryan",
        "twin_a_name": "Bob Bryan",
        "twin_b_name": "Mike Bryan",
        "occupation": "Tennis Champion"
    }
]


def ensure_directories():
    os.makedirs(REAL_TWINS_DIR, exist_ok=True)
    os.makedirs(RAW_IMG_DIR, exist_ok=True)
    os.makedirs(ALIGNED_IMG_DIR, exist_ok=True)
    os.makedirs(ALIGNED_224_DIR, exist_ok=True)


def fetch_image_urls(person_name, max_images=24):
    """
    Queries Wikimedia Commons API for Creative Commons / Public Domain images of the person.
    Requests high-quality scaled thumbnails (800px) for fast transfer and optimal MTCNN face detection.
    """
    encoded_name = urllib.parse.quote(person_name)
    gsr_limit = min(max_images * 3, 50)
    api_url = (
        f"https://commons.wikimedia.org/w/api.php?action=query&format=json"
        f"&generator=search&gsrnamespace=6&gsrsearch={encoded_name}"
        f"&gsrlimit={gsr_limit}&prop=imageinfo&iiprop=url&iiurlwidth=800"
    )
    headers = {"User-Agent": "TwinFaceResearchCollector/1.0 (academic; mailto:biometrics_lab@university.edu)"}
    req = urllib.request.Request(api_url, headers=headers)

    try:
        time.sleep(0.4)  # Polite rate limiting to avoid HTTP 429
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        urls = []
        for pid, pdata in pages.items():
            info_list = pdata.get("imageinfo", [])
            if info_list:
                info = info_list[0]
                # Prefer scaled thumbnail (800px) over gigantic raw camera originals
                img_url = info.get("thumburl") or info.get("url")
                if img_url and any(ext in img_url.lower() for ext in [".jpg", ".jpeg", ".png"]):
                    urls.append(img_url)
        return urls[:max_images]
    except Exception as e:
        print(f"    [!] Error querying Wikimedia Commons for {person_name}: {e}")
        return []


def download_and_align_person(person_name, save_folder, save_folder_224, aligner, max_faces=8):
    """
    Downloads images for person, runs 5-point face alignment at both 112x112 and 224x224,
    and saves canonical faces. Preserves existing paired 112+224 images and deduplicates by content hash.
    Returns tuple (saved_paths_112, saved_paths_224).
    """
    os.makedirs(save_folder, exist_ok=True)
    os.makedirs(save_folder_224, exist_ok=True)
    existing_files = sorted(
        f for f in os.listdir(save_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    existing_224 = sorted(
        f for f in os.listdir(save_folder_224)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    # Keep only if BOTH 112 and 224 exist in matching count; otherwise re-sync cleanly
    if len(existing_files) >= max_faces and len(existing_224) >= len(existing_files):
        return (
            [os.path.join(save_folder, f) for f in existing_files[:max_faces]],
            [os.path.join(save_folder_224, f) for f in existing_224[:max_faces]],
        )

    saved_paths = []
    saved_paths_224 = []
    seen_hashes = set()
    if len(existing_files) == len(existing_224) and len(existing_files) > 0:
        saved_paths = [os.path.join(save_folder, f) for f in existing_files]
        saved_paths_224 = [os.path.join(save_folder_224, f) for f in existing_224]
        for p in saved_paths:
            with open(p, "rb") as f:
                seen_hashes.add(hashlib.md5(f.read()).hexdigest())

    urls = fetch_image_urls(person_name, max_images=max_faces * 3)
    headers = {"User-Agent": "TwinFaceResearchCollector/1.0 (academic; mailto:biometrics_lab@university.edu)"}

    for url in urls:
        if len(saved_paths) >= max_faces:
            break
        try:
            time.sleep(0.3)  # Polite spacing between image fetches
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                img_bytes = resp.read()

            raw_pil = Image.open(urllib.request.io.BytesIO(img_bytes)).convert("RGB")

            # Downsample if unusually massive to accelerate MTCNN landmark detection
            if max(raw_pil.size) > 1200:
                raw_pil.thumbnail((1200, 1200), Image.Resampling.LANCZOS)

            # Validate and align face at both 224x224 (for high-res patches) and 112x112
            aligned_224, _ = aligner.align_face(raw_pil, target_size=224)
            aligned_112 = aligned_224.resize((112, 112), Image.Resampling.LANCZOS) if aligned_224 is not None else None
            if aligned_112 is not None and aligned_224 is not None:
                img_hash = hashlib.md5(aligned_112.tobytes()).hexdigest()
                if img_hash in seen_hashes:
                    continue
                seen_hashes.add(img_hash)

                idx_num = len(saved_paths) + 1
                save_path = os.path.join(save_folder, f"{idx_num:02d}_aligned.jpg")
                save_path_224 = os.path.join(save_folder_224, f"{idx_num:02d}_aligned_224.jpg")
                aligned_112.save(save_path, quality=95)
                aligned_224.save(save_path_224, quality=95)
                saved_paths.append(save_path)
                saved_paths_224.append(save_path_224)
                print(f"    [+] Saved 112+224 aligned face: {idx_num:02d}")
        except Exception:
            continue

    return saved_paths, saved_paths_224


def build_real_twins_dataset(target_pairs_per_person=8):
    """
    Downloads, aligns, and builds the benchmark dataset.
    """
    ensure_directories()
    align_device = "cuda" if torch.cuda.is_available() else "cpu"
    aligner = FaceAligner(device=align_device)

    print("=" * 70)
    print(" AUTOMATED CELEBRITY IDENTICAL TWINS COLLECTOR")
    print(f" Targets: {len(CELEBRITY_TWIN_PAIRS)} Families ({len(CELEBRITY_TWIN_PAIRS)*2} Identical Twins)")
    print("=" * 70)

    dataset_catalog = {}

    for fam in CELEBRITY_TWIN_PAIRS:
        fam_id = fam["family_id"]
        t_a = fam["twin_a_name"]
        t_b = fam["twin_b_name"]

        print(f"\n[*] Processing Family: {fam_id} ({t_a} & {t_b})")

        dir_a = os.path.join(ALIGNED_IMG_DIR, fam_id, "twin_A")
        dir_b = os.path.join(ALIGNED_IMG_DIR, fam_id, "twin_B")
        dir_a_224 = os.path.join(ALIGNED_224_DIR, fam_id, "twin_A")
        dir_b_224 = os.path.join(ALIGNED_224_DIR, fam_id, "twin_B")

        # Download and align Twin A
        print(f"  --> Downloading & Aligning: {t_a}")
        faces_a, faces_a_224 = download_and_align_person(t_a, dir_a, dir_a_224, aligner, max_faces=target_pairs_per_person)

        # Download and align Twin B
        print(f"  --> Downloading & Aligning: {t_b}")
        faces_b, faces_b_224 = download_and_align_person(t_b, dir_b, dir_b_224, aligner, max_faces=target_pairs_per_person)

        if len(faces_a) >= 2 and len(faces_b) >= 2:
            dataset_catalog[fam_id] = {
                "twin_A_name": t_a,
                "twin_B_name": t_b,
                "twin_A_faces": faces_a,
                "twin_B_faces": faces_b,
                "twin_A_faces_224": faces_a_224,
                "twin_B_faces_224": faces_b_224,
            }
            print(f"  [SUCCESS] {fam_id}: {len(faces_a)} photos for {t_a}, {len(faces_b)} photos for {t_b}")
        else:
            print(f"  [!] Skipped {fam_id} (insufficient faces collected)")

    print(f"\n[+] Total Valid Twin Families Collected: {len(dataset_catalog)}")

    # ─────────────────────────────────────────────────────────────
    # GENERATE TRIO-VERIFICATION BENCHMARK PAIRS
    # ─────────────────────────────────────────────────────────────
    genuine_pairs = []
    twin_imposter_pairs = []
    general_imposter_pairs = []

    family_keys = list(dataset_catalog.keys())

    for fam_id in family_keys:
        fam = dataset_catalog[fam_id]
        a_faces = fam["twin_A_faces"]
        b_faces = fam["twin_B_faces"]
        a_224 = fam["twin_A_faces_224"]
        b_224 = fam["twin_B_faces_224"]

        # 1. Genuine Pairs (label=1, is_twin=0)
        # Twin A vs Twin A
        for i in range(len(a_faces)):
            for j in range(i + 1, len(a_faces)):
                genuine_pairs.append({
                    "image1": a_faces[i],
                    "image2": a_faces[j],
                    "image1_224": a_224[i],
                    "image2_224": a_224[j],
                    "family_id": fam_id,
                    "label": 1,
                    "is_twin": 0,
                    "group": "genuine",
                    "subject": fam["twin_A_name"]
                })
        # Twin B vs Twin B
        for i in range(len(b_faces)):
            for j in range(i + 1, len(b_faces)):
                genuine_pairs.append({
                    "image1": b_faces[i],
                    "image2": b_faces[j],
                    "image1_224": b_224[i],
                    "image2_224": b_224[j],
                    "family_id": fam_id,
                    "label": 1,
                    "is_twin": 0,
                    "group": "genuine",
                    "subject": fam["twin_B_name"]
                })

        # 2. Twin Imposter Pairs (label=0, is_twin=1) - Extreme Hard Negative
        # Twin A vs Twin B
        for idx_a, img_a in enumerate(a_faces):
            for idx_b, img_b in enumerate(b_faces):
                twin_imposter_pairs.append({
                    "image1": img_a,
                    "image2": img_b,
                    "image1_224": a_224[idx_a],
                    "image2_224": b_224[idx_b],
                    "family_id": fam_id,
                    "label": 0,
                    "is_twin": 1,
                    "group": "twin_imposter",
                    "pair_desc": f"{fam['twin_A_name']} vs {fam['twin_B_name']}"
                })

    # 3. General Imposter Pairs (label=0, is_twin=0) - Unrelated identities
    for i, fam_id1 in enumerate(family_keys):
        for j, fam_id2 in enumerate(family_keys):
            if i < j:
                f1 = dataset_catalog[fam_id1]
                f2 = dataset_catalog[fam_id2]
                general_imposter_pairs.append({
                    "image1": f1["twin_A_faces"][0],
                    "image2": f2["twin_A_faces"][0],
                    "image1_224": f1["twin_A_faces_224"][0],
                    "image2_224": f2["twin_A_faces_224"][0],
                    "family_id_1": fam_id1,
                    "family_id_2": fam_id2,
                    "label": 0,
                    "is_twin": 0,
                    "group": "general_imposter",
                    "pair_desc": f"{f1['twin_A_name']} vs {f2['twin_A_name']}"
                })

    all_pairs = genuine_pairs + twin_imposter_pairs + general_imposter_pairs

    benchmark_data = {
        "metadata": {
            "title": "Real Celebrity Identical Twins Trio-Verification Benchmark",
            "date_created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "num_families": len(family_keys),
            "num_genuine_pairs": len(genuine_pairs),
            "num_twin_imposter_pairs": len(twin_imposter_pairs),
            "num_general_imposter_pairs": len(general_imposter_pairs),
            "total_pairs": len(all_pairs)
        },
        "pairs": all_pairs
    }

    with open(PAIRS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=2)

    print("\n" + "=" * 70)
    print(" REAL TWINS BENCHMARK CREATION COMPLETE")
    print(f"  [+] Total Pairs:            {len(all_pairs)}")
    print(f"  [+] Genuine Pairs:          {len(genuine_pairs)}")
    print(f"  [+] Twin Imposter Pairs:    {len(twin_imposter_pairs)} (Extreme Hard Negative)")
    print(f"  [+] General Imposter Pairs: {len(general_imposter_pairs)}")
    print(f"  [+] Benchmark JSON Saved:   {PAIRS_JSON_PATH}")
    print("=" * 70)

    return benchmark_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Celebrity Twins Collector")
    parser.add_argument("--target-per-person", type=int, default=8, help="Target aligned faces per person (6-10 recommended)")
    args = parser.parse_args()
    build_real_twins_dataset(target_pairs_per_person=args.target_per_person)
