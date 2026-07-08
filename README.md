# 👥 Twin Face Recognition

A **Siamese Neural Network** for face verification — determining whether two face images belong to the same person. Built with **PyTorch** and **MobileNetV3-Small** backbone, trained on the **LFW** (Labeled Faces in the Wild) dataset.

<p align="center">
  <img src="training_report/training_report.png" alt="Training Report" width="700"/>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
  - [Dataset Quality Check](#1-dataset-quality-check)
  - [Model Training](#2-model-training)
- [Datasets](#datasets)
- [License](#license)

---

## Overview

This project implements a **face verification** system using a Siamese Network architecture. The model learns to generate 128-dimensional face embeddings and uses **Contrastive Loss** to pull embeddings of the same person closer together while pushing different people apart.

### Key Features

- 🔍 **Face Verification** — Determine if two face images are the same person
- 🧹 **Data Quality Pipeline** — Automated QC tool to detect blurry, dark, corrupt, and duplicate images
- 📊 **Comprehensive Reporting** — Training curves, ROC analysis, distance distributions, and sample predictions
- ⚡ **Lightweight Model** — MobileNetV3-Small backbone for efficient inference

---

## Architecture

```
┌──────────────┐    ┌──────────────┐
│   Image A    │    │   Image B    │
└──────┬───────┘    └──────┬───────┘
       │                   │
       ▼                   ▼
┌──────────────────────────────────┐
│     Shared MobileNetV3-Small     │  ← Pretrained backbone (weight sharing)
│          (Features)              │
└──────────────┬───────────────────┘
               │
       ┌───────┴───────┐
       ▼               ▼
  ┌─────────┐     ┌─────────┐
  │ AvgPool │     │ AvgPool │
  └────┬────┘     └────┬────┘
       │               │
       ▼               ▼
  ┌─────────┐     ┌─────────┐
  │FC → BN  │     │FC → BN  │
  │ReLU →   │     │ReLU →   │
  │Dropout  │     │Dropout  │
  │→ FC     │     │→ FC     │
  └────┬────┘     └────┬────┘
       │               │
       ▼               ▼
  ┌─────────┐     ┌─────────┐
  │L2 Norm  │     │L2 Norm  │    → 128-dim embeddings
  └────┬────┘     └────┬────┘
       │               │
       └───────┬───────┘
               ▼
     ┌───────────────────┐
     │ Euclidean Distance │
     └─────────┬─────────┘
               ▼
     ┌───────────────────┐
     │ Same / Different   │    ← threshold = 0.53
     └───────────────────┘
```

**Loss Function:** Contrastive Loss with margin = 1.0

```
L = y · d² + (1 − y) · max(0, margin − d)²
```

Where `y = 1` for same-person pairs and `y = 0` for different-person pairs.

---

## Project Structure

```
Twin-Face/
├── train_twin_model.py      # Siamese network training pipeline
├── face_dataset_qc.py       # Dataset quality check & cleaning tool
├── models/
│   └── model_metadata.json  # Model performance metadata
├── training_report/
│   ├── training_report.png  # Loss/accuracy curves, ROC, distance distribution
│   └── sample_predictions.png
├── qc_report/
│   ├── qc_report.png        # Quality check visualization
│   └── qc_summary.json      # QC results summary
├── .gitignore
└── README.md
```

> **Note:** Datasets (`datasets/`), model weights (`*.pth`), and Kaggle credentials (`kaggle.json`) are excluded from this repository due to size. See the [Datasets](#datasets) section for download instructions.

---

## Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **99.28%** |
| **ROC-AUC** | **0.9990** |
| **Best Threshold** | 0.53 |
| **Embedding Dimension** | 128 |
| **Training Pairs** | 375,262 |
| **Validation Pairs** | 46,907 |
| **Test Pairs** | 46,909 |
| **Training Time** | ~989 minutes (20 epochs) |

### Training Report

<p align="center">
  <img src="training_report/training_report.png" alt="Training Report" width="700"/>
</p>

### Sample Predictions

<p align="center">
  <img src="training_report/sample_predictions.png" alt="Sample Predictions" width="500"/>
</p>

### Dataset Quality Check

<p align="center">
  <img src="qc_report/qc_report.png" alt="QC Report" width="700"/>
</p>

| Dataset | Samples | Clean % | Blurry | Duplicate | Dark |
|---------|---------|---------|--------|-----------|------|
| CelebA  | 500     | 99.6%   | 2      | 0         | 0    |
| LFW     | 500     | 98.2%   | 9      | 0         | 0    |
| UTKFace | 500     | 35.4%   | 323    | 0         | 0    |
| FER2013 | 500     | 99.0%   | 0      | 4         | 1    |

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)

### Install Dependencies

```bash
pip install torch torchvision tqdm matplotlib numpy pillow scikit-learn
pip install opencv-python pandas seaborn  # for QC tool
```

---

## Usage

### 1. Dataset Quality Check

Run the quality check pipeline to scan, clean, and verify your face datasets:

```bash
python face_dataset_qc.py
```

This tool performs 3 phases:
1. **QC Before Clean** — Sample and assess image quality (blur, brightness, duplicates, corruption)
2. **Cleaning** — Move problematic images to a `quarantine/` folder
3. **QC After Clean** — Re-scan to verify cleanup results

### 2. Model Training

Train the Siamese Network on the cleaned LFW dataset:

```bash
python train_twin_model.py
```

The training script will:
1. Build an identity map from LFW
2. Generate positive/negative face pairs
3. Train the Siamese Network for 20 epochs
4. Evaluate on the test set
5. Generate training reports and sample predictions
6. Save the best model to `models/`

### Configuration

Key hyperparameters can be adjusted at the top of `train_twin_model.py`:

```python
IMG_SIZE = 112
EMBEDDING_DIM = 128
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
MARGIN = 1.0
```

---

## Datasets

This project uses the following face datasets (not included in the repository):

| Dataset | Description | Source |
|---------|-------------|--------|
| **LFW** | Labeled Faces in the Wild — used for training | [Download](http://vis-www.cs.umass.edu/lfw/) |
| **CelebA** | Large-scale celebrity face attributes | [Download](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) |
| **UTKFace** | Diverse age/gender/ethnicity faces | [Download](https://susanqq.github.io/UTKFace/) |
| **FER2013** | Facial expression recognition | [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) |
| **FFHQ** | High-quality face images | [GitHub](https://github.com/NVlabs/ffhq-dataset) |

Place downloaded datasets in the `datasets/` directory following this structure:

```
datasets/
├── CelebA/
│   └── img_align_celeba/
├── LFW/
│   └── lfw-deepfunneled/
│       └── lfw-deepfunneled/
├── UTKFace/
│   └── UTKFace/
├── FER2013/
│   └── train/
└── FFHQ/
```

---

## License

This project is for educational and research purposes.
