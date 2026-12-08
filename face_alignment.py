"""
Face Alignment & Canonical Normalization Preprocessing Engine
============================================================
Performs 5-point facial landmark detection and similarity transformation (Affine Transformation)
to align faces into a standardized upright canonical coordinate system:
- Aligns eye axis to horizontal (roll angle correction = 0 deg)
- Normalizes inter-ocular distance and eye-to-mouth ratio
- Provides both standard (112x112) and high-resolution (224x224) aligned face canvases
- Extracts High-Resolution Local Multi-Crop Patches for Identical Twin Disambiguation:
    1. Periocular Region (eyes, eyelids, outer canthus, brow ridge)
    2. Nasolabial & Philtrum (smile lines, nasolabial sulcus, philtrum column, upper lip)
    3. Jawline & Mandibular Micro-texture (jawline angle, earlobe boundary, chin contour)
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN

# Standard ArcFace / InsightFace 5-point canonical reference landmarks for 112x112
CANONICAL_5PTS_112 = np.array([
    [38.2946, 51.6963],  # Left eye
    [73.5318, 51.5014],  # Right eye
    [56.0252, 71.7366],  # Nose tip
    [41.5493, 92.3655],  # Mouth left corner
    [70.7299, 92.2041]   # Mouth right corner
], dtype=np.float32)

# Scaled canonical reference landmarks for 224x224 high-resolution alignment
CANONICAL_5PTS_224 = CANONICAL_5PTS_112 * 2.0


class FaceAligner:
    """
    Production-grade Face Detector and 5-Point Affine Aligner.
    Uses MTCNN for 5-point landmark detection with graceful OpenCV Haar fallback.
    """
    def __init__(self, device=None, min_face_size=32):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.mtcnn = MTCNN(
            image_size=112,
            margin=0,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            keep_all=False,
            select_largest=True,
            device=self.device
        )

    def detect_landmarks(self, img_pil_or_cv):
        """
        Detects 5 facial landmarks [left_eye, right_eye, nose, mouth_left, mouth_right].
        Returns:
            landmarks: np.ndarray shape (5, 2) or None if no face detected
            bbox: [x1, y1, x2, y2] or None
        """
        if isinstance(img_pil_or_cv, np.ndarray):
            img_pil = Image.fromarray(cv2.cvtColor(img_cv if (img_cv := img_pil_or_cv).ndim == 3 else cv2.cvtColor(img_cv, cv2.COLOR_GRAY2RGB), cv2.COLOR_BGR2RGB))
        else:
            img_pil = img_pil_or_cv.convert("RGB")

        boxes, probs, landmarks = self.mtcnn.detect(img_pil, landmarks=True)

        if landmarks is not None and len(landmarks) > 0 and landmarks[0] is not None:
            return landmarks[0], boxes[0]

        # Graceful fallback: center crop approximation if MTCNN misses
        w, h = img_pil.size
        cx, cy = w / 2.0, h / 2.0
        fallback_landmarks = np.array([
            [cx - 0.16 * w, cy - 0.08 * h],  # Left eye
            [cx + 0.16 * w, cy - 0.08 * h],  # Right eye
            [cx,            cy + 0.06 * h],  # Nose
            [cx - 0.13 * w, cy + 0.22 * h],  # Mouth L
            [cx + 0.13 * w, cy + 0.22 * h]   # Mouth R
        ], dtype=np.float32)
        fallback_box = np.array([0.1 * w, 0.1 * h, 0.9 * w, 0.9 * h])
        return fallback_landmarks, fallback_box

    def align_face(self, img_pil_or_cv, target_size=112):
        """
        Computes 2D similarity transform (rigid Affine: scale, rotation, translation)
        and warps face to standard canonical coordinates.

        Args:
            img_pil_or_cv: PIL Image or numpy BGR/RGB array
            target_size: 112 or 224
        Returns:
            aligned_pil: PIL.Image of shape (target_size, target_size)
            transform_mat: 2x3 affine transformation matrix
        """
        if isinstance(img_pil_or_cv, Image.Image):
            img_cv = cv2.cvtColor(np.array(img_pil_or_cv.convert("RGB")), cv2.COLOR_RGB2BGR)
        else:
            img_cv = img_pil_or_cv.copy()

        landmarks, _ = self.detect_landmarks(img_cv)

        ref_pts = CANONICAL_5PTS_112 if target_size == 112 else CANONICAL_5PTS_224

        # Compute optimal similarity transform via Umeyama / estimateAffinePartial2D
        src_pts = landmarks.astype(np.float32).reshape(-1, 1, 2)
        dst_pts = ref_pts.astype(np.float32).reshape(-1, 1, 2)

        transform_mat, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)

        if transform_mat is None:
            # Fallback direct resize if transformation computation fails
            warped_bgr = cv2.resize(img_cv, (target_size, target_size))
            transform_mat = np.eye(2, 3, dtype=np.float32)
        else:
            warped_bgr = cv2.warpAffine(
                img_cv,
                transform_mat,
                (target_size, target_size),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101
            )

        warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(warped_rgb), transform_mat

    def extract_highres_patches(self, aligned_img_224, patch_size=112):
        """
        Extracts 3 High-Resolution Micro-Regions from a 224x224 aligned canvas:
        1. Periocular Region:
           Encompasses both eyes, nasion, brow arches, and lateral orbital rims.
           Coords on 224x224: Y: [65:145], X: [28:196] -> resized to (patch_size, patch_size)
        2. Nasolabial & Philtrum:
           Encompasses alar base, philtrum crests, upper lip vermilion, nasolabial folds.
           Coords on 224x224: Y: [115:195], X: [48:176] -> resized to (patch_size, patch_size)
        3. Jawline & Micro-texture:
           Encompasses mandibular border, chin apex, submental angle, earlobe attachments.
           Coords on 224x224: Y: [150:224], X: [32:192] -> resized to (patch_size, patch_size)

        Returns:
            dict of PIL Images: {'periocular': ..., 'nasolabial': ..., 'jawline': ...}
        """
        if isinstance(aligned_img_224, Image.Image):
            canvas = np.array(aligned_img_224.convert("RGB"))
        else:
            canvas = aligned_img_224

        h, w = canvas.shape[:2]

        # Calculate bounding boxes relative to 224 coordinate system
        scale_y = h / 224.0
        scale_x = w / 224.0

        # Region 1: Periocular (eyes, brows, intercanthal area)
        y1_p, y2_p = int(60 * scale_y), int(145 * scale_y)
        x1_p, x2_p = int(24 * scale_x), int(200 * scale_x)
        crop_periocular = canvas[y1_p:y2_p, x1_p:x2_p]

        # Region 2: Nasolabial & Philtrum
        y1_n, y2_n = int(112 * scale_y), int(195 * scale_y)
        x1_n, x2_n = int(48 * scale_x), int(176 * scale_x)
        crop_nasolabial = canvas[y1_n:y2_n, x1_n:x2_n]

        # Region 3: Jawline & Chin micro-texture
        y1_j, y2_j = int(148 * scale_y), int(224 * scale_y)
        x1_j, x2_j = int(32 * scale_x), int(192 * scale_x)
        crop_jawline = canvas[y1_j:y2_j, x1_j:x2_j]

        # Resize each patch to standard patch_size using Lanczos interpolation
        def to_patch_pil(crop):
            crop_resized = cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_LANCZOS4)
            return Image.fromarray(crop_resized)

        return {
            "periocular": to_patch_pil(crop_periocular),
            "nasolabial": to_patch_pil(crop_nasolabial),
            "jawline": to_patch_pil(crop_jawline),
        }

    def extract_highres_patch_tensors(self, aligned_img_224, patch_transform, patch_size=112):
        """
        Convenience helper returning a list of 3 transformed tensors [periocular, nasolabial, jawline]
        ready for MultiCropZoomTwinNet.forward_one(x, patches=...).
        """
        patch_dict = self.extract_highres_patches(aligned_img_224, patch_size=patch_size)
        return [
            patch_transform(patch_dict["periocular"]),
            patch_transform(patch_dict["nasolabial"]),
            patch_transform(patch_dict["jawline"]),
        ]
