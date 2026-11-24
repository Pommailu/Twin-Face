"""
3D Face Mesh & Bilateral Depth Asymmetry Engine (Twin Disambiguation)
=====================================================================
Leverages MediaPipe 3D Face Mesh (478 Dense 3D Spatial Landmarks) to extract
fine-grained craniofacial bilateral asymmetry signatures.

Biological Rationale:
---------------------
Monozygotic (identical) twins share identical genetic sequences and cranial macro-geometry,
making standard 2D holistic CNN representations struggle to separate them.
However, epigenetic development in utero and post-natal developmental biomechanics
yield subtle bilateral asymmetries (including mirror-image twin divergence):
- Left-Right orbital depth disparities (z-axis depth asymmetry)
- Mandibular ramus angle asymmetry
- Alar-nasolabial groove divergence
- Modiolus (mouth corner) elevation disparity

This module converts 478 3D landmarks into a normalized Craniofacial Asymmetry Signature,
providing a high-precision epigenetic discriminator between identical twins.
"""

import os
import urllib.request
import numpy as np
import cv2
from PIL import Image

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# Canonical Bilateral Landmark Correspondence Table (Left Index, Right Index, Feature Name)
# Derived from canonical MediaPipe 468/478 face topology
BILATERAL_SYMMETRIC_PAIRS = [
    # Periocular & Orbital Region
    (33, 263, "eye_outer_canthus"),
    (133, 362, "eye_inner_canthus"),
    (159, 386, "eyelid_superior"),
    (145, 374, "eyelid_inferior"),
    (70, 300, "eyebrow_lateral"),
    (105, 334, "eyebrow_peak"),
    (107, 336, "eyebrow_medial"),

    # Midface & Zygomatic Region
    (234, 454, "zygomatic_lateral"),
    (116, 345, "zygomatic_prominence"),
    (123, 352, "infraorbital_rim"),
    (50, 280, "anterior_cheek"),

    # Nasal & Nasolabial Region
    (98, 327, "alar_base"),
    (129, 358, "nasolabial_upper"),
    (205, 425, "nasolabial_fold_apex"),
    (214, 434, "nasolabial_crease_lower"),

    # Perioral Region
    (61, 291, "modiolus_mouth_corner"),
    (37, 267, "philtrum_lateral_ridge"),
    (84, 314, "lower_lip_lateral"),

    # Mandibular & Lower Jawline Region
    (172, 397, "mandibular_ramus"),
    (136, 365, "jawline_gonion"),
    (149, 378, "mandibular_border"),
    (176, 400, "parasymphysis_chin"),
]

# Mid-sagittal reference landmarks (Centroid axis of human face)
# 4 = Pronasale (nose tip), 168 = Glabella, 2 = Subnasale, 152 = Menton (chin tip)
MID_SAGITTAL_INDICES = [4, 168, 2, 152]


class FaceMeshAsymmetryAnalyzer:
    """
    Computes 3D Craniofacial Asymmetry vectors from dense 478 MediaPipe landmarks.
    """
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(os.path.expanduser("~"), ".cache", "mediapipe", "face_landmarker.task")

        if not os.path.exists(model_path):
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            print(f"[*] Downloading MediaPipe Face Landmarker model to {model_path}...")
            urllib.request.urlretrieve(url, model_path)

        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def extract_3d_landmarks(self, img_pil_or_cv):
        """
        Extracts 478 3D normalized landmarks (x, y, z).
        Returns:
            np.ndarray of shape (478, 3) or None
        """
        if isinstance(img_pil_or_cv, Image.Image):
            rgb_arr = np.array(img_pil_or_cv.convert("RGB"))
        else:
            if img_pil_or_cv.ndim == 3 and img_pil_or_cv.shape[2] == 3:
                rgb_arr = cv2.cvtColor(img_pil_or_cv, cv2.COLOR_BGR2RGB)
            else:
                rgb_arr = cv2.cvtColor(img_pil_or_cv, cv2.COLOR_GRAY2RGB)

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_arr)
        result = self.landmarker.detect(mp_img)

        if not result.face_landmarks or len(result.face_landmarks) == 0:
            return None

        coords = np.array([[lm.x, lm.y, lm.z] for lm in result.face_landmarks[0]], dtype=np.float32)
        return coords

    def compute_asymmetry_signature(self, img_pil_or_cv):
        """
        Calculates normalized craniofacial bilateral asymmetry signature:
        - Establishes mid-sagittal facial coordinate frame
        - Computes differential metrics for each bilateral pair:
            * delta_x (horizontal lateral distance asymmetry: |x_L - x_mid| - |x_R - x_mid|)
            * delta_y (vertical elevation asymmetry: y_L - y_R)
            * delta_z (depth asymmetry: z_L - z_R)
            * 3D Euclidean magnitude disparity: ||p_L - p_mid|| - ||p_R - p_mid||
        Returns:
            dict containing:
                'asymmetry_vector': np.ndarray shape (N_pairs * 4,)
                'mean_depth_asymmetry': float
                'mean_lateral_asymmetry': float
                'overall_asymmetry_index': float
                'landmarks_3d': np.ndarray (478, 3)
        """
        pts = self.extract_3d_landmarks(img_pil_or_cv)
        if pts is None:
            # Fallback zero vector if face mesh fails
            vec_len = len(BILATERAL_SYMMETRIC_PAIRS) * 4
            return {
                "asymmetry_vector": np.zeros(vec_len, dtype=np.float32),
                "mean_depth_asymmetry": 0.0,
                "mean_lateral_asymmetry": 0.0,
                "overall_asymmetry_index": 0.0,
                "landmarks_3d": None,
                "success": False
            }

        # Mid-sagittal plane center points
        mid_pts = pts[MID_SAGITTAL_INDICES]
        mid_x = np.mean(mid_pts[:, 0])
        mid_y = np.mean(mid_pts[:, 1])
        mid_z = np.mean(mid_pts[:, 2])

        # Cranial normalization scale factor: Inter-pupillary distance or Eye-to-chin distance
        eye_dist = np.linalg.norm(pts[33] - pts[263]) + 1e-6

        diff_features = []
        depth_diffs = []
        lat_diffs = []

        for left_idx, right_idx, name in BILATERAL_SYMMETRIC_PAIRS:
            p_L = pts[left_idx]
            p_R = pts[right_idx]

            # 1. Lateral distance to mid-sagittal axis
            dist_L_x = abs(p_L[0] - mid_x)
            dist_R_x = abs(p_R[0] - mid_x)
            delta_x = (dist_L_x - dist_R_x) / eye_dist

            # 2. Vertical height asymmetry
            delta_y = (p_L[1] - p_R[1]) / eye_dist

            # 3. 3D Depth asymmetry (critical for mirror-twin discrepancy)
            delta_z = (p_L[2] - p_R[2]) / eye_dist

            # 4. 3D Radial distance asymmetry from facial centroid
            rad_L = np.linalg.norm(p_L - np.array([mid_x, mid_y, mid_z]))
            rad_R = np.linalg.norm(p_R - np.array([mid_x, mid_y, mid_z]))
            delta_rad = (rad_L - rad_R) / eye_dist

            diff_features.extend([delta_x, delta_y, delta_z, delta_rad])
            depth_diffs.append(abs(delta_z))
            lat_diffs.append(abs(delta_x))

        asym_vec = np.array(diff_features, dtype=np.float32)
        mean_depth = float(np.mean(depth_diffs))
        mean_lat = float(np.mean(lat_diffs))
        overall_idx = float(np.linalg.norm(asym_vec))

        return {
            "asymmetry_vector": asym_vec,
            "mean_depth_asymmetry": round(mean_depth, 4),
            "mean_lateral_asymmetry": round(mean_lat, 4),
            "overall_asymmetry_index": round(overall_idx, 4),
            "landmarks_3d": pts,
            "success": True
        }

    def compare_twin_asymmetry(self, img1, img2):
        """
        Calculates the Asymmetry Divergence between two candidate faces.
        For Genuine pairs (same person): Asymmetry signature is consistent (divergence is small).
        For Twin pairs: Epigenetic asymmetry divergence produces a measurable Euclidean & cosine distance.

        Returns:
            dict containing:
                'asymmetry_euclidean_distance': float
                'asymmetry_cosine_similarity': float
                'twin_asymmetry_discrepancy_score': float (0 = identical asymmetry, 1 = discordant)
        """
        sig1 = self.compute_asymmetry_signature(img1)
        sig2 = self.compute_asymmetry_signature(img2)

        if not sig1["success"] or not sig2["success"]:
            return {
                "asymmetry_euclidean_dist": 0.0,
                "asymmetry_cosine_sim": 1.0,
                "twin_asymmetry_discrepancy_score": 0.0,
                "available": False
            }

        v1 = sig1["asymmetry_vector"]
        v2 = sig2["asymmetry_vector"]

        # Euclidean distance
        euc_dist = float(np.linalg.norm(v1 - v2))

        # Cosine similarity
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 > 1e-6 and norm2 > 1e-6:
            cos_sim = float(np.dot(v1, v2) / (norm1 * norm2))
        else:
            cos_sim = 1.0

        # Discrepancy score (0 to 1 scale)
        discrepancy = float(np.clip(1.0 - (cos_sim + 1.0) / 2.0 + euc_dist * 0.5, 0.0, 1.0))

        return {
            "asymmetry_euclidean_dist": round(euc_dist, 4),
            "asymmetry_cosine_sim": round(cos_sim, 4),
            "twin_asymmetry_discrepancy_score": round(discrepancy, 4),
            "sig1_depth_asym": sig1["mean_depth_asymmetry"],
            "sig2_depth_asym": sig2["mean_depth_asymmetry"],
            "available": True
        }
