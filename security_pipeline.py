"""
Two-Factor Biometric Security Pipeline (Anti-Spoofing Gatekeeper + Twin Disambiguation)
========================================================================================
Production-grade 2-Stage Security Pipeline:
  Stage 1: Anti-Spoofing & Deepfake Detection Gatekeeper
           - FFT Azimuthal Spectral Forensics (GAN & Diffusion artifacts)
           - Laplacian Gradient & Seam Forensics (FaceSwap & DeepFaceLab)
           - Deep Neural Forensic Classifier
           -> BLOCKS synthetic / AI-generated images before biometric matching!

  Stage 2: High-Precision Twin Verification & Epigenetic Disambiguation
           - 5-Point Affine Face Alignment (roll/yaw correction)
           - High-Resolution Multi-Crop Patch Zooming (Periocular, Nasolabial, Jawline)
           - MediaPipe 478 3D Face Mesh Craniofacial Asymmetry Engine
           - MultiCropZoomTwinNet / MobileViT Siamese Verification
           - Fusion & Twin Imposter Auditing
"""

import os
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from deepfake_detector import DeepfakeAndGenAIDetector
from face_alignment import FaceAligner
from face_mesh_asymmetry import FaceMeshAsymmetryAnalyzer
from model_architectures import (
    MultiCropZoomTwinNet,
    DualBranchTwinSiameseNet,
    ModularSiameseNetwork,
    get_eval_transforms
)


class TwoFactorBiometricPipeline:
    """
    Two-Factor Biometric Security Pipeline combining forensic anti-spoofing
    with deep identical-twin disambiguation.
    """
    def __init__(self,
                 verification_model=None,
                 deepfake_detector=None,
                 fake_threshold=0.50,
                 verif_threshold=0.62,
                 device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fake_threshold = fake_threshold
        self.verif_threshold = verif_threshold

        # Stage 1: Anti-Spoofing & Deepfake Gatekeeper
        if deepfake_detector is not None:
            self.detector = deepfake_detector
        else:
            self.detector = DeepfakeAndGenAIDetector(device=self.device)

        # Preprocessing: Face Alignment & High-Res Zoom Cropping
        self.aligner = FaceAligner(device=self.device)

        # 3D Mesh Asymmetry Analyzer
        self.mesh_analyzer = FaceMeshAsymmetryAnalyzer()

        # Stage 2: Verification Backbone
        if verification_model is not None:
            self.model = verification_model
        else:
            self.model = MultiCropZoomTwinNet(backbone_name="mobilevit", embedding_dim=128)
        self.model.to(self.device)
        self.model.eval()

        self.transform_112 = get_eval_transforms(img_size=112)

    def _prepare_image(self, img_input):
        """Converts file path or PIL image to PIL.Image"""
        if isinstance(img_input, str):
            if not os.path.exists(img_input):
                raise FileNotFoundError(f"Image not found at {img_input}")
            return Image.open(img_input).convert("RGB")
        elif isinstance(img_input, Image.Image):
            return img_input.convert("RGB")
        elif isinstance(img_input, np.ndarray):
            return Image.fromarray(img_input).convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(img_input)}")

    def verify_pair(self, img1_input, img2_input,
                    strict_twin_check=True,
                    operational_preset="balanced"):
        """
        Executes the full Two-Factor Biometric Pipeline on candidate pair (img1, img2).

        Args:
            img1_input: probe / reference image (filepath, PIL Image, or numpy array)
            img2_input: test / claimed identity image
            strict_twin_check: whether to compute 3D asymmetry twin discrimination
            operational_preset: 'strict' (FAR 0.01%), 'balanced' (EER), 'convenience' (FAR 1%)

        Returns:
            dict containing comprehensive multi-stage biometric audit results.
        """
        start_time = time.time()
        img1 = self._prepare_image(img1_input)
        img2 = self._prepare_image(img2_input)

        # ─────────────────────────────────────────────────────────────
        # STAGE 1: ANTI-SPOOFING & DEEPFAKE DETECTION GATEKEEPER
        # ─────────────────────────────────────────────────────────────
        forensic_probe = self.detector.detect_image(img1, threshold=self.fake_threshold)
        forensic_test = self.detector.detect_image(img2, threshold=self.fake_threshold)

        stage1_passed = forensic_probe["is_real"] and forensic_test["is_real"]

        if not stage1_passed:
            blocked_reasons = []
            if not forensic_probe["is_real"]:
                blocked_reasons.append(
                    f"Probe face flagged as synthetic/manipulated (fake probability: {forensic_probe['fake_probability']:.1%})"
                )
            if not forensic_test["is_real"]:
                blocked_reasons.append(
                    f"Test face flagged as synthetic/manipulated (fake probability: {forensic_test['fake_probability']:.1%})"
                )

            return {
                "decision": "BLOCKED_BY_LIVENESS_GATE",
                "authenticated": False,
                "stage1_passed": False,
                "stage2_passed": False,
                "rejection_category": "BIOMETRIC_PRESENTATION_ATTACK_DETECTED",
                "rejection_reason": "; ".join(blocked_reasons),
                "forensic_audit": {
                    "probe": forensic_probe,
                    "test": forensic_test,
                },
                "latency_ms": round((time.time() - start_time) * 1000, 2)
            }

        # ─────────────────────────────────────────────────────────────
        # STAGE 2: FACE ALIGNMENT & CANONICAL NORMALIZATION
        # ─────────────────────────────────────────────────────────────
        aligned1_112, _ = self.aligner.align_face(img1, target_size=112)
        aligned2_112, _ = self.aligner.align_face(img2, target_size=112)

        aligned1_224, _ = self.aligner.align_face(img1, target_size=224)
        aligned2_224, _ = self.aligner.align_face(img2, target_size=224)

        # Extract 3 High-Resolution Patch Zoom Regions (Periocular, Nasolabial, Jawline)
        patches1_dict = self.aligner.extract_highres_patches(aligned1_224, patch_size=112)
        patches2_dict = self.aligner.extract_highres_patches(aligned2_224, patch_size=112)

        # Convert to tensors
        t_img1 = self.transform_112(aligned1_112).unsqueeze(0).to(self.device)
        t_img2 = self.transform_112(aligned2_112).unsqueeze(0).to(self.device)

        t_p1 = [
            self.transform_112(patches1_dict["periocular"]).unsqueeze(0).to(self.device),
            self.transform_112(patches1_dict["nasolabial"]).unsqueeze(0).to(self.device),
            self.transform_112(patches1_dict["jawline"]).unsqueeze(0).to(self.device),
        ]
        t_p2 = [
            self.transform_112(patches2_dict["periocular"]).unsqueeze(0).to(self.device),
            self.transform_112(patches2_dict["nasolabial"]).unsqueeze(0).to(self.device),
            self.transform_112(patches2_dict["jawline"]).unsqueeze(0).to(self.device),
        ]

        # ─────────────────────────────────────────────────────────────
        # STAGE 2: DEEP MULTI-CROP SIAMESE VERIFICATION
        # ─────────────────────────────────────────────────────────────
        with torch.no_grad():
            if isinstance(self.model, MultiCropZoomTwinNet):
                emb1, emb2 = self.model(t_img1, t_img2, patches1=t_p1, patches2=t_p2)
            else:
                emb1, emb2 = self.model(t_img1, t_img2)
            deep_cosine_sim = float(F.cosine_similarity(emb1, emb2).item())

        # ─────────────────────────────────────────────────────────────
        # STAGE 2: 3D FACE MESH & CRANIOFACIAL ASYMMETRY ANALYSIS
        # ─────────────────────────────────────────────────────────────
        asym_report = {"available": False, "twin_asymmetry_discrepancy_score": 0.0}
        if strict_twin_check:
            try:
                asym_report = self.mesh_analyzer.compare_twin_asymmetry(aligned1_224, aligned2_224)
            except Exception as e:
                asym_report = {"available": False, "error": str(e), "twin_asymmetry_discrepancy_score": 0.0}

        # ─────────────────────────────────────────────────────────────
        # BIOMETRIC FUSION & TWIN DISAMBIGUATION LOGIC
        # ─────────────────────────────────────────────────────────────
        asym_discrepancy = asym_report.get("twin_asymmetry_discrepancy_score", 0.0)

        # Threshold presets
        thresholds = {
            "strict": 0.72,       # High security (banking / border control)
            "balanced": 0.62,     # Standard EER operating point
            "convenience": 0.52   # Low friction (device unlock)
        }
        active_thresh = thresholds.get(operational_preset, self.verif_threshold)

        # Twin Imposter Risk Detection:
        # If deep cosine similarity is very high (> 0.60), but 3D facial asymmetry diverges significantly (> 0.35),
        # this indicates phenotypic identical twins with epigenetic asymmetry divergence!
        is_twin_suspect = (deep_cosine_sim >= 0.58) and (asym_discrepancy >= 0.35)

        # Fused biometric score taking epigenetic asymmetry into account
        fused_score = deep_cosine_sim * (1.0 - 0.25 * asym_discrepancy)
        authenticated = (deep_cosine_sim >= active_thresh) and (not is_twin_suspect)

        if authenticated:
            decision = "VERIFIED_AUTHENTIC_USER"
            rejection_reason = None
        elif is_twin_suspect:
            decision = "REJECTED_TWIN_IMPOSTER_DETECTED"
            rejection_reason = (
                f"Identical twin spoofing alert: Macro facial similarity is high ({deep_cosine_sim:.2f}), "
                f"but 3D craniofacial asymmetry diverges ({asym_discrepancy:.2f})."
            )
        else:
            decision = "REJECTED_DIFFERENT_IDENTITY"
            rejection_reason = f"Face similarity ({deep_cosine_sim:.2f}) below required threshold ({active_thresh:.2f})."

        return {
            "decision": decision,
            "authenticated": authenticated,
            "stage1_passed": True,
            "stage2_passed": authenticated,
            "deep_cosine_similarity": round(deep_cosine_sim, 4),
            "fused_biometric_score": round(fused_score, 4),
            "threshold_used": active_thresh,
            "twin_imposter_alert": is_twin_suspect,
            "rejection_reason": rejection_reason,
            "stage1_anti_spoofing": {
                "probe_fake_prob": forensic_probe["fake_probability"],
                "test_fake_prob": forensic_test["fake_probability"],
                "probe_fft_decay": forensic_probe["diagnostics"]["fft_decay_slope"],
                "test_fft_decay": forensic_test["diagnostics"]["fft_decay_slope"],
            },
            "stage2_epigenetics": {
                "asymmetry_available": asym_report.get("available", False),
                "asymmetry_discrepancy": asym_discrepancy,
                "asymmetry_euclidean_dist": asym_report.get("asymmetry_euclidean_dist", 0.0),
                "asymmetry_cosine_sim": asym_report.get("asymmetry_cosine_sim", 1.0)
            },
            "latency_ms": round((time.time() - start_time) * 1000, 2)
        }
