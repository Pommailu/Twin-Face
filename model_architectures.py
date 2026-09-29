"""
Modular Siamese Network Architectures & Loss Functions
=====================================================
Supports:
- Backbones: MobileNetV3-Small, ResNet18, EfficientNet-B0
- Loss functions: Cosine Margin Loss + OHNM, Contrastive Loss, Triplet Margin Loss, ArcFace-Style Loss
- Embedding dimensions: 64, 128, 256
- Grad-CAM hook integration
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image


def get_eval_transforms(img_size=112):
    """Standard evaluation image transform"""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_train_transforms(img_size=112, device_augment=True):
    """Training image transform with device augmentations"""
    transform_list = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(12),
    ]
    if device_augment:
        transform_list.extend([
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0))], p=0.4),
            transforms.RandomAdjustSharpness(sharpness_factor=0.3, p=0.3),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
        ])
    else:
        transform_list.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1))

    transform_list.extend([
        transforms.ToTensor(),
        transforms.RandomApply([
            transforms.Lambda(lambda t: (t + torch.randn_like(t) * 0.02).clamp(0, 1))
        ], p=0.3),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(transform_list)


class ModularSiameseNetwork(nn.Module):
    """
    Modular Siamese Network supporting MobileNetV3-Small, ResNet18, and EfficientNet-B0.
    Outputs L2-normalized face embeddings of configurable dimension.
    """

    def __init__(self, backbone_name="mobilenet_v3_small", embedding_dim=128, pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.embedding_dim = embedding_dim

        if self.backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_small(weights=weights)
            self.features = base.features
            in_features = 576
            self.pool = nn.AdaptiveAvgPool2d(1)

        elif self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4
            )
            in_features = 512
            self.pool = nn.AdaptiveAvgPool2d(1)

        elif self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            self.features = base.features
            in_features = 1280
            self.pool = nn.AdaptiveAvgPool2d(1)

        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        hidden_dim = 256
        self.embedding = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def get_target_conv_layer(self):
        """Returns the final convolutional layer for Grad-CAM"""
        if self.backbone_name in ["mobilenet_v3_small", "efficientnet_b0"]:
            return self.features[-1]
        elif self.backbone_name == "resnet18":
            return self.features[7][-1]  # layer4[-1]
        return None

    def extract_features(self, x):
        """Extract spatial feature map before pooling"""
        return self.features(x)

    def forward_one(self, x):
        """Extract L2-normalized embedding from a single face image"""
        feats = self.features(x)
        pooled = self.pool(feats)
        flattened = pooled.view(pooled.size(0), -1)
        emb = self.embedding(flattened)
        return F.normalize(emb, p=2, dim=1)


    def forward(self, img1, img2):
        """Forward pass for pair"""
        emb1 = self.forward_one(img1)
        emb2 = self.forward_one(img2)
        return emb1, emb2


# ─────────────────────────────────────────────
# CBAM: CONVOLUTIONAL BLOCK ATTENTION MODULE
# ─────────────────────────────────────────────
class ChannelAttention(nn.Module):
    """CBAM Channel Attention Sub-module"""
    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        reduced_channels = max(8, in_channels // reduction_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels, bias=False)
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)
        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)
        scale = torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention Sub-module (focuses on landmarks like eyes, nose, mouth)"""
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class CBAMBlock(nn.Module):
    """CBAM combining Channel Attention and Spatial Landmark Attention"""
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


# ─────────────────────────────────────────────
# DUAL-BRANCH REGION-AWARE SIAMESE NETWORK (DRA-Siamese)
# ─────────────────────────────────────────────
class DualBranchTwinSiameseNet(nn.Module):
    """
    Dual-Branch Region-Aware Attention Siamese Network (DRA-Siamese).
    Designed specifically for Identical Twin Face Disambiguation.

    Branches:
      - Branch 1 (Global Stream): Captures holistic facial geometry (macro structure)
      - Branch 2 (Micro-Region Stream): CBAM spatial & channel attention isolates
        fine-grained phenotypic discrepancies (periocular, nasal bridge, nasolabial folds)
      - Adaptive Fusion: Fuses global and micro-region representations into a 128-d embedding
    """
    def __init__(self, backbone_name="mobilenet_v3_small", embedding_dim=128, pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.embedding_dim = embedding_dim

        if self.backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_small(weights=weights)
            self.features = base.features
            feat_channels = 576
        elif self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4
            )
            feat_channels = 512
        elif self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            self.features = base.features
            feat_channels = 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Micro-Region Attention Branch
        self.micro_attention = CBAMBlock(feat_channels)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.region_pool = nn.AdaptiveAvgPool2d(1)

        # Fusion & Projection Layer (Global + Regional features)
        combined_dim = feat_channels * 2
        hidden_dim = 256
        self.fusion_projection = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def get_target_conv_layer(self):
        """Returns target convolutional layer for Grad-CAM"""
        if self.backbone_name in ["mobilenet_v3_small", "efficientnet_b0"]:
            return self.features[-1]
        elif self.backbone_name == "resnet18":
            return self.features[7][-1]
        return None

    def forward_one(self, x):
        """Forward single image through dual-branch architecture"""
        feat_map = self.features(x)

        # Branch 1: Global Macro Stream
        global_feat = self.global_pool(feat_map).view(feat_map.size(0), -1)

        # Branch 2: Micro-Region Attention Stream
        attended_map = self.micro_attention(feat_map)
        region_feat = self.region_pool(attended_map).view(feat_map.size(0), -1)

        # Joint Fusion
        combined = torch.cat([global_feat, region_feat], dim=1)
        emb = self.fusion_projection(combined)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, img1, img2):
        """Forward pass for pair"""
        emb1 = self.forward_one(img1)
        emb2 = self.forward_one(img2)
        return emb1, emb2


# ─────────────────────────────────────────────
# LOSS FUNCTIONS FOR ABLATION & TRAINING
# ─────────────────────────────────────────────
class TwinMarginLoss(nn.Module):
    """
    Twin-Specific Hard Negative Mining (THNM) Margin Loss.

    - Positive pair (label=1): Enforces high cosine similarity -> (1 - sim)^2
    - General Negative pair (label=0, is_twin=0): Enforces similarity < margin_std
    - Twin Imposter pair (label=0, is_twin=1): Extreme hard negative! Enforces
      a stricter margin (margin_twin > margin_std) with amplified penalty weight
      to force the latent space to pry identical twin embeddings apart.
    """
    def __init__(self, margin_std=0.30, margin_twin=0.55, twin_weight=2.5, hard_neg_weight=1.5):
        super().__init__()
        self.margin_std = margin_std
        self.margin_twin = margin_twin
        self.twin_weight = twin_weight
        self.hard_neg_weight = hard_neg_weight

    def forward(self, emb1, emb2, labels, is_twin=None):
        cosine_sim = F.cosine_similarity(emb1, emb2)
        pos_loss = labels * (1.0 - cosine_sim).pow(2)

        if is_twin is None:
            # Fallback to standard margin loss
            neg_loss = (1.0 - labels) * F.relu(cosine_sim - self.margin_std).pow(2)
            hard_mask = (labels == 0) & (cosine_sim > self.margin_std)
            weights = torch.ones_like(labels)
            weights[hard_mask] *= self.hard_neg_weight
            return ((pos_loss + neg_loss) * weights).mean()

        # Twin-specific loss calculation
        is_twin = is_twin.float()
        is_general_neg = (1.0 - labels) * (1.0 - is_twin)
        is_twin_neg = (1.0 - labels) * is_twin

        # General negative loss with standard margin
        general_neg_loss = is_general_neg * F.relu(cosine_sim - self.margin_std).pow(2)

        # Twin negative loss with strict twin margin
        twin_neg_loss = is_twin_neg * F.relu(cosine_sim - self.margin_twin).pow(2) * self.twin_weight

        # Hard negative mining boost
        weights = torch.ones_like(labels)
        hard_neg_mask = (labels == 0) & (cosine_sim > self.margin_std)
        weights[hard_neg_mask] *= self.hard_neg_weight

        total_loss = (pos_loss + general_neg_loss + twin_neg_loss) * weights
        return total_loss.mean()


class CosineMarginContrastiveLoss(nn.Module):
    """
    Cosine Similarity-based Margin Loss with Online Hard Negative Mining (OHNM).
    - Positive pair (label=1): Maximizes similarity towards 1.0: (1 - sim)^2
    - Negative pair (label=0): Pushes similarity below margin: max(0, sim - margin)^2
    """
    def __init__(self, margin=0.3, hard_neg_weight=1.5):
        super().__init__()
        self.margin = margin
        self.hard_neg_weight = hard_neg_weight

    def forward(self, emb1, emb2, labels):
        cosine_sim = F.cosine_similarity(emb1, emb2)
        pos_loss = labels * (1.0 - cosine_sim).pow(2)
        neg_loss = (1.0 - labels) * F.relu(cosine_sim - self.margin).pow(2)

        hard_neg_mask = (labels == 0) & (cosine_sim > self.margin)
        weights = torch.ones_like(labels)
        weights[hard_neg_mask] *= self.hard_neg_weight

        loss = (pos_loss + neg_loss) * weights
        return loss.mean()


class EuclideanContrastiveLoss(nn.Module):
    """
    Standard Hadsell et al. Contrastive Loss based on Euclidean distance:
    L = y * d^2 + (1 - y) * max(0, margin - d)^2
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, labels):
        dist = F.pairwise_distance(emb1, emb2, p=2)
        pos_loss = labels * dist.pow(2)
        neg_loss = (1.0 - labels) * F.relu(self.margin - dist).pow(2)
        loss = 0.5 * (pos_loss + neg_loss)
        return loss.mean()


class TripletPairLoss(nn.Module):
    """
    Pairwise implementation of Triplet Margin Loss:
    Treats positive pairs as anchor-positive, and in-batch shuffled negative pairs as negatives.
    """
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, labels):
        cosine_sim = F.cosine_similarity(emb1, emb2)
        pos_sim = cosine_sim[labels == 1]
        neg_sim = cosine_sim[labels == 0]

        if len(pos_sim) == 0 or len(neg_sim) == 0:
            return (1.0 - cosine_sim).mean()

        min_len = min(len(pos_sim), len(neg_sim))
        p = pos_sim[:min_len]
        n = neg_sim[:min_len]

        loss = F.relu(n - p + self.margin).pow(2)
        return loss.mean()


class ArcFaceStyleMarginLoss(nn.Module):
    """
    Additive Angular Margin Loss adapted for pairwise verification:
    cos(theta + m) penalty for positive pairs, and margin penalty for negatives.
    """
    def __init__(self, margin_rad=0.3, scale=30.0):
        super().__init__()
        self.margin_rad = margin_rad
        self.scale = scale
        self.cos_m = math.cos(margin_rad)
        self.sin_m = math.sin(margin_rad)

    def forward(self, emb1, emb2, labels):
        cosine = F.cosine_similarity(emb1, emb2).clamp(-0.9999, 0.9999)
        sine = torch.sqrt(1.0 - cosine.pow(2))
        target_cosine = cosine * self.cos_m - sine * self.sin_m

        diff_pos = (1.0 - target_cosine).pow(2) * labels
        diff_neg = F.relu(cosine).pow(2) * (1.0 - labels)

        return (diff_pos + diff_neg).mean()


def load_model_checkpoint(model, ckpt_path, device):
    """Loads weights from checkpoint handling PyTorch 2.6 weights_only rules"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise ValueError(f"Unknown checkpoint format at {ckpt_path}")
    model.load_state_dict(state_dict)
    model.eval()
    return model
