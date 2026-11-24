"""
Modular Siamese Network Architectures & Loss Functions
=====================================================
Supports:
- Backbones: MobileNetV3-Small, ResNet18, EfficientNet-B0, MobileViT (Hybrid CNN + Vision Transformer)
- Architectures: ModularSiameseNetwork, DualBranchTwinSiameseNet (DRA-Siamese), MultiCropZoomTwinNet
- Loss functions:
    * Cosine Margin Loss + OHNM
    * Contrastive Loss, Triplet Margin Loss, ArcFace-Style Loss
    * Twin Margin Loss (THNM)
    * Sub-Center ArcFace + Twin Margin Penalty (SubCenterArcFaceTwinLoss)
- Embedding dimensions: 64, 128, 256
- Grad-CAM hook integration
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image


# ─────────────────────────────────────────────
# HYBRID CNN + VISION TRANSFORMER: MobileViT BACKBONE
# ─────────────────────────────────────────────
class MobileViTAttention(nn.Module):
    """Multi-Head Self-Attention for MobileViT transformer block"""
    def __init__(self, dim, heads=4, dim_head=32, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        b, n, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in qkv]
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = F.softmax(dots, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class MobileViTFeedForward(nn.Module):
    """MLP FeedForward Block"""
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class MobileViTBlock(nn.Module):
    """
    MobileViT Hybrid Block (Mehta & Rastegari, ICLR 2022).
    Integrates local convolutional representations (edges, pores, micro-textures)
    with global Vision Transformer self-attention (holistic facial geometry).
    """
    def __init__(self, in_channels, transformer_dim, depth=2, patch_size=(2, 2), mlp_dim=None, dropout=0.0):
        super().__init__()
        self.ph, self.pw = patch_size
        mlp_dim = mlp_dim or transformer_dim * 2

        # 1. Local representations via standard 3x3 conv + 1x1 conv
        self.local_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )
        self.local_conv2 = nn.Sequential(
            nn.Conv2d(in_channels, transformer_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(transformer_dim),
            nn.SiLU()
        )

        # 2. Global representations via Transformer self-attention layers
        layers = []
        for _ in range(depth):
            layers.append(nn.ModuleList([
                nn.LayerNorm(transformer_dim),
                MobileViTAttention(transformer_dim, heads=4, dim_head=transformer_dim // 4, dropout=dropout),
                nn.LayerNorm(transformer_dim),
                MobileViTFeedForward(transformer_dim, mlp_dim, dropout=dropout)
            ]))
        self.transformer_layers = nn.ModuleList(layers)

        # 3. Fusion of local and global features
        self.proj_conv = nn.Sequential(
            nn.Conv2d(transformer_dim, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(2 * in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )

    def forward(self, x):
        res = x.clone()
        x = self.local_conv1(x)
        x = self.local_conv2(x)

        b, d, h, w = x.shape
        ph, pw = self.ph, self.pw

        # Dynamic padding if spatial dimensions are not multiples of patch size
        pad_h = (ph - h % ph) % ph
        pad_w = (pw - w % pw) % pw
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        _, _, h_pad, w_pad = x.shape
        num_patches_h, num_patches_w = h_pad // ph, w_pad // pw

        # Unfold spatial patches -> tokens
        x = x.view(b, d, num_patches_h, ph, num_patches_w, pw)
        x = x.permute(0, 3, 5, 2, 4, 1).contiguous()
        x = x.view(b * ph * pw, num_patches_h * num_patches_w, d)

        # Transformer layers
        for norm1, attn, norm2, ff in self.transformer_layers:
            x = x + attn(norm1(x))
            x = x + ff(norm2(x))

        # Fold tokens back to spatial feature map
        x = x.view(b, ph, pw, num_patches_h, num_patches_w, d)
        x = x.permute(0, 5, 3, 1, 4, 2).contiguous()
        x = x.view(b, d, h_pad, w_pad)

        # Unpad back to original spatial shape
        if pad_h > 0 or pad_w > 0:
            x = x[:, :, :h, :w]

        x = self.proj_conv(x)
        x = torch.cat([res, x], dim=1)
        x = self.fusion_conv(x)
        return x


class InvertedResidual(nn.Module):
    """MobileNetV2-style inverted residual block for efficient edge computation"""
    def __init__(self, in_c, out_c, stride=1, expand_ratio=2):
        super().__init__()
        self.stride = stride
        hidden_dim = int(round(in_c * expand_ratio))
        self.use_res = stride == 1 and in_c == out_c

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_c, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU()
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, out_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_c)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res:
            return x + self.conv(x)
        return self.conv(x)


class MobileViTBackbone(nn.Module):
    """
    Lightweight MobileViT Face Backbone.
    Captures both micro-textures (pores, fine wrinkles) and macro geometry (eye-to-chin, cranial shape).
    """
    def __init__(self, in_channels=3):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU()
        )
        # Stage 1 (Micro-texture CNN stage)
        self.stage1 = InvertedResidual(16, 32, stride=1, expand_ratio=2)

        # Stage 2 (Local spatial downsampling)
        self.stage2 = nn.Sequential(
            InvertedResidual(32, 48, stride=2, expand_ratio=2),
            InvertedResidual(48, 48, stride=1, expand_ratio=2)
        )

        # Stage 3 (Hybrid CNN + Transformer)
        self.stage3 = nn.Sequential(
            InvertedResidual(48, 64, stride=2, expand_ratio=2),
            MobileViTBlock(in_channels=64, transformer_dim=96, depth=2, patch_size=(2, 2))
        )

        # Stage 4 (High-level global attention)
        self.stage4 = nn.Sequential(
            InvertedResidual(64, 96, stride=2, expand_ratio=2),
            MobileViTBlock(in_channels=96, transformer_dim=128, depth=2, patch_size=(2, 2))
        )

        # Projection head
        self.conv_out = nn.Sequential(
            nn.Conv2d(96, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU()
        )
        self.out_channels = 384

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv_out(x)
        return x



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

        elif self.backbone_name in ["mobilevit", "mobile_vit"]:
            self.features = MobileViTBackbone()
            in_features = self.features.out_channels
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
        elif self.backbone_name in ["mobilevit", "mobile_vit"]:
            return self.features.conv_out[-1]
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



# ─────────────────────────────────────────────
# HIGH-RESOLUTION MULTI-CROP ZOOM TWIN NETWORK
# ─────────────────────────────────────────────
class MultiCropZoomTwinNet(nn.Module):
    """
    High-Resolution Patch Zooming (Local Multi-Crop) Siamese Architecture.
    Designed for Identical Twin Disambiguation.

    Branches:
      - Global Macro Stream: Holistic aligned facial geometry (112x112 / 224x224)
      - Micro-Region Zoom Stream: Encodes 3 high-resolution crops:
          1. Periocular region (eyes, brows, intercanthal wrinkles)
          2. Nasolabial & Philtrum region (smile lines, philtrum column, upper lip)
          3. Jawline & Ear micro-texture (mandibular angle, chin, preauricular texture)
      - Cross-Region Attention & Gated Multi-Modal Fusion: Fuses global macro features
        with micro-patch representations into a 128-d / 256-d L2-normalized embedding.
    """
    def __init__(self, backbone_name="mobilevit", embedding_dim=128, pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.embedding_dim = embedding_dim

        # Global macro feature backbone
        if self.backbone_name in ["mobilevit", "mobile_vit"]:
            self.global_backbone = MobileViTBackbone()
            feat_channels = self.global_backbone.out_channels
        elif self.backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_small(weights=weights)
            self.global_backbone = base.features
            feat_channels = 576
        elif self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            self.global_backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4
            )
            feat_channels = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Micro-patch feature encoder (shared across the 3 patches for parameter efficiency)
        self.patch_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            InvertedResidual(32, 48, stride=2, expand_ratio=2),
            InvertedResidual(48, 64, stride=2, expand_ratio=2),
            CBAMBlock(64),
            nn.AdaptiveAvgPool2d(1)
        )
        patch_feat_dim = 64

        # Patch Attention Fusion (learns importance weights for periocular, nasolabial, jawline)
        self.patch_attn = nn.Sequential(
            nn.Linear(patch_feat_dim * 3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
            nn.Softmax(dim=1)
        )
        self.patch_proj = nn.Linear(patch_feat_dim, 128)

        # Global stream projection
        self.global_proj = nn.Linear(feat_channels, 128)

        # Adaptive Gated Fusion: balances macro cranial geometry vs micro-textures
        self.gate_fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.Sigmoid()
        )

        # Final projection head
        self.head = nn.Sequential(
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim)
        )

    def extract_patches_from_tensor(self, x):
        """
        Extracts the 3 micro-regions on the fly from canonical face tensor [B, 3, H, W]:
        1. Periocular: upper face region around eyes & brows
        2. Nasolabial: middle-lower face around nose & upper lip
        3. Jawline: lower border & chin
        """
        _, _, h, w = x.shape
        # Periocular: [0.22*H : 0.62*H, 0.12*W : 0.88*W]
        y1_p, y2_p = int(0.22 * h), int(0.62 * h)
        x1_p, x2_p = int(0.12 * w), int(0.88 * w)
        p_peri = F.interpolate(x[:, :, y1_p:y2_p, x1_p:x2_p], size=(h, w), mode="bilinear", align_corners=False)

        # Nasolabial: [0.45*H : 0.82*H, 0.22*W : 0.78*W]
        y1_n, y2_n = int(0.45 * h), int(0.82 * h)
        x1_n, x2_n = int(0.22 * w), int(0.78 * w)
        p_naso = F.interpolate(x[:, :, y1_n:y2_n, x1_n:x2_n], size=(h, w), mode="bilinear", align_corners=False)

        # Jawline: [0.65*H : 0.98*H, 0.15*W : 0.85*W]
        y1_j, y2_j = int(0.65 * h), int(0.98 * h)
        x1_j, x2_j = int(0.15 * w), int(0.85 * w)
        p_jaw = F.interpolate(x[:, :, y1_j:y2_j, x1_j:x2_j], size=(h, w), mode="bilinear", align_corners=False)

        return [p_peri, p_naso, p_jaw]

    def forward_one(self, x, patches=None):
        """
        Forward pass for a single image with optional explicit high-res patches.
        x: [B, 3, H, W]
        patches: list/tuple of 3 tensors [periocular, nasolabial, jawline] or None
        """
        b = x.size(0)

        # 1. Global Macro Stream
        g_feat = self.global_backbone(x)
        g_pool = self.global_pool(g_feat).view(b, -1)
        g_emb = self.global_proj(g_pool)  # [B, 128]

        # 2. Micro-Region Zoom Stream
        if patches is None:
            patches = self.extract_patches_from_tensor(x)

        f_peri = self.patch_encoder(patches[0]).view(b, -1)
        f_naso = self.patch_encoder(patches[1]).view(b, -1)
        f_jaw  = self.patch_encoder(patches[2]).view(b, -1)

        # Attention weighting across the 3 patch features
        concat_patches = torch.cat([f_peri, f_naso, f_jaw], dim=1)  # [B, 64*3]
        attn_weights = self.patch_attn(concat_patches)               # [B, 3]

        w_peri = attn_weights[:, 0].unsqueeze(1)
        w_naso = attn_weights[:, 1].unsqueeze(1)
        w_jaw  = attn_weights[:, 2].unsqueeze(1)

        weighted_patch_feat = w_peri * f_peri + w_naso * f_naso + w_jaw * f_jaw  # [B, 64]
        p_emb = self.patch_proj(weighted_patch_feat)                              # [B, 128]

        # 3. Adaptive Gated Fusion
        gate = self.gate_fc(torch.cat([g_emb, p_emb], dim=1))                    # [B, 128]
        fused = gate * g_emb + (1.0 - gate) * p_emb                               # [B, 128]

        emb = self.head(fused)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, img1, img2, patches1=None, patches2=None):
        """Forward pass for candidate pair"""
        emb1 = self.forward_one(img1, patches1)
        emb2 = self.forward_one(img2, patches2)
        return emb1, emb2


# ─────────────────────────────────────────────
# SUB-CENTER ARCFACE WITH TWIN MARGIN PENALTY
# ─────────────────────────────────────────────
class SubCenterArcFaceLayer(nn.Module):
    """
    Sub-Center ArcFace Classification Head (Deng et al., ECCV 2020).
    Each identity has K sub-centers (default K=3) to absorb intra-class variance
    (pose variations, glasses, expressions, lighting) without polluting the main manifold.
    """
    def __init__(self, in_features, num_classes, sub_centers=3, margin=0.5, scale=64.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.sub_centers = sub_centers
        self.margin = margin
        self.scale = scale

        # Weight matrix: [num_classes * sub_centers, in_features]
        self.weight = nn.Parameter(torch.FloatTensor(num_classes * sub_centers, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels=None):
        """
        embeddings: [B, in_features] normalized embeddings
        labels: [B] class indices
        """
        norm_w = F.normalize(self.weight, p=2, dim=1)
        # Cosine similarity to all sub-centers: [B, num_classes * sub_centers]
        cosine_all = F.linear(embeddings, norm_w)
        b, _ = cosine_all.shape

        # Reshape to [B, num_classes, sub_centers] and take max over sub-centers
        cosine_all = cosine_all.view(b, self.num_classes, self.sub_centers)
        cosine, _ = torch.max(cosine_all, dim=2)  # [B, num_classes]

        if labels is None:
            return cosine * self.scale

        # Add angular margin penalty for ground-truth identity
        sine = torch.sqrt(1.0 - torch.clamp(cosine.pow(2), 0.0, 0.9999))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.threshold, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return output * self.scale


class SubCenterArcFaceTwinLoss(nn.Module):
    """
    Sub-Center ArcFace Loss with Amplified Twin Margin Penalty.

    Designed specifically to separate identical twins in angular hypersphere space:
    - Positive pair (label=1): Enforces angular convergence: theta -> 0, penalty: (theta + m_pos)^2
    - General Negative pair (label=0, is_twin=0): Enforces angular separation > m_std (e.g. 0.35 rad ~ 20 deg)
    - Twin Imposter Negative pair (label=0, is_twin=1):
        Amplified Angular Margin Penalty (3x - 5x stricter):
        m_twin = twin_factor * m_std (e.g. 3.5 * 0.35 = 1.22 rad ~ 70 deg)
        with heavily amplified penalty weight (e.g. 4.0x) to strictly pry identical twin
        embeddings apart in hyperspherical angular space.
    """
    def __init__(self, m_std=0.35, twin_factor=3.5, twin_weight=4.0, hard_neg_weight=2.0):
        super().__init__()
        self.m_std = m_std
        self.m_twin = m_std * twin_factor
        self.twin_weight = twin_weight
        self.hard_neg_weight = hard_neg_weight

    def forward(self, emb1, emb2, labels, is_twin=None):
        # Cosine similarity in [-1, 1]
        cosine = F.cosine_similarity(emb1, emb2).clamp(-0.9999, 0.9999)
        # Angular distance in radians [0, pi]
        theta = torch.acos(cosine)

        # Positive loss: minimize angular distance theta
        pos_loss = labels * theta.pow(2)

        if is_twin is None:
            # Standard angular margin loss
            neg_loss = (1.0 - labels) * F.relu(self.m_std - theta).pow(2)
            hard_mask = (labels == 0) & (theta < self.m_std)
            weights = torch.ones_like(labels)
            weights[hard_mask] *= self.hard_neg_weight
            return ((pos_loss + neg_loss) * weights).mean()

        is_twin = is_twin.float()
        is_gen_neg = (1.0 - labels) * (1.0 - is_twin)
        is_twin_neg = (1.0 - labels) * is_twin

        # General negative loss: enforces theta > m_std
        gen_neg_loss = is_gen_neg * F.relu(self.m_std - theta).pow(2)

        # Twin negative loss: enforces theta > m_twin (3x - 5x stricter angular separation!)
        twin_neg_loss = is_twin_neg * F.relu(self.m_twin - theta).pow(2) * self.twin_weight

        # Online hard negative mining weight
        weights = torch.ones_like(labels)
        hard_mask = (labels == 0) & (theta < self.m_std)
        weights[hard_mask] *= self.hard_neg_weight

        total_loss = (pos_loss + gen_neg_loss + twin_neg_loss) * weights
        return total_loss.mean()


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
