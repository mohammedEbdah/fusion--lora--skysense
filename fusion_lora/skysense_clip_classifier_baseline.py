# fusion_lora/skysense_clip_classifier_baseline.py

from pathlib import Path

import torch
import torch.nn as nn

from fusion_lora.spectral_tokenizer import SpectralTokenizer
from fusion_lora.earthgpt_fuse_classifier_clip_lora import build_skysense_clip
# ^ build_skysense_clip just builds SkySenseCLIP from the Detectron2 cfg;
#   it does NOT inject LoRA by itself. LoRA is only added inside
#   EarthGPTFuseClassifierClipLoRA.__init__, which we are NOT using here. :contentReference[oaicite:6]{index=6}


class SkySenseClipClassifierBaseline(nn.Module):
    """
    Baseline: SkySense-CLIP visual encoder + simple classifier.
    - Uses SpectralTokenizer (6 → 3) for CLIP input.
    - Resizes to 384×384 and normalizes with CLIP pixel mean/std.
    - NO spectral_proj, NO CAF, NO GLF, NO LoRA.
    """

    def __init__(self, num_classes: int, freeze_clip: bool = False):
        super().__init__()

        # 1) Build SkySense-CLIP (same as LoRA model, but no LoRA injection)
        self.clip_model, cfg = build_skysense_clip()  # returns (model, cfg) :contentReference[oaicite:7]{index=7}

        # 2) Optionally freeze the entire CLIP backbone (for linear probe baseline)
        if freeze_clip:
            for p in self.clip_model.parameters():
                p.requires_grad = False

        # 3) Spectral tokenizer: 6-band Sentinel-2 → 3-channel pseudo-RGB
        self.spectral_tokenizer = SpectralTokenizer(in_channels=6, out_dim=3)

        # 4) CLIP resolution and normalization (same as LoRA model)
        self.clip_resolution = (384, 384)

        pixel_mean = torch.tensor(cfg.MODEL.CLIP_PIXEL_MEAN).view(1, 3, 1, 1)
        pixel_std = torch.tensor(cfg.MODEL.CLIP_PIXEL_STD).view(1, 3, 1, 1)
        self.register_buffer("clip_pixel_mean", pixel_mean, persistent=False)
        self.register_buffer("clip_pixel_std", pixel_std, persistent=False)

        # 5) Embedding dim: SkySense-CLIP uses 1024-dim channels in last feature map
        self.embed_dim = 1024

        # 6) Simple linear classifier on global pooled features
        self.classifier = nn.Linear(self.embed_dim, num_classes)

    def encode_visual(self, x_6band: torch.Tensor) -> torch.Tensor:
        """
        6-band tensor -> CLIP last visual feature map [B, 1024, h, w]
        (exactly analogous to EarthGPTFuseClassifierClipLoRA.encode_visual,
         but without LoRA and spectral fusion). :contentReference[oaicite:8]{index=8}
        """
        # 1) Spectral → pseudo-RGB and resize
        pseudo_rgb = self.spectral_tokenizer(x_6band, target_size=self.clip_resolution)

        # 2) Normalize with CLIP stats
        x_norm = (pseudo_rgb - self.clip_pixel_mean) / self.clip_pixel_std

        # 3) Use CLIP encode_image in dense mode to get multi-scale features
        clip_features = self.clip_model.encode_image(x_norm, dense=True)
        image_feats = clip_features[-1]  # [B, 1024, h, w]

        return image_feats

    def forward(self, batch):
        """
        batch: dict from BigEarthNetSpectralDataset __getitem__
            - batch["image"]: [B, 6, H, W]
            - batch["labels"]: [B, num_classes] (multi-hot)  [NOTE: plural 'labels']
        """
        x = batch["image"]  # [B, 6, H, W]

        # Visual feature map from CLIP
        image_feats = self.encode_visual(x)  # [B, 1024, h, w]

        # Global average pooling over spatial dimensions
        pooled = image_feats.mean(dim=(2, 3))  # [B, 1024]

        logits = self.classifier(pooled)  # [B, num_classes]

        return {"logits": logits}
