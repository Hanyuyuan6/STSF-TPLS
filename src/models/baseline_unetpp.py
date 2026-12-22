"""Baseline of the conventional pipeline (BaselineUNetPP)."""

import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseSegmentationModel
from .unetpp_blocks import UNetPP


class BaselineUNetPP(BaseSegmentationModel):
    """Segments the reconstructed image with a plain UNet++."""

    input_type = 'image'

    def __init__(self,
                 img_size=128,
                 classes=1,
                 in_ch=1,
                 bilinear=True,
                 # use_se / use_cbam / use_aspp / droppath_prob from the ta_* and rev_*_traditional configs
                 # land in **kwargs; this model keeps them off, as the configs do.
                 **kwargs):
        super().__init__(img_size, classes)

        # input adaptation
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # plain UNet++
        self.head = UNetPP(
            in_ch=64,
            base=64,
            num_classes=classes,
            bilinear=bilinear,
            use_se=False,
            use_cbam=False,
            use_aspp=False,
            droppath_prob=0
        )

    def forward(self, image):
        """(B, 1, H, W) reconstructed image -> {'logits': ..., 'aux_recon': None}"""
        x = self.stem(image)
        logits = self.head(x)

        if logits.size(-1) != self.img_size:
            logits = F.interpolate(
                logits,
                size=(self.img_size, self.img_size),
                mode='bilinear',
                align_corners=False
            )

        return {'logits': logits, 'aux_recon': None}