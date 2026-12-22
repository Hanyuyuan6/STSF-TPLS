"""FSRCNN feature extraction, after "Image-free single-pixel segmentation" (Liu et al., 2023)."""

import torch
import torch.nn as nn


class FSRCNNBlock(nn.Module):
    """Five FSRCNN stages (Dong et al., "Accelerating the Super-Resolution Convolutional Neural Network"):
    5x5 feature extraction, 1x1 shrinking, 3x3 mapping layers with optional attention and dropout,
    1x1 expanding, and a deconvolution (a plain convolution when the size is kept).
    """

    def __init__(self,
                 in_channels=1,
                 out_channels=64,
                 d=56,
                 s=12,
                 m=4,
                 upscale_factor=1,
                 use_se=False,
                 use_cbam=False,
                 dropout_rate=0.0):
        super(FSRCNNBlock, self).__init__()

        assert in_channels >= 1, f"the number of input channels must be >=1, got {in_channels}"
        assert out_channels >= 1, f"the number of output channels must be >=1, got {out_channels}"
        assert d >= 1, f"the feature dimension d must be >=1, got {d}"
        assert s >= 1, f"the shrinking dimension s must be >=1, got {s}"
        assert m >= 1, f"the number of mapping layers m must be >=1, got {m}"

        self.in_channels = in_channels
        self.out_channels = out_channels

        # feature extraction
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(in_channels, d, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(d),
            nn.PReLU()
        )

        # shrinking
        self.shrinking = nn.Sequential(
            nn.Conv2d(d, s, kernel_size=1, bias=False),
            nn.BatchNorm2d(s),
            nn.PReLU()
        )

        # non-linear mapping
        mapping_layers = []
        for i in range(m):
            mapping_layers.extend([
                nn.Conv2d(s, s, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(s),
                nn.PReLU()
            ])

            # SE or CBAM at the middle layer
            if i == m // 2:
                if use_se:
                    from .unetpp_blocks import SEBlock
                    mapping_layers.append(SEBlock(s))
                elif use_cbam:
                    from .unetpp_blocks import CBAMBlock
                    mapping_layers.append(CBAMBlock(s))

            # dropout on all but the last layer
            if dropout_rate > 0 and i < m - 1:
                mapping_layers.append(nn.Dropout2d(dropout_rate))

        self.mapping = nn.Sequential(*mapping_layers)

        # expanding
        self.expanding = nn.Sequential(
            nn.Conv2d(s, d, kernel_size=1, bias=False),
            nn.BatchNorm2d(d),
            nn.PReLU()
        )

        # transposed convolution for upscale_factor > 1, else a plain convolution
        if upscale_factor > 1:
            self.deconvolution = nn.ConvTranspose2d(
                d, out_channels,
                kernel_size=9,
                stride=upscale_factor,
                padding=4,
                output_padding=upscale_factor - 1,
                bias=False
            )
        else:
            self.deconvolution = nn.Conv2d(
                d, out_channels,
                kernel_size=9,
                padding=4,
                bias=False
            )

        self.final_bn = nn.BatchNorm2d(out_channels)
        self.final_act = nn.ReLU(inplace=True)

        self._init_weights()

    def _init_weights(self):
        """Initialize the convolution and normalization layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.weight.numel() > 0:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None and m.bias.numel() > 0:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                if m.weight.numel() > 0:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None and m.bias.numel() > 0:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None and m.weight.numel() > 0:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None and m.bias.numel() > 0:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """(B, C, H, W) -> (B, out_channels, H', W')"""
        assert x.dim() == 4, f"the input must be a 4-D tensor, current number of dimensions: {x.dim()}"
        assert x.size(1) == self.in_channels, \
            f"input channel mismatch: expected {self.in_channels}, got {x.size(1)}"

        x = self.feature_extraction(x)
        x = self.shrinking(x)
        x = self.mapping(x)
        x = self.expanding(x)
        x = self.deconvolution(x)
        x = self.final_bn(x)
        x = self.final_act(x)

        return x