import torch.nn as nn
from abc import ABC, abstractmethod

class BaseSegmentationModel(nn.Module, ABC):
    """Common interface of the segmentation models.

    input_type: 'bucket' or 'image'.
    forward() returns a dict:
      'logits': (B, C, H, W)
      'aux_recon': (B, 1, H, W) or None
    """
    input_type: str = 'bucket'

    def __init__(self, img_size, num_classes):
        super().__init__()
        self.img_size = img_size
        self.num_classes = num_classes  # including background

    @abstractmethod
    def forward(self, x): ...