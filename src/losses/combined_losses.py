import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.losses import ssim_loss


class CombinedReconLoss(nn.Module):
    """
    Auxiliary 2-D reconstruction loss on the intermediate layer, made of an L1, an L2 and an SSIM term.
    pred and target are expected to have shape (B,1,H,W), with values in [0,1].
    """

    def __init__(self, l1_weight=0.3, l2_weight=0.3, ssim_weight=0.4):
        super().__init__()
        self.l1_w = l1_weight
        self.l2_w = l2_weight
        self.ssim_w = ssim_weight

    def forward(self, pred, target):
        # nothing to reconstruct: zero loss
        if pred is None or target is None:
            device = target.device if isinstance(target, torch.Tensor) else 'cpu'
            return torch.tensor(0.0, device=device)

        loss = 0.0
        if self.l1_w > 0:
            loss += self.l1_w * F.l1_loss(pred, target)
        if self.l2_w > 0:
            loss += self.l2_w * F.mse_loss(pred, target)
        if self.ssim_w > 0:
            loss += self.ssim_w * ssim_loss(pred, target, window_size=5).mean()
        return loss