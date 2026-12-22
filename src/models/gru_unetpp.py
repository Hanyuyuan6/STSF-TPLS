import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseSegmentationModel
from .unetpp_blocks import (
    UNetPP,
    SEBlock, CBAMBlock,
    ConvNeXtLiteBlock,
    ResidualECA, ResidualSCSE,
)
from .attn_lift import AttnLift


class GRUUNetPP(BaseSegmentationModel):
    input_type = 'bucket'

    def __init__(self,
                 bucket_size,
                 img_size=128,
                 classes=1,
                 hidden_size=256,
                 num_layers=3,
                 init_feat_hw=16,
                 init_feat_ch=32,
                 bilinear=True,
                 use_se=False,
                 use_cbam=False,
                 use_eca=True,
                 use_scse=True,
                 use_multi_scale=True,
                 use_residual=True,
                 use_aux_recon_head=False,
                 dropout=0.1,
                 ms_blocks=2,
                 dp_prob=0.0,
                 upsample_target_ratio=0.25,
                 upsample_target_size=None,
                 seq_pool='meanlast',
                 seed_ch=16,
                 attn_dim=288,
                 attn_depth=4,
                 attn_heads=8,
                 **kwargs):
        super().__init__(img_size, classes)

        self.bucket_size = int(bucket_size)
        self.img_size = int(img_size)
        self.classes = int(classes)
        self.init_feat_hw = int(init_feat_hw)
        self.init_feat_ch = int(init_feat_ch)
        self.use_multi_scale = bool(use_multi_scale)
        # use_residual, seq_pool and seed_ch are not used by this class; they are accepted because the configs
        # and stored checkpoints carry them (seq_pool and seed_ch belong to the lifts in LiftUNetPP).
        self.use_residual = bool(use_residual)
        self.use_aux = bool(use_aux_recon_head)
        self.ms_blocks = int(ms_blocks)
        self.use_se = bool(use_se)
        self.use_cbam = bool(use_cbam)
        self.use_eca = bool(use_eca)
        self.use_scse = bool(use_scse)
        self.dp_prob = float(dp_prob)
        self.upsample_target_ratio = float(upsample_target_ratio)
        self.upsample_target_size = int(upsample_target_size) if upsample_target_size is not None else None
        self.seq_pool = str(seq_pool)
        self.seed_ch = int(seed_ch)

        self.seq_len = self._compute_seq_len(self.bucket_size)  # GRU time steps
        self.input_size = self.bucket_size // self.seq_len  # input length per step
        feat_dim = self.init_feat_ch * self.init_feat_hw * self.init_feat_hw

        self.input_proj = nn.Sequential(
            nn.Linear(self.input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        gru_out_dim = hidden_size * 2

        # cross-attention lift; the original FSRCNN lift is LiftUNetPP(lift='gru')
        self.lift = AttnLift(
            gru_out_dim, self.init_feat_hw, self.init_feat_ch,
            dim=attn_dim, depth=attn_depth, heads=attn_heads, dropout=dropout,
        )

        ms_modules = []
        if self.use_multi_scale:
            for _ in range(self.ms_blocks):
                ms_modules.append(ConvNeXtLiteBlock(self.init_feat_ch, drop_path=self.dp_prob))
        self.ms_enhance = nn.Sequential(*ms_modules) if self.use_multi_scale else nn.Identity()

        attn_modules = []
        if self.use_se:
            attn_modules.append(SEBlock(self.init_feat_ch))
        if self.use_cbam:
            attn_modules.append(CBAMBlock(self.init_feat_ch))
        if self.use_eca:
            attn_modules.append(ResidualECA(self.init_feat_ch, drop_prob=self.dp_prob))
        if self.use_scse:
            attn_modules.append(ResidualSCSE(self.init_feat_ch, drop_prob=self.dp_prob))
        self.attn_stack = nn.Sequential(*attn_modules) if len(attn_modules) > 0 else nn.Identity()

        self.adaptive_upsample = self._build_adaptive_upsample()

        # auxiliary reconstruction head; the logits do not use its output
        if self.use_aux:
            self.aux_head = nn.Sequential(
                nn.Conv2d(self.init_feat_ch, self.init_feat_ch // 2, 3, 1, 1),
                nn.BatchNorm2d(self.init_feat_ch // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.init_feat_ch // 2, 1, 1),
                nn.Sigmoid()
            )
        else:
            self.aux_head = None

        self.head = UNetPP(
            in_ch=self.init_feat_ch,
            base=64,
            num_classes=classes,
            bilinear=bilinear,
            use_se=False,
            use_cbam=False,
            use_aspp=False,
            droppath_prob=0.0
        )

        self._init_weights()

    # The methods below and the tail are duplicated in lift_unetpp.py, so that LiftUNetPP(lift='attn') has the
    # same parameter count and outputs as this model for the same config and seed.
    # Sequence length: prefer common values that divide bucket_size.
    def _compute_seq_len(self, bucket_size: int) -> int:
        preferred = [64, 32, 16, 8]
        for s in preferred:
            if bucket_size % s == 0 and (bucket_size // s) >= 8:
                return s
        for s in range(128, 1, -1):
            if bucket_size % s == 0:
                return s
        return 1

    def _build_adaptive_upsample(self):
        modules = []
        current = self.init_feat_hw
        if self.upsample_target_size is not None:
            target = max(self.init_feat_hw, int(self.upsample_target_size))
        else:
            target = max(4, int(round(self.img_size * self.upsample_target_ratio)))
            target = max(target, self.init_feat_hw)
        while current < target:
            modules.extend([
                nn.ConvTranspose2d(self.init_feat_ch, self.init_feat_ch, 4, 2, 1),
                nn.BatchNorm2d(self.init_feat_ch),
                nn.ReLU(inplace=True)
            ])
            current *= 2
        return nn.Sequential(*modules) if modules else nn.Identity()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GRU):
                for p in m.parameters():
                    if p.ndim >= 2:
                        nn.init.orthogonal_(p)
                    else:
                        nn.init.normal_(p, std=0.01)

    def forward(self, bucket):
        B = bucket.size(0)

        x = bucket.view(B, self.seq_len, self.input_size)  # (B, T, step)
        x = self.input_proj(x)
        x, _ = self.gru(x)  # (B, T, 2*hidden_size)

        # (B, init_feat_ch, hw, hw)
        feat = self.lift(x)

        if self.use_multi_scale:
            feat = self.ms_enhance(feat)
        feat = self.attn_stack(feat)

        feat = self.adaptive_upsample(feat)

        aux = None
        if self.aux_head is not None:
            aux_feat = F.interpolate(feat, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
            aux = self.aux_head(aux_feat)

        logits = self.head(feat)

        if logits.size(-1) != self.img_size:
            logits = F.interpolate(logits, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)

        return {'logits': logits, 'aux_recon': aux}