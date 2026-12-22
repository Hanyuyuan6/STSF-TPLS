"""Cross-attention lift from the 1-D token sequence to a 2-D feature map, used by STSF.

A 16x16 grid of learnable queries attends to the T tokens of the GRU output (B, T, gru_dim), so every
position collects the temporal information it needs. Output: (B, init_feat_ch, hw, hw).

Shared by GRUUNetPP and LiftUNetPP; the other lifts of the ablation are in lift_unetpp.py.
Related: query cross-attention in Perceiver and DETR; attention-based SPI reconstruction
(Dual-Scale Transformer, Hybrid-Attention CS).
"""

import torch
import torch.nn as nn


class _CrossBlock(nn.Module):
    """Pre-norm cross-attention block: the queries q attend to the GRU tokens kv, followed by an MLP."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.nq = nn.LayerNorm(dim)
        self.nk = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, dim))

    def forward(self, q, kv):
        kn = self.nk(kv)
        a, _ = self.attn(self.nq(q), kn, kn, need_weights=False)
        q = q + a
        return q + self.mlp(self.n2(q))


class AttnLift(nn.Module):
    """16x16 query grid attending to the T GRU tokens: (B, T, gru_dim) -> (B, init_feat_ch, hw, hw)."""

    # `seq_pool` is accepted because the configs carry it; this lift reads the whole sequence.
    def __init__(self, gru_dim, init_feat_hw, init_feat_ch, seq_pool='meanlast',
                 dim=288, depth=4, heads=8, mlp_ratio=4.0, dropout=0.1, **kwargs):
        super().__init__()
        self.hw = int(init_feat_hw)
        self.init_feat_ch = int(init_feat_ch)
        self.dim = int(dim)
        self.kv_proj = nn.Linear(gru_dim, dim)
        self.query = nn.Parameter(torch.randn(1, self.hw * self.hw, dim) * 0.02)
        self.tok_pos = nn.Parameter(torch.randn(1, 256, dim) * 0.02)  # temporal positional embedding, up to 256 steps
        self.blocks = nn.ModuleList([_CrossBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Conv2d(dim, init_feat_ch, 1)

    def forward(self, seq):
        B, T, _ = seq.shape
        kv = self.kv_proj(seq) + self.tok_pos[:, :T]              # (B, T, dim)
        q = self.query.expand(B, -1, -1).contiguous()            # (B, hw*hw, dim)
        for blk in self.blocks:
            q = blk(q, kv)
        q = self.norm(q).transpose(1, 2).reshape(B, self.dim, self.hw, self.hw)
        return self.proj(q)
