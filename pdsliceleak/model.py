"""TransPD-Net, re-implemented from Hussain et al., Sci. Rep. 15:15117 (2025); no code was released.

Three blocks; the 3 x 64 x 64 input goes through the first two in parallel:
- Trans-Block: 4 x 4 patch embedding and four Swin stages with 2, 2, 6 and 2 blocks
  (W-MSA / SW-MSA, windows shifted by 2). Attention scores are cosine similarities between
  queries and keys, used without softmax (paper Eq. 4).
- CNN-Block: four 3 x 3 convolutions with 64 filters and ReLU (Table 3). The paper's feature
  map sizes, 62, 29, 12 and 4, follow when each of convolutions 2-4 is preceded by a 2 x 2
  max-pool; Table 3's max-pool after the last convolution gives the 4th stage's 2 x 2 map.
  Each map is flattened (62 x 62 x 64 = 246,016 for the first, as in the paper) and a dense
  layer maps it to 128 features.
- Dense-Block: FC 128 -> 32 -> 2, ReLU, dropout 0.3; softmax is applied by the loss.
Feature fusion (Table 4): for each stage i, the Trans-Block output after global average
pooling (64) is concatenated with CNN layer i's 128 features (192); the four stages give
768 features (the paper prints 786).

Choices for details the paper leaves open:
- the Trans-Block keeps 64 channels in every stage (Table 4 lists 64 per stage), so patch
  merging maps 4C -> C;
- window 4, 2 heads per stage (head dimension 32, as in Swin), MLP ratio 4, Swin's relative
  position bias kept;
- shifted-window masks multiply attention by 0/1, because without softmax Swin's additive
  -100 mask would not remove the masked pairs.
`branches="cnn"` or `"trans"` gives the paper's CNN-only and Trans-only ablations (Table 7).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    """(B, H, W, C) -> (B * num_windows, ws * ws, C)."""
    b, h, w, c = x.shape
    x = x.view(b, h // ws, ws, w // ws, ws, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, c)


def window_reverse(windows: torch.Tensor, ws: int, h: int, w: int) -> torch.Tensor:
    """(B * num_windows, ws * ws, C) -> (B, H, W, C)."""
    c = windows.shape[-1]
    b = windows.shape[0] // ((h // ws) * (w // ws))
    x = windows.view(b, h // ws, w // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, h, w, c)


class DropPath(nn.Module):
    """Stochastic depth (drops the residual branch per sample)."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(1 - self.p)
        return x * keep / (1 - self.p)


class CosineWindowAttention(nn.Module):
    """Window multi-head self-attention with cosine-similarity scores and no softmax (Eq. 4)."""

    def __init__(self, dim: int, window_size: int, num_heads: int, rel_pos_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop, self.proj_drop = nn.Dropout(attn_drop), nn.Dropout(proj_drop)
        self.bias_table = None
        if rel_pos_bias:
            self.bias_table = nn.Parameter(torch.zeros((2 * window_size - 1) ** 2, num_heads))
            nn.init.trunc_normal_(self.bias_table, std=0.02)
            coords = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij"))
            coords = coords.flatten(1)
            rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (window_size - 1)
            self.register_buffer("bias_index", rel[..., 0] * (2 * window_size - 1) + rel[..., 1], persistent=False)

    def scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Cosine similarity between every query and key, in [-1, 1]."""
        return F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bw, n, c = x.shape
        q, k, v = self.qkv(x).reshape(bw, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        attn = self.scores(q, k)  # (B * windows, heads, N, N)
        if self.bias_table is not None:
            bias = self.bias_table[self.bias_index.reshape(-1)].reshape(n, n, -1).permute(2, 0, 1)
            attn = attn + bias.unsqueeze(0)
        if mask is not None:  # (windows, N, N): 1 = same region of the shifted image, 0 = not
            nw = mask.shape[0]
            attn = (attn.view(bw // nw, nw, self.num_heads, n, n) * mask[None, :, None]).view(bw, self.num_heads, n, n)
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(bw, n, c)
        return self.proj_drop(self.proj(out))


class SwinBlock(nn.Module):
    """Pre-norm Swin block: (shifted) window attention + MLP, both residual."""

    def __init__(self, dim: int, resolution: int, num_heads: int, window_size: int = 4, shift: int = 0,
                 mlp_ratio: float = 4.0, drop: float = 0.0, drop_path: float = 0.0, rel_pos_bias: bool = True):
        super().__init__()
        if resolution <= window_size:  # one window covers the map: no shift (as in Swin)
            window_size, shift = resolution, 0
        self.resolution, self.ws, self.shift = resolution, window_size, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CosineWindowAttention(dim, window_size, num_heads, rel_pos_bias, proj_drop=drop)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, dim), nn.Dropout(drop))
        self.register_buffer("attn_mask", self._shift_mask() if shift else None, persistent=False)

    def _shift_mask(self) -> torch.Tensor:
        h = w = self.resolution
        ws, s = self.ws, self.shift
        region = torch.zeros(1, h, w, 1)
        cuts = (slice(0, -ws), slice(-ws, -s), slice(-s, None))
        for i, (hs, wsl) in enumerate((a, b) for a in cuts for b in cuts):
            region[:, hs, wsl, :] = i
        win = window_partition(region, ws).squeeze(-1)  # (windows, N)
        return (win[:, :, None] == win[:, None, :]).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, H, W, C)
        b, h, w, c = x.shape
        y = self.norm1(x)
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), dims=(1, 2))
        y = window_reverse(self.attn(window_partition(y, self.ws), self.attn_mask), self.ws, h, w)
        if self.shift:
            y = torch.roll(y, (self.shift, self.shift), dims=(1, 2))
        x = x + self.drop_path(y)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    """2 x 2 neighbouring tokens -> one token (halves H and W)."""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim_in)
        self.reduce = nn.Linear(4 * dim_in, dim_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduce(self.norm(x))


class TransBlock(nn.Module):
    """Patch embedding + four Swin stages; returns each stage's globally average-pooled features."""

    def __init__(self, img_size: int = 64, in_ch: int = 3, patch: int = 4, dim: int = 64,
                 depths=(2, 2, 6, 2), heads=(2, 2, 2, 2), window_size: int = 4, drop_path: float = 0.0,
                 rel_pos_bias: bool = True):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.embed_norm = nn.LayerNorm(dim)
        res = img_size // patch
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.merges, self.stages, self.norms, self.resolutions = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), []
        k = 0
        for i, (depth, h) in enumerate(zip(depths, heads)):
            if i > 0:
                res //= 2
            self.merges.append(PatchMerging(dim, dim) if i > 0 else nn.Identity())
            self.stages.append(nn.Sequential(*[
                SwinBlock(dim, res, h, window_size, shift=(window_size // 2) * (j % 2), drop_path=rates[k + j],
                          rel_pos_bias=rel_pos_bias)
                for j in range(depth)
            ]))
            self.norms.append(nn.LayerNorm(dim))
            self.resolutions.append(res)
            k += depth
        self.out_dims = [dim] * len(depths)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.embed_norm(self.embed(x).permute(0, 2, 3, 1))  # (B, H/4, W/4, C)
        feats = []
        for merge, stage, norm in zip(self.merges, self.stages, self.norms):
            x = stage(merge(x))
            feats.append(norm(x).mean(dim=(1, 2)))  # global average pooling
        return feats


class CNNBlock(nn.Module):
    """Four 3 x 3 convolutions; each layer's map is flattened and densely mapped to `feat_dim`."""

    def __init__(self, img_size: int = 64, in_ch: int = 3, filters: int = 64, feat_dim: int = 128):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(in_ch if i == 0 else filters, filters, 3) for i in range(4)])
        self.pool = nn.MaxPool2d(2)
        s1 = img_size - 2
        s2 = s1 // 2 - 2
        s3 = s2 // 2 - 2
        s4 = s3 // 2 - 2
        self.map_sizes = [s1, s2, s3, s4]  # 62, 29, 12, 4 for a 64 x 64 input
        fused_sizes = [s1, s2, s3, s4 // 2]  # stage 4 after the final max-pool
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Flatten(), nn.Linear(filters * s * s, feat_dim), nn.ReLU(inplace=True)) for s in fused_sizes
        ])
        self.out_dims = [feat_dim] * 4

    def forward(self, x: torch.Tensor, return_maps: bool = False):
        maps = []
        for i, conv in enumerate(self.convs):
            x = F.relu(conv(x if i == 0 else self.pool(x)))
            maps.append(x)
        fused = maps[:3] + [self.pool(maps[3])]
        feats = [head(m) for head, m in zip(self.heads, fused)]
        return (feats, maps) if return_maps else feats


class TransPDNet(nn.Module):
    """TransPD-Net: Swin (cosine attention) + CNN fusion with a 3-layer dense classifier."""

    def __init__(self, img_size: int = 64, in_ch: int = 3, num_classes: int = 2, branches: str = "both",
                 dropout: float = 0.3, dim: int = 64, depths=(2, 2, 6, 2), heads=(2, 2, 2, 2), window_size: int = 4,
                 cnn_filters: int = 64, cnn_feat_dim: int = 128, fc=(128, 32), drop_path: float = 0.0):
        super().__init__()
        if branches not in ("both", "cnn", "trans"):
            raise ValueError("branches must be 'both', 'cnn' or 'trans'")
        self.branches = branches
        self.trans = TransBlock(img_size, in_ch, 4, dim, depths, heads, window_size, drop_path) if branches != "cnn" else None
        self.cnn = CNNBlock(img_size, in_ch, cnn_filters, cnn_feat_dim) if branches != "trans" else None
        per_stage = (dim if self.trans else 0) + (cnn_feat_dim if self.cnn else 0)
        self.fused_dim = per_stage * 4
        self.dense = nn.Sequential(
            nn.Linear(self.fused_dim, fc[0]), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(fc[0], fc[1]), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(fc[1], num_classes),
        )

    def stage_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Per-stage fused features: [Trans stage i (64) | CNN layer i (128)] for i = 1..4."""
        t = self.trans(x) if self.trans is not None else [None] * 4
        c = self.cnn(x) if self.cnn is not None else [None] * 4
        return [torch.cat([f for f in pair if f is not None], dim=1) for pair in zip(t, c)]

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Fused feature vector fed to the Dense-Block (768 values with both branches)."""
        return torch.cat(self.stage_features(x), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits (B, num_classes); apply softmax for probabilities."""
        return self.dense(self.features(x))
