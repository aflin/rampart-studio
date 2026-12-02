"""Ming-Image's diffusion transformer (the Z-Image design) in MLX.

The layers are amarck/Ming-Image-0.2-Design-MLX's dit.py (MIT; see __init__.py), with its fused
qk-norm + RoPE Metal kernel; the forward pass is reorganized as the CUDA backend's (ming/dit.py):
  - caption(): the caption (the connector's 256 tokens through cap_embedder, then the LLM's text
    features) through the two context refiners, which do not depend on the timestep, so once per
    prompt instead of once per step;
  - __call__(): one image, with an edit's reference latent as a second frame of image tokens
    (positions: frame 0 at the padded caption length + 1, frame 1 one further).
The alignment padding of both streams is left out, which is exact for this checkpoint
("zero_masked": padding is masked as a key and never reaches the output); positions keep it.
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import kernels

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half)
    args = t[:, None].astype(mx.float32) * freqs[None]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size, mid_size, freq_size=256):
        super().__init__()
        self.mlp = [nn.Linear(freq_size, mid_size), nn.SiLU(), nn.Linear(mid_size, out_size)]
        self.freq_size = freq_size

    def __call__(self, t):
        x = timestep_embedding(t, self.freq_size).astype(self.mlp[0].weight.dtype)
        for m in self.mlp:
            x = m(x)
        return x


def rope_cos_sin(pos_ids, axes_dims, theta):
    """pos_ids [L, 3] int -> cos, sin [L, 64] float32 (float64 frequencies, float32 angles)."""
    angles = []
    for i, d in enumerate(axes_dims):
        freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
        angles.append(np.outer(pos_ids[:, i].astype(np.float64), freqs).astype(np.float32))
    ang = np.concatenate(angles, axis=-1)
    return mx.array(np.cos(ang)), mx.array(np.sin(ang))


def apply_rope(x, cos, sin):
    """x [B, H, L, D]; interleaved complex pairs (view_as_complex layout)."""
    dt = x.dtype
    B, H, L, D = x.shape
    xf = x.astype(mx.float32).reshape(B, H, L, D // 2, 2)
    xr, xi = xf[..., 0], xf[..., 1]
    c, s = cos[None, None], sin[None, None]
    return mx.stack([xr * c - xi * s, xr * s + xi * c], axis=-1).reshape(B, H, L, D).astype(dt)


class Attention(nn.Module):
    def __init__(self, dim, n_heads, eps=1e-5):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = [nn.Linear(dim, dim, bias=False)]
        self.norm_q = RMSNorm(self.head_dim, eps)
        self.norm_k = RMSNorm(self.head_dim, eps)

    def __call__(self, x, cos, sin):
        B, L, _ = x.shape
        q = self.to_q(x).reshape(B, L, self.n_heads, self.head_dim)
        k = self.to_k(x).reshape(B, L, self.n_heads, self.head_dim)
        v = self.to_v(x).reshape(B, L, self.n_heads, self.head_dim)
        if kernels.supported(q, self.norm_q.weight):
            q = kernels.qk_norm_rope(q, self.norm_q.weight, cos, sin, self.norm_q.eps)
            k = kernels.qk_norm_rope(k, self.norm_k.weight, cos, sin, self.norm_k.eps)
        else:
            q = apply_rope(self.norm_q(q).transpose(0, 2, 1, 3), cos, sin)
            k = apply_rope(self.norm_k(k).transpose(0, 2, 1, 3), cos, sin)
        o = mx.fast.scaled_dot_product_attention(q, k, v.transpose(0, 2, 1, 3), scale=self.head_dim**-0.5)
        return self.to_out[0](o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, norm_eps, modulation=True):
        super().__init__()
        self.attention = Attention(dim, n_heads)
        self.feed_forward = FeedForward(dim, int(dim / 3 * 8))
        self.attention_norm1 = RMSNorm(dim, norm_eps)
        self.ffn_norm1 = RMSNorm(dim, norm_eps)
        self.attention_norm2 = RMSNorm(dim, norm_eps)
        self.ffn_norm2 = RMSNorm(dim, norm_eps)
        self.modulation = modulation
        if modulation:
            self.adaLN_modulation = [nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim)]

    def __call__(self, x, cos, sin, adaln=None):
        if self.modulation:
            mod = self.adaLN_modulation[0](adaln)[:, None, :]
            scale_msa, gate_msa, scale_mlp, gate_mlp = mx.split(mod, 4, axis=-1)
            a = self.attention(self.attention_norm1(x) * (1.0 + scale_msa), cos, sin)
            x = x + mx.tanh(gate_msa) * self.attention_norm2(a)
            return x + mx.tanh(gate_mlp) * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp)))
        x = x + self.attention_norm2(self.attention(self.attention_norm1(x), cos, sin))
        return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))


class FinalLayer(nn.Module):
    def __init__(self, dim, out_ch):
        super().__init__()
        self.linear = nn.Linear(dim, out_ch)
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(min(dim, ADALN_EMBED_DIM), dim)]

    def __call__(self, x, c):
        scale = 1.0 + self.adaLN_modulation[1](nn.silu(c))
        return self.linear(mx.fast.layer_norm(x, None, None, 1e-6) * scale[:, None, :])


class DiT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.get("alignment_padding_mode") != "zero_masked" or cfg["all_patch_size"] != [2] or cfg["all_f_patch_size"] != [1]:
            raise ValueError("unexpected Ming-Image transformer config")
        dim, n_heads, eps = cfg["dim"], cfg["n_heads"], cfg["norm_eps"]
        self.patch, self.in_channels = 2, cfg["in_channels"]
        self.t_scale = cfg.get("t_scale", 1000.0)
        self.axes_dims, self.theta = cfg["axes_dims"], cfg.get("rope_theta", 256.0)
        pdim = self.patch * self.patch * self.in_channels
        self.all_x_embedder = {"2-1": nn.Linear(pdim, dim)}
        self.all_final_layer = {"2-1": FinalLayer(dim, pdim)}
        n_ref = cfg.get("n_refiner_layers", 2)
        self.noise_refiner = [TransformerBlock(dim, n_heads, eps, True) for _ in range(n_ref)]
        self.context_refiner = [TransformerBlock(dim, n_heads, eps, False) for _ in range(n_ref)]
        self.t_embedder = TimestepEmbedder(min(dim, ADALN_EMBED_DIM), 1024)
        self.cap_embedder = [RMSNorm(cfg["cap_feat_dim"], eps), nn.Linear(cfg["cap_feat_dim"], dim)]
        self.layers = [TransformerBlock(dim, n_heads, eps, True) for _ in range(cfg["n_layers"])]
        self._rope_cache = {}

    @property
    def dtype(self):
        return self.all_x_embedder["2-1"].weight.dtype

    def caption(self, cond, cond2):
        """cond [1, 256, 2560] (connector), cond2 [1, T, 3840] (directvlm) -> the refined caption:
        (tokens [1, C, dim], cos, sin, C padded to a multiple of 32)."""
        c = self.cap_embedder[1](self.cap_embedder[0](cond.astype(self.dtype)))
        c = mx.concatenate([c, cond2.astype(self.dtype)], axis=1)
        n = c.shape[1]
        pos = np.stack([np.arange(1, n + 1), np.zeros(n), np.zeros(n)], -1).astype(np.int64)
        cos, sin = rope_cos_sin(pos, self.axes_dims, self.theta)
        for layer in self.context_refiner:
            c = layer(c, cos, sin)
        mx.eval(c)
        return c, cos, sin, n + (-n) % SEQ_MULTI_OF

    def _image_rope(self, frames, ht, wt, start):
        key = (frames, ht, wt, start)
        if key not in self._rope_cache:
            ff, hh, ww = np.meshgrid(np.arange(frames), np.arange(ht), np.arange(wt), indexing="ij")
            pos = np.stack([ff.ravel() + start, hh.ravel(), ww.ravel()], -1)
            if len(self._rope_cache) > 32:
                self._rope_cache.clear()
            self._rope_cache[key] = rope_cos_sin(pos, self.axes_dims, self.theta)
        return self._rope_cache[key]

    def __call__(self, latent, sigma, caption, ref=None):
        """latent [1, 16, H, W] float32 at noise level sigma, caption: caption()'s result, ref: an
        edit's reference latent [1, 16, H, W] or None -> the velocity [1, 16, H, W] float32 as the
        sampler steps it (dx/dsigma)."""
        p, C = self.patch, self.in_channels
        _, _, H, W = latent.shape
        ht, wt = H // p, W // p
        frames = [latent] if ref is None else [latent, ref]
        patches = lambda f: f.reshape(1, C, ht, p, wt, p).transpose(0, 2, 4, 3, 5, 1).reshape(1, ht * wt, p * p * C)
        x = mx.concatenate([patches(f) for f in frames], axis=1).astype(self.dtype)
        c, ccos, csin, cap_padded = caption
        xcos, xsin = self._image_rope(len(frames), ht, wt, cap_padded + 1)
        adaln = self.t_embedder(mx.array([(1.0 - sigma) * self.t_scale], mx.float32)).astype(self.dtype)
        x = self.all_x_embedder["2-1"](x)
        for layer in self.noise_refiner:
            x = layer(x, xcos, xsin, adaln)
        u = mx.concatenate([x, c], axis=1)
        cos, sin = mx.concatenate([xcos, ccos], 0), mx.concatenate([xsin, csin], 0)
        for layer in self.layers:
            u = layer(u, cos, sin, adaln)
        u = self.all_final_layer["2-1"](u[:, :ht * wt], adaln).astype(mx.float32)  # frame 0
        u = u.reshape(1, ht, wt, p, p, C).transpose(0, 5, 1, 3, 2, 4).reshape(1, C, H, W)
        return -u
