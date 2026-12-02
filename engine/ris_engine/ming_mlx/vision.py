"""Ming-Image's vision encoder in MLX, for edits: the Qwen2.5-VL vision transformer (32 blocks of
width 1280, window attention but in blocks 7, 15, 23 and 31, 2x2 patch merging) and Ming's
projection into the LLM, as the CUDA backend's ming/vision.py (adapted from inclusionAI/Ming-Image,
MIT; the preprocessing is the same code).  The image is resized as Ming's processor does (to about 451584 pixels, sides multiples of
28); each 28x28 square becomes one LLM token of 2048, normalized to unit length.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import math

from PIL import Image

PATCH, MERGE, TEMPORAL = 14, 2, 2
FACTOR = PATCH * MERGE  # 28
WIDTH, HEADS, HEAD_DIM = 1280, 16, 80
DEPTH, FULL_ATTENTION = 32, (7, 15, 23, 31)
WINDOW = 112 // MERGE // PATCH  # window side in merged tokens (4)
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def smart_resize(height, width, min_pixels, max_pixels, factor=FACTOR):
    h_bar, w_bar = round(height / factor) * factor, round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar, w_bar = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar, w_bar = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess(image):
    """PIL -> (patches (gh*gw, 1176) float32, (gh, gw)), as fetch_image and the image processor do:
    resized to at most 802816 pixels, then to about 451584, both on the 28-px grid, bicubic."""
    image = image.convert("RGB")
    h, w = smart_resize(image.height, image.width, 4 * 28 * 28, 1024 * 28 * 28)
    image = image.resize((w, h), Image.Resampling.BICUBIC)
    h, w = smart_resize(h, w, 451584, 451584)
    image = image.resize((w, h), Image.Resampling.BICUBIC)
    a = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD  # (h, w, 3)
    a = np.tile(a.transpose(2, 0, 1)[None], (TEMPORAL, 1, 1, 1))  # (2, 3, h, w)
    gh, gw = h // PATCH, w // PATCH
    a = a.reshape(1, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    a = a.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH)
    return np.ascontiguousarray(a), (gh, gw)


def linear(w, b, x):
    return x @ w.T + b if b is not None else x @ w.T


def rotate_half(x):
    a, b = mx.split(x, 2, axis=-1)
    return mx.concatenate([-b, a], axis=-1)


def windows(gh, gw):
    """Qwen2.5-VL's window order of the merged tokens and each patch's window number."""
    lh, lw = gh // MERGE, gw // MERGE
    index = np.arange(lh * lw).reshape(lh, lw)
    pad_h, pad_w = WINDOW - lh % WINDOW, WINDOW - lw % WINDOW
    padded = np.pad(index, ((0, pad_h), (0, pad_w)), constant_values=-100)
    nh, nw = (lh + pad_h) // WINDOW, (lw + pad_w) // WINDOW
    padded = padded.reshape(nh, WINDOW, nw, WINDOW).transpose(0, 2, 1, 3).reshape(nh * nw, WINDOW * WINDOW)
    order = padded.reshape(-1)
    order = order[order != -100]
    sizes = (padded != -100).sum(1)
    window_of = np.repeat(np.arange(len(sizes)), sizes * MERGE * MERGE)  # per patch, in window order
    return order, window_of


class MingVision:
    def __init__(self, weights):
        """weights: the checkpoint's vision.* and linear_proj.* tensors (bf16)"""
        g = lambda k: weights[k]
        self.patch_embed = g("vision.patch_embed.proj.weight").reshape(WIDTH, -1)
        self.blocks = []
        for i in range(DEPTH):
            p = f"vision.blocks.{i}."
            self.blocks.append({n: (g(p + n + ".weight"), weights.get(p + n + ".bias"))
                                for n in ("attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                                          "norm1", "norm2")})
        self.merger_norm = g("vision.merger.ln_q.weight")
        self.merger = [(g(f"vision.merger.mlp.{i}.weight"), g(f"vision.merger.mlp.{i}.bias")) for i in (0, 2)]
        self.proj = [(g(f"linear_proj.{i}.weight"), g(f"linear_proj.{i}.bias")) for i in (0, 2)]

    def arrays(self):
        out = [self.patch_embed, self.merger_norm, *(a for pair in self.merger + self.proj for a in pair)]
        for block in self.blocks:
            out += [a for pair in block.values() for a in pair if a is not None]
        return out

    def _block(self, b, x, cos, sin, mask):
        n = x.shape[0]
        h = mx.fast.rms_norm(x, b["norm1"][0], 1e-6)
        qkv = linear(*b["attn.qkv"], h).reshape(n, 3, HEADS, HEAD_DIM)
        q, k, v = (qkv[:, i].astype(mx.float32) for i in range(3))
        q = (q * cos + rotate_half(q) * sin).astype(x.dtype).transpose(1, 0, 2)[None]
        k = (k * cos + rotate_half(k) * sin).astype(x.dtype).transpose(1, 0, 2)[None]
        v = v.astype(x.dtype).transpose(1, 0, 2)[None]
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD_DIM ** -0.5, mask=mask)
        x = x + linear(*b["attn.proj"], o[0].transpose(1, 0, 2).reshape(n, WIDTH))
        h = mx.fast.rms_norm(x, b["norm2"][0], 1e-6)
        return x + linear(*b["mlp.down_proj"], nn.silu(linear(*b["mlp.gate_proj"], h)) * linear(*b["mlp.up_proj"], h))

    def __call__(self, image):
        """PIL image -> (tokens [lh*lw, 2048] bf16, unit length, (lh, lw))"""
        patches, (gh, gw) = preprocess(image)
        x = mx.array(patches).astype(mx.bfloat16) @ self.patch_embed.T  # the 3D convolution, stride = kernel
        # 2D rotary positions per patch, in merge order (each 2x2 group consecutive)
        hpos = np.repeat(np.arange(gh)[:, None], gw, 1).reshape(gh // MERGE, MERGE, gw // MERGE, MERGE).transpose(0, 2, 1, 3).ravel()
        wpos = np.repeat(np.arange(gw)[None], gh, 0).reshape(gh // MERGE, MERGE, gw // MERGE, MERGE).transpose(0, 2, 1, 3).ravel()
        inv = 1.0 / (10000 ** (np.arange(0, HEAD_DIM // 2, 2, dtype=np.float32) / (HEAD_DIM // 2)))
        table = np.outer(np.arange(max(gh, gw), dtype=np.float32), inv)
        freqs = np.concatenate([table[hpos], table[wpos]], axis=-1)  # (gh*gw, 40)
        order, window_of = windows(gh, gw)
        unit = MERGE * MERGE
        n = gh * gw
        x = x.reshape(n // unit, unit, -1)[mx.array(order)].reshape(n, -1)
        freqs = freqs.reshape(n // unit, unit, -1)[order].reshape(n, -1)
        emb = np.concatenate([freqs, freqs], axis=-1)[:, None]  # (n, 1, 80)
        cos, sin = mx.array(np.cos(emb)), mx.array(np.sin(emb))
        w = mx.array(window_of)
        window_mask = (w[:, None] == w[None, :])[None, None]  # attention within each window
        for i, block in enumerate(self.blocks):
            x = self._block(block, x, cos, sin, None if i in FULL_ATTENTION else window_mask)
            if i % 8 == 7:
                mx.eval(x)
        x = mx.fast.rms_norm(x, self.merger_norm, 1e-6).reshape(-1, WIDTH * unit)
        x = linear(*self.merger[1], nn_gelu(linear(*self.merger[0], x)))
        x = x[mx.array(np.argsort(order))]
        x = linear(*self.proj[1], nn_gelu(linear(*self.proj[0], x)))
        x = x.astype(mx.float32)
        x = x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
        x = x.astype(mx.bfloat16)
        mx.eval(x)
        return x, (gh // MERGE, gw // MERGE)


def nn_gelu(x):
    """exact (erf) GELU, as torch's F.gelu"""
    return x * (1 + mx.erf(x / np.sqrt(2.0))) / 2
