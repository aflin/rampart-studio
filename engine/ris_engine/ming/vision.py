"""Ming-Image's vision encoder, for edits: the Qwen2.5-VL vision transformer (32 blocks of width
1280, window attention but in blocks 7, 15, 23 and 31, 2x2 patch merging) and Ming's projection
into the LLM, adapted from inclusionAI/Ming-Image qwen2_5_vit.py, image_processing_bailingmm2.py
and modeling_bailingmm2.py (MIT).

The image is resized as Ming's processor does (to about 451584 pixels, sides multiples of 28);
each 28x28 square becomes one LLM token of 2048, normalized to unit length.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .common import linear, rms_norm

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
    return torch.from_numpy(np.ascontiguousarray(a)), (gh, gw)


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Block(nn.Module):
    def __init__(self, ck, i):
        super().__init__()
        p = f"vision.blocks.{i}"
        self.qkv, self.proj = ck.linear(p + ".attn.qkv"), ck.linear(p + ".attn.proj")
        self.gate, self.up, self.down = (ck.linear(f"{p}.mlp.{n}_proj") for n in ("gate", "up", "down"))
        self.register_buffer("norm1", ck.tensor(p + ".norm1.weight", torch.bfloat16))
        self.register_buffer("norm2", ck.tensor(p + ".norm2.weight", torch.bfloat16))

    def forward(self, x, cos, sin, segments):
        n = x.shape[0]
        q, k, v = linear(self.qkv, rms_norm(x, self.norm1, 1e-6)).view(n, 3, HEADS, HEAD_DIM).unbind(1)
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(v.dtype)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(v.dtype)
        o = torch.empty_like(q)
        for a, b in segments:  # attention within each window (or the whole image)
            o[a:b] = F.scaled_dot_product_attention(q[a:b].transpose(0, 1), k[a:b].transpose(0, 1),
                                                    v[a:b].transpose(0, 1)).transpose(0, 1)
        x = x + linear(self.proj, o.reshape(n, WIDTH))
        h = rms_norm(x, self.norm2, 1e-6)
        return x + linear(self.down, F.silu(linear(self.gate, h)) * linear(self.up, h))


class MingVision(nn.Module):
    def __init__(self, ck):
        super().__init__()
        self.register_buffer("patch_embed", ck.tensor("vision.patch_embed.proj.weight", torch.bfloat16).reshape(WIDTH, -1))
        self.blocks = nn.ModuleList(Block(ck, i) for i in range(DEPTH))
        self.register_buffer("merger_norm", ck.tensor("vision.merger.ln_q.weight", torch.bfloat16))
        self.merger0, self.merger2 = ck.linear("vision.merger.mlp.0"), ck.linear("vision.merger.mlp.2")
        self.proj0, self.proj2 = ck.linear("linear_proj.0"), ck.linear("linear_proj.2")

    @staticmethod
    def _windows(gh, gw):
        """Qwen2.5-VL's window order of the merged tokens and the windows' bounds in patches."""
        lh, lw = gh // MERGE, gw // MERGE
        index = torch.arange(lh * lw).reshape(lh, lw)
        pad_h, pad_w = WINDOW - lh % WINDOW, WINDOW - lw % WINDOW
        padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        nh, nw = (lh + pad_h) // WINDOW, (lw + pad_w) // WINDOW
        padded = padded.reshape(nh, WINDOW, nw, WINDOW).permute(0, 2, 1, 3).reshape(nh * nw, WINDOW * WINDOW)
        sizes = (padded != -100).sum(1)
        order = padded.reshape(-1)
        order = order[order != -100]
        bounds = (sizes.cumsum(0) * MERGE * MERGE).tolist()
        segments = [(a, b) for a, b in zip([0] + bounds[:-1], bounds) if b > a]
        return order, segments

    @torch.no_grad()
    def forward(self, image):
        """PIL image -> (tokens (lh*lw, 2048) bf16, unit length, (lh, lw)) on this module's device"""
        patches, (gh, gw) = preprocess(image)
        device = self.patch_embed.device
        x = patches.to(device, torch.bfloat16) @ self.patch_embed.t()  # the 3D convolution, stride = kernel
        # 2D rotary positions per patch, in merge order (each 2x2 group consecutive)
        hpos = torch.arange(gh).unsqueeze(1).expand(-1, gw).reshape(gh // MERGE, MERGE, gw // MERGE, MERGE).permute(0, 2, 1, 3).flatten()
        wpos = torch.arange(gw).unsqueeze(0).expand(gh, -1).reshape(gh // MERGE, MERGE, gw // MERGE, MERGE).permute(0, 2, 1, 3).flatten()
        inv = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM // 2, 2, dtype=torch.float32) / (HEAD_DIM // 2)))
        table = torch.outer(torch.arange(max(gh, gw), dtype=torch.float32), inv)
        freqs = torch.cat([table[hpos], table[wpos]], dim=-1)  # (gh*gw, 40)
        order, windows = self._windows(gh, gw)
        unit = MERGE * MERGE
        n = gh * gw
        x = x.reshape(n // unit, unit, -1)[order.to(device)].reshape(n, -1)
        freqs = freqs.reshape(n // unit, unit, -1)[order].reshape(n, -1).to(device)
        emb = torch.cat([freqs, freqs], dim=-1)[:, None]  # (n, 1, 80)
        cos, sin = emb.cos(), emb.sin()
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, [(0, n)] if i in FULL_ATTENTION else windows)
        x = rms_norm(x, self.merger_norm, 1e-6).reshape(-1, WIDTH * unit)
        x = linear(self.merger2, F.gelu(linear(self.merger0, x)))
        x = x[torch.argsort(order).to(device)]
        x = linear(self.proj2, F.gelu(linear(self.proj0, x)))
        return F.normalize(x.float(), dim=-1).to(torch.bfloat16), (gh // MERGE, gw // MERGE)
