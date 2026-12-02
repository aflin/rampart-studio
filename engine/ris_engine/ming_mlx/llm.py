# From amarck/Ming-Image-0.2-Design-MLX (huggingface.co/amarck/Ming-Image-0.2-Design-MLX, MIT;
# see ming_mlx/__init__.py), unchanged but for this note.
"""BailingMoeV2 "lite" text encoder (Ming MLLM backbone) in MLX.

Only the encode path used by text-to-image: a single causal forward over the
prompt + learned query tokens, returning selected hidden states. Differences
from mlx-lm's ``bailing_moe`` that this model needs:

* MultiRouter: tokens at ``image_patch_token`` positions (the learned query
  tokens) are routed by ``image_gate``; all other tokens use ``gate``.
* video_rope: 3D (t, h, w) position ids; rotary dims interleave h/w and keep
  t for the last 8 frequency pairs of each half (see apply_3d_rotary_pos_emb).
* rotary on the first ``head_dim * partial_rotary_factor`` dims (rotate-half).

Precision mirrors the PyTorch bf16 path: RMSNorm statistics in fp32, router
logits/sigmoid in fp32, cos/sin computed in fp32 and cast to bf16, attention
softmax in fp32.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from .switch import SwitchGLU


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        # torch: weight * (x.float() * rsqrt(mean(x^2)+eps)).to(input_dtype)
        return mx.fast.rms_norm(x, self.weight, self.eps)


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Gate(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = mx.zeros((cfg["num_experts"], cfg["hidden_size"]))
        self.expert_bias = mx.zeros((cfg["num_experts"],))
        self.top_k = cfg["num_experts_per_tok"]
        self.n_group = cfg["n_group"]
        self.topk_group = cfg["topk_group"]
        self.scale = cfg["routed_scaling_factor"]

    def __call__(self, x):
        """x: [N, D] -> (idx [N, k] uint32, weight [N, k] float32)."""
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        s = scores + self.expert_bias.astype(mx.float32)
        N, E = s.shape
        g = s.reshape(N, self.n_group, E // self.n_group)
        gscore = mx.sum(mx.topk(g, 2, axis=-1), axis=-1)  # [N, n_group]
        # keep top `topk_group` groups
        drop = mx.argpartition(gscore, kth=self.n_group - self.topk_group - 1, axis=-1)[..., : self.n_group - self.topk_group]
        keep = mx.ones_like(gscore)
        keep = mx.put_along_axis(keep, drop, mx.zeros_like(drop, dtype=keep.dtype), axis=-1)
        masked = mx.where(mx.repeat(keep, E // self.n_group, axis=-1) > 0, s, -mx.inf)
        idx = mx.argpartition(-masked, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        w = mx.take_along_axis(scores, idx, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * self.scale
        return idx.astype(mx.uint32), w


class SparseMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, I = cfg["hidden_size"], cfg["moe_intermediate_size"]
        self.gate = Gate(cfg)
        self.image_gate = Gate(cfg)
        self.switch_mlp = SwitchGLU(D, I, cfg["num_experts"])
        self.shared_experts = MLP(D, I * cfg["num_shared_experts"])

    def __call__(self, x, image_mask):
        B, L, D = x.shape
        xf = x.reshape(-1, D)
        idx, w = self.gate(xf)
        if image_mask is not None:
            iidx, iw = self.image_gate(xf)
            m = image_mask.reshape(-1, 1)
            idx = mx.where(m, iidx, idx)
            w = mx.where(m, iw, w)
        y = self.switch_mlp(xf, idx)  # [N, k, D] (bf16)
        # torch: (expert_out.to(weight dtype=fp32... type_as(logits)) * w).sum -> new_x dtype
        y = (y.astype(mx.float32) * w[..., None]).sum(axis=1).astype(x.dtype)
        return y.reshape(B, L, D) + self.shared_experts(x)


def rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg["hidden_size"]
        self.nh, self.nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim") or D // self.nh
        self.query_key_value = nn.Linear(D, (self.nh + 2 * self.nkv) * self.hd, bias=cfg.get("use_qkv_bias", False))
        self.dense = nn.Linear(self.nh * self.hd, D, bias=cfg.get("use_bias", False))
        self.q_norm = RMSNorm(self.hd, cfg["rms_norm_eps"])
        self.k_norm = RMSNorm(self.hd, cfg["rms_norm_eps"])

    def __call__(self, x, cos, sin, mask):
        B, L, _ = x.shape
        qkv = self.query_key_value(x).reshape(B, L, self.nh + 2 * self.nkv, self.hd)
        q, k, v = mx.split(qkv, [self.nh, self.nh + self.nkv], axis=2)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        rd = cos.shape[-1]
        c, s = cos[:, None], sin[:, None]
        q = mx.concatenate([q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]], axis=-1)
        k = mx.concatenate([k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]], axis=-1)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd**-0.5, mask=mask)
        return self.dense(o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, idx):
        super().__init__()
        self.attention = Attention(cfg)
        self.mlp = SparseMoE(cfg) if idx >= cfg["first_k_dense_replace"] else MLP(cfg["hidden_size"], cfg["intermediate_size"])
        self.is_moe = idx >= cfg["first_k_dense_replace"]
        self.input_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def __call__(self, x, cos, sin, mask, image_mask):
        x = x + self.attention(self.input_layernorm(x), cos, sin, mask)
        h = self.post_attention_layernorm(x)
        h = self.mlp(h, image_mask) if self.is_moe else self.mlp(h)
        return x + h


def video_rope_cos_sin(pos3: np.ndarray, cfg, dtype=mx.bfloat16):
    """pos3: [3, L] (t, h, w). Returns cos/sin [1, L, rotary_dim] in `dtype`."""
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    rd = int(hd * cfg.get("partial_rotary_factor", 1.0))
    theta = cfg["rope_theta"]
    inv = 1.0 / (theta ** (np.arange(0, rd, 2, dtype=np.int64).astype(np.float32) / rd))  # [rd/2] fp32
    # axis for each of the rd/2 frequencies (mrope_section [8, 12, 12], video_rope)
    t_sec, hw = 8, 24
    half = rd // 2
    axis = np.empty(half, np.int64)
    for j in range(half):
        axis[j] = (1 if j % 2 == 0 else 2) if j < hw else 0
    assert hw + t_sec == half, (hw, t_sec, half)
    freqs = pos3.astype(np.float32)[:, :, None] * inv[None, None, :]  # [3, L, half] fp32
    f = freqs[axis, :, np.arange(half)].T  # [L, half]
    emb = np.concatenate([f, f], axis=-1)
    cos = mx.array(np.cos(emb))[None].astype(dtype)
    sin = mx.array(np.sin(emb))[None].astype(dtype)
    return cos, sin


def t_scale_rope_index(input_ids: np.ndarray, cfg, image_grid_thw, scale_factor=2.0):
    """Port of get_t_scale_rope_index for one sequence (no padding, images only)."""
    sms = cfg["spatial_merge_size"]
    img_tok, img_start = cfg["image_patch_token"], cfg["image_start_token"]
    ids = input_ids.tolist()
    starts = [i for i, t in enumerate(ids) if t == img_start]
    n_img = sum(1 for i in starts if i + 1 < len(ids) and ids[i + 1] == img_tok)
    parts, st, gi = [], 0, 0
    for _ in range(n_img):
        ed = ids.index(img_tok, st)
        t, h, w = image_grid_thw[gi]
        gi += 1
        gt, gh, gw = int(t), int(h) // sms, int(w) // sms
        text_len = ed - st
        st_idx = parts[-1][0].max() + 1 if parts else 0
        parts.append(np.broadcast_to(np.arange(text_len) + st_idx, (3, text_len)))
        ti = np.repeat(np.arange(gt), gh * gw)
        hi = np.tile(np.repeat(np.arange(gh), gw), gt) - (gh - 1) // 2
        wi = np.tile(np.arange(gw), gt * gh) - (gw - 1) // 2
        ti = ti * scale_factor + text_len + st_idx
        parts.append(np.stack([ti, hi + ti, wi + ti]))
        st = ed + gt * gh * gw
    if st < len(ids):
        st_idx = parts[-1][0].max() + 1 if parts else 0
        n = len(ids) - st
        parts.append(np.broadcast_to(np.arange(n) + st_idx, (3, n)))
    return np.concatenate(parts, axis=1).astype(np.int64)


class BailingLLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.word_embeddings = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = [DecoderLayer(cfg, i) for i in range(cfg["num_hidden_layers"])]
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def __call__(self, inputs_embeds, pos3, image_mask, keep_layers=()):
        """Returns dict {layer_index: hidden}; index L == final normed output
        (HF output_hidden_states convention: hs[i] is the input of layer i)."""
        L = inputs_embeds.shape[1]
        cos, sin = video_rope_cos_sin(pos3, self.cfg, inputs_embeds.dtype)
        mask = "causal"
        out = {}
        h = inputs_embeds
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            if i in keep_layers:
                out[i] = h
            h = layer(h, cos, sin, mask, image_mask)
        if n in keep_layers:
            out[n] = self.norm(h)
        return out
