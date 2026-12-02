# From amarck/Ming-Image-0.2-Design-MLX (huggingface.co/amarck/Ming-Image-0.2-Design-MLX, MIT;
# see ming_mlx/__init__.py), unchanged but for this note.
"""Condition path between the LLM and the DiT, in MLX.

Upstream (modeling_bailingmm2.get_condition_embeds_for_image_gen):
  hidden[-1] at query-token rows -> proj_in -> connector (Qwen2, causal flag
  disabled, all-ones additive mask => full bidirectional attention, positions
  0..N-1) -> final-norm hidden -> proj_out [-> l2 normalize if connector_norm]
  => cond_embeds (DiT caption stream 1)
  concat(hidden[l] for l in selected_hidden_states_layers) at prompt rows
  -> RMSNorm -> Linear  => cond_embeds_2 (DiT caption stream 2, "directvlm")
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class Qwen2Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg["hidden_size"]
        self.nh, self.nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = D // self.nh
        self.q_proj = nn.Linear(D, self.nh * self.hd, bias=True)
        self.k_proj = nn.Linear(D, self.nkv * self.hd, bias=True)
        self.v_proj = nn.Linear(D, self.nkv * self.hd, bias=True)
        self.o_proj = nn.Linear(self.nh * self.hd, D, bias=False)
        self.rope = nn.RoPE(self.hd, traditional=False, base=cfg["rope_theta"])

    def __call__(self, x):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.nkv, self.hd).transpose(0, 2, 1, 3)
        q, k = self.rope(q), self.rope(k)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd**-0.5, mask=None)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class Qwen2MLP(nn.Module):
    def __init__(self, D, I):
        super().__init__()
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = Qwen2Attention(cfg)
        self.mlp = Qwen2MLP(cfg["hidden_size"], cfg["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])

    def __call__(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2Encoder(nn.Module):
    """Qwen2 decoder stack used bidirectionally (no lm_head needed)."""

    def __init__(self, cfg):
        super().__init__()
        self.layers = [Qwen2Layer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class Conditioner(nn.Module):
    def __init__(self, llm_hidden, connector_cfg, mlp_cfg):
        super().__init__()
        self.mlp_cfg = mlp_cfg
        self.scales = mlp_cfg.get("img_gen_scales", [4, 8, 16])
        cdim = connector_cfg["hidden_size"]
        out_dim = mlp_cfg.get("diffusion_c_input_dim", 2048)
        self.query_tokens = {f"{s}x{s}": mx.zeros((s * s, llm_hidden)) for s in self.scales}
        self.proj_in = nn.Linear(llm_hidden, cdim)
        self.connector = Qwen2Encoder(connector_cfg)
        self.proj_out = nn.Linear(cdim, out_dim)
        self.connector_norm = mlp_cfg.get("connector_norm", True)
        self.use_directvlm = mlp_cfg.get("use_vlm_directvlm_condition", False)
        self.selected = mlp_cfg.get("selected_hidden_states_layers")
        if self.use_directvlm:
            n = len(self.selected) if self.selected else 1
            self.proj_directvlm = [nn.RMSNorm(llm_hidden * n, eps=1e-5),
                                   nn.Linear(llm_hidden * n, mlp_cfg["diffusion_inner_dim"])]

    def all_query_tokens(self):
        return mx.concatenate([self.query_tokens[f"{s}x{s}"] for s in self.scales], axis=0)

    def keep_layers(self, n_layers):
        ks = {n_layers}
        if self.use_directvlm and self.selected:
            ks |= set(self.selected)
        return ks

    def __call__(self, hidden: dict, n_layers: int, gen_rows: mx.array, n_text: int):
        """hidden: {layer: [1, L, D]}; gen_rows: indices of the LAST scale's
        query tokens; n_text: number of prompt tokens (directvlm rows)."""
        last = hidden[n_layers]
        q = last[:, gen_rows]
        x = self.proj_in(q)
        x = self.connector(x)
        cond = self.proj_out(x)
        if self.connector_norm:
            cond = cond / mx.maximum(mx.linalg.norm(cond.astype(mx.float32), axis=-1, keepdims=True), 1e-12).astype(cond.dtype)
        cond2 = None
        if self.use_directvlm:
            layers = self.selected if self.selected else [n_layers]
            h = mx.concatenate([hidden[i][:, :n_text] for i in layers], axis=-1)
            cond2 = self.proj_directvlm[1](self.proj_directvlm[0](h))
        return cond, cond2
