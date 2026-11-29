"""Loading Comfy-Org's INT8 "convrot" checkpoints: per-row scaled INT8 weights rotated in groups
of 256 (the same format as the Klein INT8 DiT, int8.py), next to plain bf16 tensors."""

import json

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from ..int8 import Int8Linear, kitchen


def read_quant(f, name):
    """The comfy_quant metadata of an INT8 weight, checked to be the format the kernels take."""
    raw = f.get_tensor(name + ".comfy_quant")
    q = json.loads(bytes(raw.tolist()).decode())
    if q.get("format") != "int8_tensorwise" or not q.get("convrot") or q.get("convrot_groupsize") != 256:
        raise ValueError(f"{name}: unsupported quantization {q}")
    return q


class Checkpoint:
    """A safetensors file, read tensor by tensor (the text encoder is 19.5 GB)."""

    def __init__(self, path):
        self.f = safe_open(path, "pt", device="cpu")
        self.keys = set(self.f.keys())

    def tensor(self, name, dtype=None):
        t = self.f.get_tensor(name)
        return t.to(dtype) if dtype is not None else t

    def has(self, name):
        return name in self.keys

    def linear(self, name, bias=None):
        """An INT8 weight as an Int8Linear, or a bf16 one as an nn.Linear."""
        if self.has(name + ".weight_scale"):
            read_quant(self.f, name)
            w = self.tensor(name + ".weight")
            layer = Int8Linear(w.shape[1], w.shape[0])
            layer.weight, layer.weight_scale = w, self.tensor(name + ".weight_scale")
            # a buffer, so that .to(device) moves it with the weights
            layer.register_buffer("bias", self.tensor(name + ".bias", torch.bfloat16) if self.has(name + ".bias") else None)
            return layer
        w = self.tensor(name + ".weight", torch.bfloat16)
        has_bias = self.has(name + ".bias")
        layer = nn.Linear(w.shape[1], w.shape[0], bias=has_bias, dtype=torch.bfloat16, device="meta")
        layer.weight = nn.Parameter(w, requires_grad=False)
        if has_bias:
            layer.bias = nn.Parameter(self.tensor(name + ".bias", torch.bfloat16), requires_grad=False)
        return layer


def int8_forward(layer, x):
    """x (..., in) through an Int8Linear that may carry a bias."""
    shape = x.shape
    y = layer(x.reshape(-1, shape[-1]).to(torch.bfloat16))
    if getattr(layer, "bias", None) is not None:
        y = y + layer.bias
    return y.reshape(*shape[:-1], y.shape[-1])


def linear(layer, x):
    if isinstance(layer, Int8Linear):
        return int8_forward(layer, x)
    return F.linear(x.to(layer.weight.dtype), layer.weight, layer.bias)


def rms_norm(x, weight, eps):
    """RMSNorm computed in float32, then scaled by the bf16 weight (as diffusers and HF do)."""
    y = F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(weight.dtype)
    return y * weight


__all__ = ["Checkpoint", "int8_forward", "linear", "rms_norm", "kitchen"]
