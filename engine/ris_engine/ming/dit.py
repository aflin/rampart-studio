"""Ming-Image's diffusion transformer: the Z-Image design (6B: 30 single-stream layers of width
3840, two "noise refiner" layers for the image tokens and two "context refiner" layers for the
caption), adapted from inclusionAI/Ming-Image diffusion/transformer.py (MIT).

The caption is the connector's 256 tokens (through cap_embedder) followed by the LLM's own text
features (already 3840 wide).  An edit's reference image joins the target as a second frame of
image tokens.  Both streams are padded to multiples of 32 in the reference code and the padding
masked out of attention; here it is left out, which is the same, but the positions keep it.
The context refiner does not depend on the timestep, so a caption is refined once (caption()).
Several images at the same noise level (a preview set) take one pass: their sequences are packed
into one, each attending to itself only, so the weights are read (or streamed) once per step.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..stream import WeightStream, spread, tensor_bytes
from .common import linear, rms_norm

DIM, HEADS, HEAD_DIM = 3840, 30, 128
LAYERS, REFINERS = 30, 2
PATCH, CHANNELS = 2, 16
AXES_DIMS, AXES_LENS, THETA = (32, 48, 48), (20480, 512, 512), 256.0
NORM_EPS = 1e-5
SEQ_MULTI_OF = 32


def pad_len(n):
    return n + (-n) % SEQ_MULTI_OF


class Rope:
    """Complex rotations per position (axis0, axis1, axis2): 16 + 24 + 24 frequencies."""

    def __init__(self, device):
        self.tables = []
        for dim, length in zip(AXES_DIMS, AXES_LENS):
            freqs = 1.0 / (THETA ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
            angles = torch.outer(torch.arange(length, dtype=torch.float64), freqs).float()
            self.tables.append(torch.polar(torch.ones_like(angles), angles).to(device))

    def __call__(self, ids):
        """ids (L, 3) long -> (L, 64) complex64"""
        return torch.cat([table[ids[:, i]] for i, table in enumerate(self.tables)], dim=-1)


SLICE = 8192  # tokens computed at once where each stands alone (all but the attention itself): a 4 MP edit has 33,000,
              # whose feed-forward at once took more than the 2.5 GB kept for activations.  A 1 MP image fits in one


def slices(n):
    return [slice(a, min(a + SLICE, n)) for a in range(0, n, SLICE)]


def grid(f, h, w, start, device):
    """(f*h*w, 3) positions: axis 0 from start + frame, axes 1-2 the row and column."""
    ff, hh, ww = torch.meshgrid(torch.arange(f, device=device), torch.arange(h, device=device),
                                torch.arange(w, device=device), indexing="ij")
    return torch.stack([ff + start, hh, ww], dim=-1).reshape(-1, 3)


def rotate(x, freqs):
    """x (L, H, 128) bf16, rotated pairwise by freqs (L, 64) complex"""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs[:, None]).flatten(2).type_as(x)


class Block(nn.Module):
    """A transformer layer; modulated (timestep-dependent) unless it is a context refiner."""

    def __init__(self, ck, prefix, modulated=True):
        super().__init__()
        self.qkv = ck.linear(prefix + ".attention.qkv")
        self.out = ck.linear(prefix + ".attention.out")
        self.w1, self.w2, self.w3 = (ck.linear(f"{prefix}.feed_forward.{w}") for w in ("w1", "w2", "w3"))
        for name in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
            self.register_buffer(name, ck.tensor(f"{prefix}.{name}.weight", torch.bfloat16))
        self.register_buffer("q_norm", ck.tensor(prefix + ".attention.q_norm.weight", torch.bfloat16))
        self.register_buffer("k_norm", ck.tensor(prefix + ".attention.k_norm.weight", torch.bfloat16))
        self.modulation = ck.linear(prefix + ".adaLN_modulation.0") if modulated else None

    def attention(self, x, freqs, segments):
        """segments: [(start, end)] of the packed samples, each attending to itself only"""
        n = x.shape[0]
        q, k, v = (torch.empty((n, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=x.device) for _ in range(3))
        for s in slices(n):
            qs, ks, vs = linear(self.qkv, x[s]).view(-1, 3, HEADS, HEAD_DIM).unbind(1)
            q[s] = rotate(rms_norm(qs, self.q_norm, 1e-5), freqs[s])
            k[s] = rotate(rms_norm(ks, self.k_norm, 1e-5), freqs[s])
            v[s] = vs
        del x
        o = torch.empty_like(q)
        for a, b in segments:
            o[a:b] = F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], k[a:b].transpose(0, 1)[None],
                                                    v[a:b].transpose(0, 1)[None])[0].transpose(0, 1)
        del q, k, v
        return torch.cat([linear(self.out, o[s].reshape(-1, DIM)) for s in slices(n)])

    def ffn(self, x):
        return linear(self.w2, F.silu(linear(self.w1, x)) * linear(self.w3, x))

    def forward(self, x, freqs, t_emb=None, segments=None):
        """x (L, DIM) bf16, packed samples (segments; default one); t_emb (256,) bf16 for a modulated layer."""
        segments = segments or [(0, x.shape[0])]
        scale_msa = gate_msa = scale_mlp = gate_mlp = None
        if self.modulation is not None:
            scale_msa, gate_msa, scale_mlp, gate_mlp = linear(self.modulation, t_emb[None])[0].chunk(4)

        def scaled(y, scale):
            return y if scale is None else y * (1.0 + scale)

        def gated(gate, y):
            return y if gate is None else gate.tanh() * y

        n = x.shape[0]
        a = self.attention(torch.cat([scaled(rms_norm(x[s], self.attention_norm1, NORM_EPS), scale_msa) for s in slices(n)]), freqs, segments)
        out = torch.empty_like(x)
        for s in slices(n):
            y = x[s] + gated(gate_msa, rms_norm(a[s], self.attention_norm2, NORM_EPS))
            f = self.ffn(scaled(rms_norm(y, self.ffn_norm1, NORM_EPS), scale_mlp))
            out[s] = y + gated(gate_mlp, rms_norm(f, self.ffn_norm2, NORM_EPS))
        return out


class MingDiT(nn.Module):
    def __init__(self, ck):
        super().__init__()
        self.x_embedder = ck.linear("x_embedder")
        self.t_mlp0, self.t_mlp2 = ck.linear("t_embedder.mlp.0"), ck.linear("t_embedder.mlp.2")
        self.register_buffer("cap_norm", ck.tensor("cap_embedder.0.weight", torch.bfloat16))
        self.cap_linear = ck.linear("cap_embedder.1")
        self.final_mod = ck.linear("final_layer.adaLN_modulation.1")
        self.final_linear = ck.linear("final_layer.linear")
        self.noise_refiner = nn.ModuleList(Block(ck, f"noise_refiner.{i}") for i in range(REFINERS))
        self.context_refiner = nn.ModuleList(Block(ck, f"context_refiner.{i}", modulated=False) for i in range(REFINERS))
        self.layers = nn.ModuleList(Block(ck, f"layers.{i}") for i in range(LAYERS))
        self.rope = None
        self.layer_stream = None

    @property
    def layer_bytes(self):
        return tensor_bytes(self.layers[0])

    def place(self, device, resident):
        """Move to the GPU with `resident` of the 30 layers' weights kept there; the others stream
        from pinned CPU memory during each step, spread through the pass so their copies overlap
        with the resident layers' computation."""
        streamed = spread(list(self.layers), LAYERS - resident)
        self.layer_stream = WeightStream(streamed, device) if streamed else None  # takes their weights
        return self.to(device)

    def _rope(self, ids):
        if self.rope is None or self.rope.tables[0].device != ids.device:
            self.rope = Rope(ids.device)
        return self.rope(ids)

    def timestep(self, t):
        """t: 1 - sigma (0 noise .. 1 clean) -> (256,) bf16"""
        half = 128
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=self.cap_norm.device) / half)
        args = torch.tensor([t * 1000.0], device=freqs.device)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(torch.bfloat16)
        return linear(self.t_mlp2, F.silu(linear(self.t_mlp0, emb)))[0]

    def caption(self, connector_feats, text_feats):
        """The refined caption: (C, DIM) bf16 tokens and their padded length (for positions).
        connector_feats (256, 2560), text_feats (T, 3840)."""
        cap = linear(self.cap_linear, rms_norm(connector_feats.to(torch.bfloat16), self.cap_norm, NORM_EPS))
        cap = torch.cat([cap, text_feats.to(torch.bfloat16)], dim=0)
        n = cap.shape[0]
        ids = grid(n, 1, 1, 1, cap.device)
        freqs = self._rope(ids)
        for block in self.context_refiner:
            cap = block(cap, freqs)
        return cap, pad_len(n)

    def forward(self, latent, sigma, caption, ref=None):
        """latent (16, H, W) float32 (H, W in latent pixels), sigma: its noise level,
        caption: caption()'s result, ref: an edit's reference latent (16, H, W) or None.
        -> the velocity (16, H, W) float32 as the sampler steps it (dx/dsigma)."""
        return self.forward_batch([latent], sigma, [caption], [ref])[0]

    def forward_batch(self, latents, sigma, captions, refs):
        """Several images at one noise level in one pass (forward()'s arguments, as lists)."""
        t_emb = self.timestep(1.0 - sigma)
        xs, img_freqs, shapes = [], [], []
        for latent, (cap, cap_padded), ref in zip(latents, captions, refs):
            frames = latent[:, None] if ref is None else torch.stack([latent, ref], dim=1)  # (16, F, H, W)
            c, f, h, w = frames.shape
            ht, wt = h // PATCH, w // PATCH
            xs.append(frames.view(c, f, ht, PATCH, wt, PATCH).permute(1, 2, 4, 3, 5, 0)
                      .reshape(f * ht * wt, PATCH * PATCH * c).to(torch.bfloat16))
            img_freqs.append(self._rope(grid(f, ht, wt, cap_padded + 1, latent.device)))
            shapes.append((c, h, w, ht, wt))
        bounds = lambda lengths: [(sum(lengths[:k]), sum(lengths[:k + 1])) for k in range(len(lengths))]
        # the image tokens alone through the noise refiner
        x = linear(self.x_embedder, torch.cat(xs))
        img_segments = bounds([t.shape[0] for t in xs])
        freqs = torch.cat(img_freqs)
        for block in self.noise_refiner:
            x = block(x, freqs, t_emb, img_segments)
        # then each image with its caption
        parts, part_freqs = [], []
        for (a, b), (cap, _), f in zip(img_segments, captions, img_freqs):
            parts += [x[a:b], cap]
            part_freqs += [f, self._rope(grid(cap.shape[0], 1, 1, 1, x.device))]
        lengths = [(b - a) + cap.shape[0] for (a, b), (cap, _) in zip(img_segments, captions)]
        segments = bounds(lengths)
        u, freqs = torch.cat(parts), torch.cat(part_freqs)
        if self.layer_stream is not None:
            self.layer_stream.start(list(self.layers))
        for block in self.layers:
            u = block(u, freqs, t_emb, segments)
        scale = 1.0 + linear(self.final_mod, F.silu(t_emb)[None])[0]
        out = []
        for (a, _), (c, h, w, ht, wt) in zip(segments, shapes):  # each sample's frame 0
            v = F.layer_norm(u[a:a + ht * wt].float(), (DIM,), eps=1e-6).to(torch.bfloat16) * scale
            v = linear(self.final_linear, v).float().view(ht, wt, PATCH, PATCH, c).permute(4, 0, 2, 1, 3).reshape(c, h, w)
            out.append(-v)
        return out
