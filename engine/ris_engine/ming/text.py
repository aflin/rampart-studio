"""Ming-Image's conditioning, adapted from inclusionAI/Ming-Image (MIT): modeling_bailingmm2.py
(get_condition_embeds_for_image_gen) and modeling_bailing_moe_v2.py.

The prompt, in Ling's chat format (for an edit, the image first: vision.py's tokens between image
tokens, then the instruction), is followed by an image-start token, 256 query tokens (whose
embeddings are learned) and an image-end token, and run through Ling-mini-2.0: 20 layers, the
first dense, the others a mixture of 256 experts (8 routed per token, plus a shared one; query
tokens use their own router).  Two things go on to the DiT:
  - the query tokens' final states, through proj_in, the 28-layer connector (a Qwen2 stack with
    full attention) and proj_out: 256 tokens of 2560;
  - the prompt tokens' states after layers 5, 12 and 20, concatenated, normalized and projected
    to the DiT's width (proj_directvlm): one token of 3840 per prompt token.

In INT8 the mixture-of-experts layers are 15.7 GB and the connector 1.3 GB.  When the GPU has
room (budget) they stay there; otherwise they stay in pinned CPU memory and pass through the GPU
a layer at a time while prompts are encoded (stream.WeightStream, lazy: its GPU memory is free
for the image steps in between).  A request's prompts (a preview set's four captions) are encoded
together, packed into one sequence in which each attends only to itself, so the weights pass
through once for all of them.  The rest is about 0.1 GB on the GPU.
"""

import json

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from ..stream import WeightStream, tensor_bytes
from .common import kitchen, linear, rms_norm
from .vision import MingVision

HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM = 2048, 20, 16, 4, 128
ROPE_DIM, ROPE_THETA = 64, 600000.0  # partial rotary: the first 64 of 128 dims
EXPERTS, TOP_K, GROUPS, TOP_GROUPS, ROUTED_SCALE = 256, 8, 8, 4, 2.5
EPS = 1e-6
SELECTED_LAYERS = (5, 12, 20)  # hidden_states indices: before layers 5 and 12, and the final norm

IMAGE_PATCH, IMAGE_START, IMAGE_END = 157157, 157158, 157159
SYSTEM = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
QUERY_TOKENS = 256

CONNECTOR_LAYERS, CONNECTOR_HIDDEN, CONNECTOR_HEADS, CONNECTOR_KV = 28, 1536, 12, 2
CONNECTOR_THETA = 1e6


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def llm_rope(pos3, dtype):
    """Ling's "video_rope": positions (3, L) for (t, h, w) -> cos, sin (L, 1, 64), the rotary
    dims taking t, h and w frequencies in the order apply_3d_rotary_pos_emb arranges them."""
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device=pos3.device) / ROPE_DIM))
    freqs = pos3[..., None].float() * inv  # (3, L, 32)
    emb = torch.cat((freqs, freqs), dim=-1)  # (3, L, 64)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
    sections = [24, 8, 24, 8]  # mrope_section [8, 12, 12] -> [8, 24] * 2, reversed (t last)
    index, cs, ss = 0, [], []
    for i, section in enumerate(sections):
        if i % 2 == 0:  # h and w interleaved, one frequency each
            for j in range(section):
                row = 1 if j % 2 == 0 else 2
                cs.append(cos[row, :, index:index + 1])
                ss.append(sin[row, :, index:index + 1])
                index += 1
        else:
            cs.append(cos[0, :, index:index + section])
            ss.append(sin[0, :, index:index + section])
            index += section
    return torch.cat(cs, dim=-1)[:, None], torch.cat(ss, dim=-1)[:, None]


def apply_rope(x, cos, sin):
    """x (L, H, 128): the first 64 dims rotated (rotate_half), the rest unchanged."""
    r, p = x[..., :ROPE_DIM], x[..., ROPE_DIM:]
    return torch.cat([r * cos + rotate_half(r) * sin, p], dim=-1)


def positions(ids, grids):
    """get_t_scale_rope_index (scale_factor 2): each run of image-patch tokens is an image of the
    grid (h, w) given for it in order (an edit's image, then the 1 x 256 query block), its
    positions centred on the grid; text runs count on from there -> (3, L)."""
    parts, st, st_idx = [], 0, 0
    for h, w in grids:
        ed = ids.index(IMAGE_PATCH, st)
        parts.append(torch.arange(ed - st).expand(3, -1) + st_idx)
        t = ed - st + st_idx
        hh = torch.arange(h).view(-1, 1).expand(h, w).flatten() - (h - 1) // 2 + t
        ww = torch.arange(w).view(1, -1).expand(h, w).flatten() - (w - 1) // 2 + t
        parts.append(torch.stack([torch.full((h * w,), t), hh, ww]))
        st, st_idx = ed + h * w, t + 1
    parts.append(torch.arange(len(ids) - st).expand(3, -1) + st_idx)
    return torch.cat(parts, dim=1)


class Attention(nn.Module):
    def __init__(self, ck, prefix):
        super().__init__()
        self.qkv = ck.linear(prefix + ".attention.query_key_value")
        self.dense = ck.linear(prefix + ".attention.dense")
        self.register_buffer("q_norm", ck.tensor(prefix + ".attention.q_norm.weight", torch.bfloat16))
        self.register_buffer("k_norm", ck.tensor(prefix + ".attention.k_norm.weight", torch.bfloat16))

    def forward(self, x, cos, sin, bounds):
        n = x.shape[0]
        qkv = linear(self.qkv, x).view(n, HEADS + 2 * KV_HEADS, HEAD_DIM)
        q, k, v = qkv.split([HEADS, KV_HEADS, KV_HEADS], dim=1)
        q = apply_rope(rms_norm(q, self.q_norm, EPS), cos, sin)
        k = apply_rope(rms_norm(k, self.k_norm, EPS), cos, sin)
        o = torch.empty_like(q)
        for a, b in bounds:  # each prompt attends to itself only
            o[a:b] = F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], k[a:b].transpose(0, 1)[None],
                                                    v[a:b].transpose(0, 1)[None], is_causal=True,
                                                    enable_gqa=True)[0].transpose(0, 1)
        return linear(self.dense, o.reshape(n, HEADS * HEAD_DIM))


class MLP(nn.Module):
    def __init__(self, ck, prefix):
        super().__init__()
        self.gate, self.up, self.down = (ck.linear(f"{prefix}.{p}_proj") for p in ("gate", "up", "down"))

    def forward(self, x):
        return linear(self.down, F.silu(linear(self.gate, x)) * linear(self.up, x))


class Router(nn.Module):
    def __init__(self, ck, prefix):
        super().__init__()
        self.register_buffer("weight", ck.tensor(prefix + ".proj.weight", torch.float32))
        self.register_buffer("bias", ck.tensor(prefix + ".expert_bias", torch.float32))

    def forward(self, x):
        """-> expert indices (N, 8), their weights (N, 8) float32"""
        scores = torch.sigmoid(F.linear(x.float(), self.weight))
        routing = scores + self.bias
        n = routing.shape[0]
        group_scores = routing.view(n, GROUPS, -1).topk(2, dim=-1)[0].sum(dim=-1)
        groups = torch.topk(group_scores, k=TOP_GROUPS, dim=-1, sorted=False)[1]
        mask = torch.zeros_like(group_scores).scatter_(1, groups, 1)
        mask = mask.unsqueeze(-1).expand(n, GROUPS, EXPERTS // GROUPS).reshape(n, -1).bool()
        idx = torch.topk(routing.masked_fill(~mask, float("-inf")), k=TOP_K, dim=-1, sorted=False)[1]
        w = torch.gather(scores, 1, idx)
        return idx, w / (w.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE


class Experts(nn.Module):
    """A layer's 256 routed experts (streamed to the GPU while the layer runs)."""

    def __init__(self, ck, prefix):
        super().__init__()
        p = prefix + ".mlp.experts"
        for name in ("gate_up_proj", "down_proj"):
            json.loads(bytes(ck.tensor(f"{p}.{name}.comfy_quant").tolist()).decode())  # present: INT8
        self.register_buffer("gate_up", ck.tensor(p + ".gate_up_proj.weight"))  # (256, 1024, 2048) int8
        self.register_buffer("gate_up_scale", ck.tensor(p + ".gate_up_proj.weight_scale"))
        self.register_buffer("down", ck.tensor(p + ".down_proj.weight"))  # (256, 2048, 512) int8
        self.register_buffer("down_scale", ck.tensor(p + ".down_proj.weight_scale"))

    def forward(self, x, idx, w):
        ck = kitchen()
        n = x.shape[0]
        flat = idx.reshape(-1)
        order = flat.argsort()
        counts = torch.bincount(flat, minlength=EXPERTS).tolist()
        xs = x[order // TOP_K]
        outs, start = [], 0
        for e, count in enumerate(counts):
            if count == 0:
                continue
            seg = xs[start:start + count]
            gu = ck.int8_linear(seg, self.gate_up[e], self.gate_up_scale[e], out_dtype=torch.bfloat16,
                                convrot=True, convrot_groupsize=256)
            g, u = gu.chunk(2, dim=-1)
            outs.append(ck.int8_linear((F.silu(g) * u).contiguous(), self.down[e], self.down_scale[e],
                                       out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256))
            start += count
        y = torch.empty((n * TOP_K, HIDDEN), dtype=torch.bfloat16, device=x.device)
        y[order] = torch.cat(outs)
        return (y.view(n, TOP_K, HIDDEN).float() * w[..., None]).sum(dim=1).to(torch.bfloat16)


class Layer(nn.Module):
    def __init__(self, ck, i):
        super().__init__()
        prefix = f"thinker.layers.{i}"
        self.attention = Attention(ck, prefix)
        self.register_buffer("norm1", ck.tensor(prefix + ".input_layernorm.weight", torch.bfloat16))
        self.register_buffer("norm2", ck.tensor(prefix + ".post_attention_layernorm.weight", torch.bfloat16))
        self.dense = ck.has(prefix + ".mlp.gate_proj.weight")
        if self.dense:
            self.mlp = MLP(ck, prefix + ".mlp")
        else:
            self.router = Router(ck, prefix + ".mlp.gate")
            self.image_router = Router(ck, prefix + ".mlp.image_gate")
            self.shared = MLP(ck, prefix + ".mlp.shared_experts")
            self.experts = Experts(ck, prefix)

    def forward(self, x, cos, sin, image_mask, bounds):
        x = x + self.attention(rms_norm(x, self.norm1, EPS), cos, sin, bounds)
        h = rms_norm(x, self.norm2, EPS)
        if self.dense:
            return x + self.mlp(h)
        idx, w = self.router(h)
        idx_i, w_i = self.image_router(h)
        m = image_mask[:, None]
        idx, w = torch.where(m, idx_i, idx), torch.where(m, w_i, w)
        return x + self.experts(h, idx, w) + self.shared(h)


class ConnectorLayer(nn.Module):
    def __init__(self, ck, i):
        super().__init__()
        p = f"connector.layers.{i}"
        self.q, self.k, self.v, self.o = (ck.linear(f"{p}.self_attn.{n}_proj") for n in "qkvo")
        self.mlp = MLP(ck, p + ".mlp")
        self.register_buffer("norm1", ck.tensor(p + ".input_layernorm.weight", torch.bfloat16))
        self.register_buffer("norm2", ck.tensor(p + ".post_attention_layernorm.weight", torch.bfloat16))

    def forward(self, x, cos, sin):
        """x (prompts * 256, 1536): each prompt's 256 query tokens attend to each other"""
        n = x.shape[0]
        h = rms_norm(x, self.norm1, EPS)
        q = linear(self.q, h).view(-1, QUERY_TOKENS, CONNECTOR_HEADS, HEAD_DIM)
        k = linear(self.k, h).view(-1, QUERY_TOKENS, CONNECTOR_KV, HEAD_DIM)
        v = linear(self.v, h).view(-1, QUERY_TOKENS, CONNECTOR_KV, HEAD_DIM)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True)
        x = x + linear(self.o, o.transpose(1, 2).reshape(n, CONNECTOR_HEADS * HEAD_DIM))
        return x + self.mlp(rms_norm(x, self.norm2, EPS))


class MingText(nn.Module):
    def __init__(self, ck, device, budget=float("inf")):
        super().__init__()
        self.tokenizer = Tokenizer.from_str(bytes(ck.tensor("tokenizer_json").tolist()).decode())
        self.eos = self.tokenizer.id_to_token(156895)
        self.embed = ck.tensor("thinker.embed_tokens.weight", torch.bfloat16)  # (vocab, 2048), kept on the CPU
        self.register_buffer("query_tokens", ck.tensor("query_tokens", torch.bfloat16))
        self.layers = nn.ModuleList(Layer(ck, i) for i in range(LAYERS))
        self.register_buffer("final_norm", ck.tensor("thinker.norm.weight", torch.bfloat16))
        self.proj_in, self.proj_out = ck.linear("proj_in"), ck.linear("proj_out")
        self.connector = nn.ModuleList(ConnectorLayer(ck, i) for i in range(CONNECTOR_LAYERS))
        self.register_buffer("connector_norm", ck.tensor("connector.norm.weight", torch.bfloat16))
        self.register_buffer("directvlm_norm", ck.tensor("proj_directvlm.0.weight", torch.bfloat16))
        self.directvlm = ck.linear("proj_directvlm.1")
        self.vision = MingVision(ck)
        moe = [layer for layer in self.layers if not layer.dense]
        self.big_bytes = sum(tensor_bytes(m) for m in (*moe, *self.connector, *self.vision.blocks))
        self.stream = self.connector_stream = self.vision_stream = None
        if budget < self.big_bytes:  # they take turns on the GPU while a prompt (or an edit's image) is encoded
            self.stream = WeightStream(moe, device, slots=2, lazy=True)
            self.connector_stream = WeightStream(list(self.connector), device, slots=3, lazy=True)
            self.vision_stream = WeightStream(list(self.vision.blocks), device, slots=3, lazy=True)
        for module in self.modules():  # the rest to the GPU (streamed weights left placeholders there)
            for name, t in list(module._buffers.items()):
                if t is not None and t.device.type == "cpu":
                    module._buffers[name] = t.to(device)
            for name, p in list(module._parameters.items()):
                if p is not None and p.device.type == "cpu":
                    p.data = p.data.to(device)
        self.device = device

    def close(self):
        for stream in (self.stream, self.connector_stream, self.vision_stream):
            if stream is not None:
                stream.close()

    def tokens(self, prompt, image_tokens=0):
        """The chat: for an edit, the image's tokens and then the instruction (as the processor
        expands "<IMAGE>" before the text); then the query block."""
        enc = lambda text: self.tokenizer.encode(text, add_special_tokens=False).ids
        ids = enc(SYSTEM + self.eos + "<role>HUMAN</role>")
        if image_tokens:
            ids += [IMAGE_START] + [IMAGE_PATCH] * image_tokens + [IMAGE_END]
            prompt = "\n" + prompt
        ids += enc(prompt + self.eos + "<role>ASSISTANT</role>")
        return ids + [IMAGE_START] + [IMAGE_PATCH] * QUERY_TOKENS + [IMAGE_END]

    @torch.no_grad()
    def see(self, image):
        """An edit's image -> (its tokens (h*w, 2048), (h, w)) for __call__"""
        if self.vision_stream is not None:
            self.vision_stream.start(list(self.vision.blocks))
        out = self.vision(image)
        if self.vision_stream is not None:
            self.vision_stream.finish()
        return out

    @torch.no_grad()
    def __call__(self, prompts, image=None):
        """prompts (a list), and for an edit see()'s result -> per prompt (connector tokens
        (256, 2560), text tokens (T, 3840)), bf16 on the GPU"""
        seqs = [self.tokens(p, image[0].shape[0] if image is not None else 0) for p in prompts]
        grids = ([image[1]] if image is not None else []) + [(1, QUERY_TOKENS)]
        starts = [sum(len(q) for q in seqs[:k]) for k in range(len(seqs))]
        bounds = [(a, a + len(q)) for a, q in zip(starts, seqs)]
        n_text = [len(q) - QUERY_TOKENS - 1 for q in seqs]  # each through its query block's image-start token
        ids_t = torch.tensor([t for q in seqs for t in q])
        x = self.embed[ids_t].to(self.device)
        image_mask = (ids_t == IMAGE_PATCH).to(self.device)
        # in each prompt the image's tokens, then the query tokens, fill the image-patch places in order
        fill = ([image[0]] if image is not None else []) + [self.query_tokens]
        x[image_mask] = torch.cat(fill * len(seqs))
        cos, sin = llm_rope(torch.cat([positions(q, grids) for q in seqs], dim=1).to(self.device), torch.bfloat16)
        hidden = []
        if self.stream is not None:
            self.stream.start(list(self.layers))
        for layer in self.layers:
            hidden.append(x)
            x = layer(x, cos, sin, image_mask, bounds)
        if self.stream is not None:
            self.stream.finish()
        hidden.append(rms_norm(x, self.final_norm, EPS))
        # the prompt tokens (not the query block): states 5, 12, 20 -> the DiT's width
        text_feats = []
        for a, n in zip(starts, n_text):
            states = torch.cat([hidden[i][a:a + n - 1] for i in SELECTED_LAYERS], dim=-1)
            text_feats.append(linear(self.directvlm, rms_norm(states, self.directvlm_norm, 1e-5)))
        # the query tokens' final states through the connector, all prompts together
        q = linear(self.proj_in, torch.cat([hidden[-1][a + n:a + n + QUERY_TOKENS] for a, n in zip(starts, n_text)]))
        pos = torch.arange(QUERY_TOKENS, device=self.device, dtype=torch.float32)
        inv = 1.0 / (CONNECTOR_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=self.device) / HEAD_DIM))
        emb = torch.cat([torch.outer(pos, inv)] * 2, dim=-1)
        ccos, csin = emb.cos().to(torch.bfloat16)[:, None], emb.sin().to(torch.bfloat16)[:, None]
        if self.connector_stream is not None:
            self.connector_stream.start(list(self.connector))
        for layer in self.connector:
            q = layer(q, ccos, csin)
        if self.connector_stream is not None:
            self.connector_stream.finish()
        connector_feats = linear(self.proj_out, rms_norm(q, self.connector_norm, EPS)).view(len(seqs), QUERY_TOKENS, -1)
        return list(zip(connector_feats.unbind(0), text_feats))
