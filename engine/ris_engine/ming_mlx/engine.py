"""MingMLXEngine: Ming-Image-0.2-Design as a RIS Engine backend on Apple silicon (MLX); the queue,
loop and HTTP-facing calls are base.py's, and it follows the CUDA backend (ming/engine.py).

Weights: mlx-community/Ming-Image-0.2-Design-8bit (MIT), every large matrix in MLX's 8-bit format
(groups of 64): the DiT (6.7 GB), the Ling-mini-2.0 text encoder with its vision tower (19.4 GB),
the connector (1.9 GB), and the VAE (bf16).

Memory: the DiT and VAE stay loaded (7 GB).  The text side (LLM, connector, vision tower: 21 GB)
is needed once per request, to encode its prompts (and an edit's image).  If macOS has room for it
when the model loads (21 GB plus TEXT_MARGIN for the image steps' working memory), it stays loaded
too, and a prompt takes about 0.4 s on an M1 Ultra.  Otherwise it is loaded for each request and
released after, which costs about 16 s a request (6 s to load it from the page cache, 10 s more as
the GPU first touches the weights) but is much faster than having it swapped out during the steps
and back in for the next prompt.

An edit (refs[0]) gives the image twice, as on CUDA: the LLM sees it through the vision tower, and
its latent, at the output size, goes along with the noisy target as a second frame of the DiT's
image tokens.  A box edit pins the margin to the source as the other backends do.
"""
from __future__ import annotations

import gc
import glob
import json
import os
import re
import subprocess
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from PIL import Image

from ..base import TRACE, Model, reference_image, start_tokens
from ..ming.schedule import set_schedules
from .connector import Conditioner
from .dit import DiT
from .llm import BailingLLM, t_scale_rope_index
from .vae import MingVAE, to_pixels
from .vision import MingVision

GiB = 1 << 30
SYSTEM = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
EOS = "<|role_end|>"
QUERY_TOKENS = 256
TEXT_MARGIN = 16 * GiB  # memory to spare beside a kept text side, for the image steps (a 1 MP edit: ~9000 tokens)


def available_memory():
    """What macOS could give a program now: free, inactive, speculative and purgeable pages."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        page = int(re.search(r"page size of (\d+)", out)[1])
        count = lambda name: int(m[1]) if (m := re.search(rf"{name}:\s+(\d+)", out)) else 0
        return page * sum(count(n) for n in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    except (OSError, subprocess.SubprocessError, TypeError):
        return 0


def dir_bytes(*paths):
    return sum(os.path.getsize(f) for p in paths for f in glob.glob(os.path.join(p, "*.safetensors")))


def load_dir(path):
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        out.update(mx.load(f))
    return out


def load_quantized(module, weights, bits, group_size):
    """Quantize the module's layers that the checkpoint has quantized, then load it (strict)."""
    nn.quantize(module, group_size=group_size, bits=bits,
                class_predicate=lambda path, m: hasattr(m, "to_quantized") and f"{path}.scales" in weights)
    module.load_weights(list(weights.items()), strict=True)
    mx.eval(module.parameters())
    return module


class Text:
    """The text side: Ling-mini-2.0, the query tokens and connector, the vision tower."""

    def __init__(self, root, cfg):
        llm_cfg = cfg["llm"]
        q = cfg["mllm_quant"]
        w, experts, vision = {}, {}, {}
        for k, v in load_dir(os.path.join(root, "mllm")).items():
            if k.startswith(("vision.", "linear_proj.")):
                vision[k] = v
                continue
            if k.startswith("model.lm_head.") or ".audio_gate." in k:
                continue
            k = k[len("model.model."):]
            m = re.match(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(\w+)\.(weight|scales|biases)$", k)
            if m:
                experts.setdefault((int(m[1]), m[3], m[4]), {})[int(m[2])] = v
                continue
            if k.endswith(("gate.weight", "gate.expert_bias")):
                v = v.astype(mx.float32)  # routers run in float32
            w[k] = v
        for (layer, proj, part), d in experts.items():  # stacked for the gather kernels (SwitchGLU)
            w[f"layers.{layer}.mlp.switch_mlp.{proj}.{part}"] = mx.stack([d[e] for e in range(len(d))])
        del experts
        self.llm = load_quantized(BailingLLM(llm_cfg), w, q["bits"], q["group_size"])
        del w
        cw = {}
        for k, v in load_dir(os.path.join(root, "connector")).items():
            if k.startswith("model.") and not k.startswith("model.embed_tokens."):
                cw["connector." + k[len("model."):]] = v
        for k, v in mx.load(os.path.join(root, "mlp", "model.safetensors")).items():
            if k.startswith("query_tokens_dict."):
                cw["query_tokens." + k.split(".", 1)[1]] = v.astype(mx.bfloat16)
            elif k.startswith(("proj_in.", "proj_out.", "proj_directvlm.")):
                cw[k] = v.astype(mx.bfloat16)
        cq = cfg["connector_quant"]
        self.cond = load_quantized(Conditioner(llm_cfg["hidden_size"], cfg["connector"], cfg["mlp"]), cw,
                                   cq["bits"], cq["group_size"])
        self.vision = MingVision(vision)
        mx.eval(self.vision.arrays())
        self.cfg = llm_cfg

    def __call__(self, ids, image=None):
        """ids: the prompt's token ids (with an edit's image tokens), then the query block ->
        (connector tokens [1, 256, 2560], text tokens [1, T, 3840])"""
        c = self.cfg
        n_text = len(ids) - QUERY_TOKENS - 2  # the prompt, through the end of the assistant tag
        grids = ([(1, 2 * image[1][0], 2 * image[1][1])] if image is not None else []) + [(1, 2, 2 * QUERY_TOKENS)]
        full = np.array(ids, np.int64)
        pos3 = t_scale_rope_index(full, c, grids)
        patch_rows = np.nonzero(full == c["image_patch_token"])[0]
        emb = self.llm.word_embeddings(mx.array(full)[None])
        fill = mx.concatenate(([image[0]] if image is not None else []) + [self.cond.all_query_tokens()], axis=0)
        rows = mx.array(patch_rows)
        emb = emb.at[0, rows].add(fill.astype(emb.dtype) - emb[0, rows])
        image_mask = mx.array(full == c["image_patch_token"])[None, :, None]
        n_layers = c["num_hidden_layers"]
        hidden = self.llm(emb, pos3, image_mask, keep_layers=self.cond.keep_layers(n_layers))
        cond, cond2 = self.cond(hidden, n_layers, mx.array(patch_rows[-QUERY_TOKENS:]), n_text)
        mx.eval(cond, cond2)
        return cond, cond2


class MingMLXEngine(Model):
    def __init__(self, root, log=print, cache_gb=8.0, keep_text=None, warm_up=True):
        super().__init__(log)
        mx.set_cache_limit(int(cache_gb * GiB))
        t0 = time.time()
        read = lambda *p: json.loads(open(os.path.join(root, *p)).read())
        mllm = read("mllm", "config.json")
        transformer = read("transformer", "config.json")
        connector = read("connector", "config.json")
        self.cfg = {"llm": mllm["llm_config"], "mllm_quant": mllm["quantization"], "connector": connector,
                    "connector_quant": connector.get("quantization", {"bits": 8, "group_size": 64}), "mlp": read("mlp", "config.json")}
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(os.path.join(root, "mllm", "tokenizer.json"))
        self.eos_id = self.cfg["llm"]["eos_token_id"]
        self.root = root
        tq = transformer["quantization"]
        self.dit = load_quantized(DiT(transformer), load_dir(os.path.join(root, "transformer")), tq["bits"], tq["group_size"])
        self.vae = MingVAE(os.path.join(root, "vae", "diffusion_pytorch_model.safetensors"))
        text_bytes = dir_bytes(os.path.join(root, "mllm"), os.path.join(root, "connector"))
        available = available_memory()
        self.keep_text = available >= text_bytes + TEXT_MARGIN if keep_text is None else keep_text
        self.text = None
        if self.keep_text:
            self._load_text()
        self.log(f"Ming-Image (MLX, 8-bit): loaded in {time.time() - t0:.1f}s; text encoder ({text_bytes / GiB:.0f} GB) "
                 f"{'kept loaded' if self.keep_text else 'loaded per request'} ({available / GiB:.0f} GB available); "
                 f"MLX cache limit {cache_gb:g} GB")
        if warm_up:  # Metal compiles its kernels on first use
            t0 = time.time()
            if self.keep_text:
                caption = self.dit.caption(*self._encode_prompts(["warm up"])[0])
            else:  # the text side is loaded for each request anyway: warm up the rest with dummy features
                caption = self.dit.caption(mx.zeros((1, QUERY_TOKENS, 2560)), mx.zeros((1, 8, 3840)))
            x = mx.zeros((1, 16, 32, 32))
            mx.eval(self.dit(x, 1.0, caption))
            self.vae.decode(x)
            self.log(f"warmed up in {time.time() - t0:.1f}s")

    # ---- the text side
    def _load_text(self):
        if self.text is None:
            t0 = time.time()
            self.text = Text(self.root, self.cfg)
            if not self.keep_text:
                self.log(f"text encoder loaded in {time.time() - t0:.1f}s")

    def _release_text(self):
        if self.text is not None and not self.keep_text:
            self.text = None
            gc.collect()
            mx.clear_cache()

    def _tokens(self, prompt, image_tokens=0):
        """As the CUDA backend's MingText.tokens: the chat, for an edit with the image's tokens
        before the instruction, then the query block."""
        c = self.cfg["llm"]
        enc = lambda text: self.tokenizer.encode(text, add_special_tokens=False).ids
        eos = self.tokenizer.id_to_token(self.eos_id)
        ids = enc(SYSTEM + eos + "<role>HUMAN</role>")
        if image_tokens:
            ids += [c["image_start_token"]] + [c["image_patch_token"]] * image_tokens + [c["image_end_token"]]
            prompt = "\n" + prompt
        ids += enc(prompt + eos + "<role>ASSISTANT</role>")
        return ids + [c["image_start_token"]] + [c["image_patch_token"]] * QUERY_TOKENS + [c["image_end_token"]]

    def _encode_prompts(self, prompts, image=None):
        """-> per prompt (connector tokens, text tokens); image: an edit's seen image or None"""
        self._load_text()
        n = image[0].shape[0] if image is not None else 0
        return [self.text(self._tokens(p, n), image) for p in prompts]

    # ---- base.Model
    def _sync(self):
        mx.synchronize()

    def _error_message(self, error):
        if "malloc" in str(error) or "memory" in str(error).lower():
            return "Not enough memory for this image size here; try a smaller size."
        return super()._error_message(error)

    def _encode(self, image):
        return self.vae.encode(to_pixels(image))

    def _prepare_job(self, job):
        request = job.request
        if not getattr(request, "ming", False):
            set_schedules(request)
        h, w = request.height // 8, request.width // 8
        if request.refs and request.cond is None:  # the image to edit, seen and encoded once per request
            if len(request.refs) > 1:
                self.log("Ming-Image edits with the first reference image only")
            image = reference_image(request, request.refs[0])
            self._load_text()
            t0 = time.time()
            seen = self.text.vision(image)
            t1 = time.time()
            latent = self._encode(image.convert("RGB").resize((request.width, request.height), Image.Resampling.BILINEAR))
            if TRACE:
                self.log(f"trace edit image: vision {(t1 - t0) * 1000:.0f} ms, VAE encode {(time.time() - t1) * 1000:.0f} ms")
            request.cond = (seen, latent)
            request.cond_tokens = seen[0].shape[0]
        if job.caption not in request.text:  # every caption of the request not encoded yet
            captions = list(dict.fromkeys(j.caption for j in request.jobs
                                          if j.caption not in request.text and j.state in ("queued", "running")))
            seen = request.cond[0] if request.cond else None
            t0 = time.time()
            for caption, feats in zip(captions, self._encode_prompts(captions, seen)):
                request.text[caption] = self.dit.caption(*feats)
            if TRACE:
                self.log(f"trace {len(captions)} prompts encoded in {(time.time() - t0) * 1000:.0f} ms")
            self._release_text()
        # the same noise as the CUDA backend for a seed
        noise = torch.randn((16, h, w), generator=torch.Generator().manual_seed(job.seed % 2**63))
        job.x = mx.array(noise.numpy())[None]
        if request.box is not None and request.box.pin:
            if request.pin is None:  # the source (the reference latent) and where it is kept
                request.pin = (request.cond[1], mx.array(request.box.weights(w, h), dtype=mx.float32)[None, None])
            job.noise = job.x
        start = start_tokens(job, self._encode)
        if start is not None:
            t = request.schedule[0]
            job.x = (1.0 - t) * start + t * job.x
        mx.eval(job.x)
        job.sample = True

    def _step(self, batch):
        for job in batch:
            request = job.request
            s = request.schedule
            sigma, sigma_next = s[job.step], s[job.step + 1]
            ref = request.cond[1] if request.cond else None
            v = self.dit(job.x, sigma, request.text[job.caption], ref)
            job.x = job.x + (sigma_next - sigma) * v
            if request.pin is not None:  # outside the box, back to the source noised to the new level
                source, weights = request.pin
                job.x = weights * job.x + (1.0 - weights) * ((1.0 - sigma_next) * source + sigma_next * job.noise)
            mx.eval(job.x)
            job.step += 1

    def _decode(self, job):
        rgba = self.vae.decode(job.x)
        rgb = mx.clip(mx.round((rgba[..., :3] + 1.0) * 127.5), 0, 255).astype(mx.uint8)
        return np.array(rgb)
