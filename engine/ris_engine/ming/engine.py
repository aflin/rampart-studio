"""MingEngine: Ming-Image-0.2-Design as a RIS Engine backend (the queue, loop and HTTP-facing calls
are base.py's).

Memory, as for Klein (engine.py): working_memory is kept free for activations, and of the rest
the image model's 30 layers get the GPU first (every step needs them), then the text side
(needed once per prompt); what does not fit streams from pinned CPU memory.  With the prompt
enhancer on the same 12 GB GPU, nearly all of it streams.

Each pass steps the jobs base.py selects; those at the same noise level share one DiT pass.

An edit (refs[0]) gives the image twice: the LLM sees it through the vision encoder, and its
latent, at the output size, goes along with the noisy target as a second frame of the DiT's image
tokens.  A box edit (base.BoxEdit) works on the box's surroundings and, after each step, pulls the
latents outside the box back to the source noised to the new level, as the Klein backends do.

Sampling follows inclusionAI's pipeline: flow-matching Euler over 12 levels linspace(1, 0) with
the exponential time shift mu of the image's token count (diffusers' dynamic shifting), no CFG.
The last level of that schedule is 0, so 11 transformer calls make an image.
"""

import math
import os
import time

import numpy as np
import torch
from PIL import Image

from ..base import Model, reference_image, start_tokens
from ..stream import STREAM_SLOTS, GiB, tensor_bytes
from .common import Checkpoint
from .dit import MingDiT
from .text import MingText
from .vae import MingVAE

STEPS = 12
MEMORY_MARGIN = 0.5 * GiB  # left free for the CUDA libraries' workspaces and other processes
DIT_FILE = "ming_image_0.2_design_int8_convrot.safetensors"
TEXT_FILE = "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"
VAE_FILE = "ming_image_vae_bf16.safetensors"


def ming_schedule(image_tokens, steps=STEPS):
    """The noise levels (1 -> 0) for an image of image_tokens 16-px tokens."""
    max_seq, max_shift = (image_tokens, 1.35) if image_tokens >= 4096 else (4096, 1.15)
    m = (max_shift - 0.5) / (max_seq - 256)
    mu = image_tokens * m + 0.5 - m * 256
    levels = []
    for s in np.linspace(1.0, 0.0, steps):
        levels.append(0.0 if s <= 0 else math.exp(mu) / (math.exp(mu) + (1.0 / s - 1.0)))
    return levels


def to_pixels(image):
    """PIL RGB -> (4, H, W) RGBA in [-1, 1], opaque"""
    rgb = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1.0
    return torch.cat([rgb, torch.ones_like(rgb[:1])], dim=0)


class MingEngine(Model):
    def __init__(self, weights_dir, device="cuda", log=print, gpu_memory=None, working_memory=2.5):
        super().__init__(log)
        self.device = device
        self.dit = self.text = None
        t0 = time.time()
        free, total = torch.cuda.mem_get_info(device)
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if torch.cuda.get_device_properties(device).is_integrated or total > 0.8 * ram:
            budget = math.inf  # memory shared with the CPU (DGX Spark): streaming would only copy RAM to RAM
        else:
            budget = (gpu_memory * GiB if gpu_memory else free - MEMORY_MARGIN) - working_memory * GiB
        try:
            dit = MingDiT(Checkpoint(os.path.join(weights_dir, DIT_FILE)))  # on the CPU until placed
            self.vae = MingVAE(Checkpoint(os.path.join(weights_dir, VAE_FILE)), device)
            n, layer = len(dit.layers), dit.layer_bytes
            left = budget - (tensor_bytes(dit) - n * layer) - 0.4 * GiB  # the rest of the DiT, the VAE, the text's small parts
            if left >= n * layer:
                resident = n
            else:
                resident = max(0, int(left / layer) - STREAM_SLOTS)
            left -= (resident + (STREAM_SLOTS if resident < n else 0)) * layer
            self.dit = dit.place(device, resident)
            self.text = MingText(Checkpoint(os.path.join(weights_dir, TEXT_FILE)), device, budget=left)
        except BaseException:
            self.close()  # pinned memory registered so far
            raise
        if left < 0 and budget != math.inf:
            self.log(f"warning: {(budget / GiB) + working_memory:.1f} GB of GPU memory is not enough; expect out-of-memory errors")
        torch.cuda.empty_cache()
        stream = self.dit.layer_stream
        self.log(f"Ming-Image: GPU memory {free / GiB:.1f} GB free, {working_memory:.1f} GB kept for activations; "
                 f"image model {resident}/{n} layers on the GPU ({0 if stream is None else stream.host_bytes / GiB:.1f} GB streamed), "
                 f"text encoder {'streamed per prompt' if self.text.stream else 'on the GPU'} "
                 f"({self.text.big_bytes / GiB:.1f} GB); loaded in {time.time() - t0:.1f}s")

    def close(self):
        if self.dit is not None and self.dit.layer_stream is not None:
            self.dit.layer_stream.close()
        if self.text is not None:
            self.text.close()

    def _sync(self):
        torch.cuda.synchronize()

    def _error_message(self, error):
        if isinstance(error, torch.OutOfMemoryError):
            return "Not enough GPU memory for this image size here; try a smaller size."
        return super()._error_message(error)

    def _encode(self, image):
        return self.vae.encode(to_pixels(image))

    def _schedules(self, request):
        """Replace base.py's (Klein) schedules with Ming's, keeping each stage's start level."""
        schedules = []
        for (width, height), old in zip(request.sizes, request.schedules):
            full = ming_schedule((width // 16) * (height // 16))
            t0 = old[0] if old[0] < 1.0 else None
            schedules.append(full if t0 is None else [t0] + [t for t in full if t < t0])
        request.schedules = schedules
        request.schedule = schedules[request.stage]
        request.steps = len(request.schedule) - 1
        request.ming = True

    @torch.no_grad()
    def _prepare_job(self, job):
        request = job.request
        if not getattr(request, "ming", False):
            self._schedules(request)
        h, w = request.height // 8, request.width // 8
        if request.refs and request.cond is None:  # the image to edit, seen and encoded once per request
            if len(request.refs) > 1:
                self.log("Ming-Image edits with the first reference image only")
            image = reference_image(request, request.refs[0])
            seen = self.text.see(image)
            latent = self._encode(image.convert("RGB").resize((request.width, request.height), Image.Resampling.BILINEAR))
            request.cond = (seen, latent)
            request.cond_tokens = seen[0].shape[0]
        if job.caption not in request.text:  # every caption of the request not encoded yet, in one pass
            captions = list(dict.fromkeys(j.caption for j in request.jobs
                                          if j.caption not in request.text and j.state in ("queued", "running")))
            seen = request.cond[0] if request.cond else None
            for caption, feats in zip(captions, self.text(captions, seen)):
                request.text[caption] = self.dit.caption(*feats)
        noise = torch.randn((16, h, w), generator=torch.Generator().manual_seed(job.seed % 2**63))
        job.x = noise.to(self.device)
        if request.box is not None and request.box.pin:
            if request.pin is None:  # the source (the reference latent) and where it is kept
                weights = torch.as_tensor(request.box.weights(w, h), dtype=torch.float32, device=self.device)
                request.pin = (request.cond[1], weights[None])
            job.noise = job.x
        start = start_tokens(job, self._encode)
        if start is not None:
            t = request.schedule[0]
            job.x = (1.0 - t) * start + t * job.x
        job.sample = True

    @torch.no_grad()
    def _step(self, batch):
        """The jobs at the same noise level (a preview set's images) go through the DiT together."""
        groups = {}
        for job in batch:
            s = job.request.schedule
            groups.setdefault((s[job.step], s[job.step + 1]), []).append(job)
        for (sigma, sigma_next), jobs in groups.items():
            refs = [j.request.cond[1] if j.request.cond else None for j in jobs]
            vs = self.dit.forward_batch([j.x for j in jobs], sigma, [j.request.text[j.caption] for j in jobs], refs)
            for job, v in zip(jobs, vs):
                request = job.request
                job.x = job.x + (sigma_next - sigma) * v
                if request.pin is not None:  # outside the box, back to the source noised to the new level
                    source, weights = request.pin
                    job.x = weights * job.x + (1.0 - weights) * ((1.0 - sigma_next) * source + sigma_next * job.noise)
                job.step += 1

    @torch.no_grad()
    def _decode(self, job):
        rgba = self.vae.decode(job.x)
        rgb = ((rgba[:3] + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
        return rgb.permute(1, 2, 0).cpu().numpy()
