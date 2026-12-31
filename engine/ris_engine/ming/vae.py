"""Ming-Image's VAE: the Qwen-Image VAE (a fine-tuned Wan 2.1 video VAE; diffusers'
AutoencoderKLQwenImage, Apache-2.0), with four channels (RGBA) and 16-channel latents, 8x down.

For a single image it is a 2D network: a causal 3D convolution pads time with zeros before the
frame, so only the last time slice of each kernel touches it, and the temporal up/downsampling
convolutions skip a first frame.  The weights keep the original Wan layout (Comfy-Org's file).
"""

import torch
import torch.nn.functional as F
from torch import nn

STRIP, MARGIN = 32, 16  # rows of latents (8 pixels each) decoded or encoded at once, and of surroundings around them
SCALE = 8.0064  # latents are (mu - 0) * SCALE; vae/config.json scaling_factor, shift 0
Z = 16


def conv(ck, name, stride=1, padding=None):
    """A Wan CausalConv3d (or Conv2d) as its 2D equivalent for one frame."""
    w = ck.tensor(name + ".weight", torch.float32)
    if w.dim() == 5:
        w = w[:, :, -1]
    b = ck.tensor(name + ".bias", torch.float32)
    k = w.shape[-1]
    return w, b, stride, (k // 2 if padding is None else padding)


def run(c, x):
    w, b, stride, padding = c
    return F.conv2d(x, w, b, stride=stride, padding=padding)


def rms(x, gamma):
    """Wan's RMS_norm: x / ||x|| over channels * sqrt(C) * gamma"""
    return F.normalize(x, dim=1) * (x.shape[1] ** 0.5) * gamma.view(1, -1, 1, 1)


class Residual:
    def __init__(self, ck, name):
        self.g1 = ck.tensor(name + ".residual.0.gamma", torch.float32)
        self.c1 = conv(ck, name + ".residual.2")
        self.g2 = ck.tensor(name + ".residual.3.gamma", torch.float32)
        self.c2 = conv(ck, name + ".residual.6")
        self.short = conv(ck, name + ".shortcut") if ck.has(name + ".shortcut.weight") else None

    def __call__(self, x):
        h = run(self.c1, F.silu(rms(x, self.g1)))
        h = run(self.c2, F.silu(rms(h, self.g2)))
        return h + (run(self.short, x) if self.short else x)


class Attention:
    def __init__(self, ck, name):
        self.g = ck.tensor(name + ".norm.gamma", torch.float32)
        self.qkv = conv(ck, name + ".to_qkv")
        self.proj = conv(ck, name + ".proj")

    def __call__(self, x):
        b, c, h, w = x.shape
        q, k, v = run(self.qkv, rms(x, self.g)).reshape(b, 1, c * 3, h * w).permute(0, 1, 3, 2).chunk(3, dim=-1)
        # one head of 384 is too wide for the fused kernels: attend in query chunks, so the score
        # matrix stays small (it is 1 GB for all 16384 positions of a 1 MP image at once)
        o = torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + 2048], k, v) for i in range(0, q.shape[2], 2048)], dim=2)
        return x + run(self.proj, o.squeeze(1).permute(0, 2, 1).reshape(b, c, h, w))


class Resample:
    def __init__(self, ck, name, up):
        self.up = up
        self.c = conv(ck, name + ".resample.1", stride=1 if up else 2, padding=1 if up else 0)

    def __call__(self, x):
        if self.up:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest-exact")
        else:
            x = F.pad(x, (0, 1, 0, 1))
        return run(self.c, x)


def stack(ck, prefix):
    """Residual blocks and resamplers numbered as in the file (prefix.N...)."""
    layers, i = [], 0
    while ck.has(f"{prefix}.{i}.residual.0.gamma") or ck.has(f"{prefix}.{i}.resample.1.weight"):
        if ck.has(f"{prefix}.{i}.resample.1.weight"):
            layers.append(Resample(ck, f"{prefix}.{i}", up="decoder" in prefix))
        else:
            layers.append(Residual(ck, f"{prefix}.{i}"))
        i += 1
    return layers


class MingVAE:
    def __init__(self, ck, device):
        self.enc_conv1 = conv(ck, "encoder.conv1")
        self.enc_down = stack(ck, "encoder.downsamples")
        self.enc_mid = [Residual(ck, "encoder.middle.0"), Attention(ck, "encoder.middle.1"), Residual(ck, "encoder.middle.2")]
        self.enc_head_g = ck.tensor("encoder.head.0.gamma", torch.float32)
        self.enc_head = conv(ck, "encoder.head.2")
        self.quant = conv(ck, "conv1")
        self.post_quant = conv(ck, "conv2")
        self.dec_conv1 = conv(ck, "decoder.conv1")
        self.dec_mid = [Residual(ck, "decoder.middle.0"), Attention(ck, "decoder.middle.1"), Residual(ck, "decoder.middle.2")]
        self.dec_up = stack(ck, "decoder.upsamples")
        self.dec_head_g = ck.tensor("decoder.head.0.gamma", torch.float32)
        self.dec_head = conv(ck, "decoder.head.2")
        self._to(device)

    def _to(self, device, dtype=torch.bfloat16):
        def move(obj):
            for k, v in vars(obj).items():
                if isinstance(v, torch.Tensor):
                    setattr(obj, k, v.to(device, dtype))
                elif isinstance(v, tuple) and v and isinstance(v[0], torch.Tensor):
                    setattr(obj, k, (v[0].to(device, dtype), v[1].to(device, dtype), *v[2:]))
                elif isinstance(v, list):
                    for item in v:
                        move(item)
                elif hasattr(v, "__dict__") and not isinstance(v, type):
                    move(v)
        move(self)
        self.device, self.dtype = device, dtype

    def _strips(self, layers, x, rows, step, margin):
        """layers(x) a strip of rows at a time, each with margin rows of its surroundings, into one
        output.  Convolutions, resampling and a norm over channels only see their
        neighbourhood, so with a margin that covers what they see the result is that of the whole."""
        height, out = x.shape[2], None
        for a in range(0, height, step):
            b = min(a + step, height)
            top, bottom = max(0, a - margin), min(height, b + margin)
            y = layers(x[:, :, top:bottom])
            y = y[:, :, rows(a - top):rows(a - top) + rows(b - a)]
            if out is None:
                out = y.new_empty((*y.shape[:2], rows(height), y.shape[3]))
            out[:, :, rows(a):rows(a) + y.shape[2]] = y
            del y
        return out

    @torch.no_grad()
    def encode(self, pixels):
        """pixels (4, H, W) in [-1, 1] (RGBA) -> latent (16, H/8, W/8) float32, scaled"""
        def down(x):
            x = run(self.enc_conv1, x.to(self.device, self.dtype))
            for layer in self.enc_down:
                x = layer(x)
            return x
        x = self._strips(down, pixels[None], lambda n: n // 8, 8 * STRIP, 8 * MARGIN)
        for layer in self.enc_mid:
            x = layer(x)
        x = run(self.enc_head, F.silu(rms(x, self.enc_head_g)))
        mu = run(self.quant, x)[:, :Z]
        return mu[0].float() * SCALE

    @torch.no_grad()
    def decode(self, latent):
        """latent (16, h, w) float32, scaled -> pixels (4, 8h, 8w) float32 in [-1, 1] (RGBA)"""
        x = run(self.post_quant, (latent / SCALE)[None].to(self.device, self.dtype))
        x = run(self.dec_conv1, x)
        for layer in self.dec_mid:
            x = layer(x)

        def up(x):
            for layer in self.dec_up:
                x = layer(x)
            return run(self.dec_head, F.silu(rms(x, self.dec_head_g)))
        x = self._strips(up, x, lambda n: n * 8, STRIP, MARGIN)
        return x[0].float().clamp(-1, 1)
