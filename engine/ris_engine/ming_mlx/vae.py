"""Ming-Image's VAE in MLX: the Qwen-Image VAE (diffusers' AutoencoderKLQwenImage, Apache-2.0), RGBA
with 16-channel latents, 8x down, both directions (the encoder for edits, upscales and box edits).

As in the CUDA backend (ming/vae.py) and amarck's MLX decoder, it is a 2D network for one image: a
causal 3D convolution pads time with zeros before the frame, so only the last time slice of each
kernel touches it, and the temporal resamplers (time_conv) skip a first frame.  The weights are
read in diffusers' layout and converted as they load (convolutions to MLX's [O, kh, kw, I]).
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

SCALE = 8.0064  # latents are mu * SCALE (vae/config.json scaling_factor, shift 0)
Z = 16
ATTENTION_CHUNK = 4096  # queries per attention call in the middle block (one head of 384)


class MingVAE:
    def __init__(self, path):
        self.w = {}
        for k, v in mx.load(path).items():
            if ".time_conv." in k:
                continue
            if k.endswith(".gamma"):
                v = v.reshape(-1)
            elif k.endswith(".weight") and v.ndim == 5:
                v = v[:, :, -1].transpose(0, 2, 3, 1)
            elif k.endswith(".weight") and v.ndim == 4:
                v = v.transpose(0, 2, 3, 1)
            self.w[k] = v.astype(mx.bfloat16)
        mx.eval(list(self.w.values()))

    def _conv(self, name, x, stride=1, padding=None):
        w = self.w[name + ".weight"]
        y = mx.conv2d(x, w, stride=stride, padding=w.shape[1] // 2 if padding is None else padding)
        return y + self.w[name + ".bias"]

    def _rms(self, name, x):
        """RMS_norm: x / ||x|| over channels * sqrt(C) * gamma, in float32"""
        xf = x.astype(mx.float32)
        xf = xf / mx.maximum(mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True)), 1e-12)
        return (xf * (x.shape[-1] ** 0.5)).astype(x.dtype) * self.w[name + ".gamma"]

    def _residual(self, name, x):
        h = self._conv(name + ".conv1", silu(self._rms(name + ".norm1", x)))
        h = self._conv(name + ".conv2", silu(self._rms(name + ".norm2", h)))
        return h + (self._conv(name + ".conv_shortcut", x) if name + ".conv_shortcut.weight" in self.w else x)

    def _attention(self, name, x):
        b, h, w, c = x.shape
        qkv = self._conv(name + ".to_qkv", self._rms(name + ".norm", x)).reshape(b, 1, h * w, 3 * c)
        q, k, v = mx.split(qkv, 3, axis=-1)
        # one head of 384: attend in query chunks so the score matrix stays small at 4 MP
        o = mx.concatenate([mx.fast.scaled_dot_product_attention(q[:, :, i:i + ATTENTION_CHUNK], k, v, scale=c ** -0.5)
                            for i in range(0, h * w, ATTENTION_CHUNK)], axis=2)
        return x + self._conv(name + ".proj", o.reshape(b, h, w, c))

    def _middle(self, prefix, x):
        x = self._residual(prefix + ".mid_block.resnets.0", x)
        x = self._attention(prefix + ".mid_block.attentions.0", x)
        return self._residual(prefix + ".mid_block.resnets.1", x)

    def encode(self, pixels):
        """pixels [H, W, 4] float32 in [-1, 1] (RGBA) -> latent [1, 16, H/8, W/8] float32, scaled"""
        x = self._conv("encoder.conv_in", pixels[None].astype(mx.bfloat16))
        i = 0
        while f"encoder.down_blocks.{i}.conv1.weight" in self.w or f"encoder.down_blocks.{i}.resample.1.weight" in self.w:
            name = f"encoder.down_blocks.{i}"
            if name + ".resample.1.weight" in self.w:
                x = self._conv(name + ".resample.1", mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)]), stride=2, padding=0)
            else:
                x = self._residual(name, x)
            mx.eval(x)
            i += 1
        x = self._middle("encoder", x)
        x = self._conv("encoder.conv_out", silu(self._rms("encoder.norm_out", x)))
        mu = self._conv("quant_conv", x)[..., :Z]
        out = (mu.astype(mx.float32) * SCALE).transpose(0, 3, 1, 2)
        mx.eval(out)
        return out

    def decode(self, latent):
        """latent [1, 16, h, w] float32, scaled -> pixels [8h, 8w, 4] float32 in [-1, 1] (RGBA)"""
        x = (latent / SCALE).transpose(0, 2, 3, 1).astype(mx.bfloat16)
        x = self._conv("decoder.conv_in", self._conv("post_quant_conv", x))
        x = self._middle("decoder", x)
        i = 0
        while f"decoder.up_blocks.{i}.resnets.0.conv1.weight" in self.w:
            j = 0
            while f"decoder.up_blocks.{i}.resnets.{j}.conv1.weight" in self.w:
                x = self._residual(f"decoder.up_blocks.{i}.resnets.{j}", x)
                j += 1
            up = f"decoder.up_blocks.{i}.upsamplers.0.resample.1"
            if up + ".weight" in self.w:
                b, h, w, c = x.shape
                x = mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c)).reshape(b, 2 * h, 2 * w, c)
                x = self._conv(up, x)
            mx.eval(x)  # bounds peak memory: the activations are large at 4 MP
            i += 1
        x = self._conv("decoder.conv_out", silu(self._rms("decoder.norm_out", x)))
        out = mx.clip(x[0].astype(mx.float32), -1.0, 1.0)
        mx.eval(out)
        return out


def silu(x):
    return x * mx.sigmoid(x)


def to_pixels(image):
    """PIL RGB -> [H, W, 4] RGBA in [-1, 1], opaque"""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return mx.array(np.concatenate([rgb, np.ones_like(rgb[..., :1])], axis=-1))
