"""Ming-Image (inclusionAI, MIT): a second model for RIS Engine, on Comfy-Org's INT8 "convrot"
repackaging of Ming-Image-0.2-Design (Comfy-Org/Ming-Image).

    dit.py     the 6B diffusion transformer (Z-Image design), INT8 on comfy_kitchen
    text.py    the conditioning: Ling-mini-2.0 (a 16B mixture-of-experts LLM), its query tokens
               and connector, streamed from CPU memory one layer at a time
    vae.py     the Qwen-Image / Wan 2.1 VAE (RGBA), as the 2D network it is for single images
    engine.py  MingEngine, the backend for base.py's queue and loop

Adapted from inclusionAI/Ming-Image (MIT); the VAE from diffusers' AutoencoderKLQwenImage
(Apache-2.0).  See NOTICE.
"""
