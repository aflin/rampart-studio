"""Ming-Image (inclusionAI, MIT) on Apple silicon, in MLX: RIS Engine's Mac backend for the second
model, on mlx-community/Ming-Image-0.2-Design-8bit's weights.

    dit.py        the 6B diffusion transformer, with an edit's reference image as a second frame
    llm.py        Ling-mini-2.0, the 16B mixture-of-experts LLM (switch.py: its expert kernels)
    connector.py  the query tokens' connector and the LLM-feature projections
    vision.py     the vision tower that shows the LLM an image to edit
    vae.py        the Qwen-Image VAE, encoder and decoder
    kernels.py    a fused qk-norm + RoPE Metal kernel for the DiT
    engine.py     MingMLXEngine, the backend for base.py's queue and loop

llm.py, connector.py, switch.py and kernels.py are amarck's MLX port of Ming-Image's text-to-image
path (huggingface.co/amarck/Ming-Image-0.2-Design-MLX, MIT, Copyright (c) 2026 inclusionAI as its
LICENSE states), and dit.py's layers are its dit.py; the edit path (vision.py, the VAE encoder, the
reference frame) follows the CUDA backend in ../ming, adapted from inclusionAI/Ming-Image (MIT).
The VAE is diffusers' AutoencoderKLQwenImage (Apache-2.0).  See NOTICE.
"""
