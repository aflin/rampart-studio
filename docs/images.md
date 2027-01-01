# Images

The **Images** page makes images from a prompt, in one of seven shapes: four small previews at a time, to pick from, or
one at full size (1, 2 or 4 MP; an administrator can allow 6 and 8 in the page's Settings). **Enhance prompt** has a prompt expanded into a detailed caption first (below), and
**Variety** makes the four previews differ more. Open an image to upscale it, edit it, download it, or talk about it
(**Ask in Chat** opens a chat with it attached).

- **Upscale**: the Change slider sets how much the image may change, from Keep to Redraw, or From reference: drawn
  afresh with the image as a reference, which keeps people's faces (Ming-Image's default for uploads and full-size images).
- **Edit**: say what to change, for the whole image or a selected area. Edit prompts go to the model as written: the prompt
  enhancer cannot see images.
- **Upload** an image (the button, or drag and drop) to upscale or edit it.

Several people's images are rendered together: a preview overtakes a large upscale, and small jobs share a pass.

## The image models

Two image models can be installed, and Studio's Model box switches between them:

- **FLUX 3 Image Klein** (Black Forest Labs): generates and edits; Linux with an NVIDIA GPU, or an Apple silicon
  Mac.
- **Ming-Image-0.2-Design** (inclusionAI, MIT): generates and edits, and is especially good at text, layouts and
  design. On Linux, an NVIDIA GPU of 12 GB or more (on smaller GPUs, or beside the prompt enhancer, much of it
  streams from CPU memory); images take about twice as long as Klein's (about 8 s per 1 MP image on an RTX 4070
  Ti). On an Apple silicon Mac, 48 GB of memory or more (64 GB is better); it is slow there: on an M1 Ultra a 1
  MP image takes about a minute, four 256 px previews about 30 s and a 1 MP edit about 2.5 minutes (each about
  16 s more when the Mac is short of memory, as below).

The image model that was loaded when Rampart Studio stopped is loaded again when it starts, as the chat model is (where the two
take turns on one GPU, only the chat model). Otherwise it loads with the first image, or with **Load** on the Models page.

One model is loaded at a time: choosing the other in the Model box unloads the first and loads the chosen one as
soon as the jobs in progress finish (on an RTX 4070 Ti: Ming-Image in about 17 s, Klein in about 12 s; Klein's
first load after Studio starts takes about a minute, while its kernels compile). New images, edits and upscales
then use the chosen model. With `KEEP_MODELS_LOADED=1` in `studio.conf`, both stay loaded once used, for GPUs
with room for both (about 24 GB or more).

## Who writes the enhanced captions

Set with `./setup.sh --enhancer`, or on the Models page (its Prompt enhancer card):

- `pup`, BFL's prompt upsampler, writes the best captions but holds about 7 GB of GPU memory while it is loaded;
  for 32 GB or more, or a GPU of its own. It runs in a llama-server of its own (on `PUP_PORT`, by default
  `LLM_PORT` + 1), which the Models page loads and unloads, on the GPU chosen there; it writes a preview's four
  captions at once.
- `chat`: the chat model Rampart Studio runs (the Models page) writes them instead, with pup's instructions and
  examples: nearly as good, no memory of its own, and only while that model runs (Enhance prompt is off
  otherwise). Recommended under 24 GB, where pup, the engine and a chat model do not fit together. On one 12 GB
  RTX 4070 Ti, Qwen4 35B-A3B with its experts in CPU memory (3 GB of GPU memory, about 36 tokens/s) and
  Ming-Image (about 7 s per 1 MP image) run side by side; a caption takes about 10 s.
- `none`: prompts go to the image model as written.

`setup.sh` recommends one for the GPU's memory, and the Models page changes it (its Prompt enhancer card). The
chat model and pup start before the engine, which sizes itself to what is left, and starting either on the
Models page unloads the image model when they share a GPU under 32 GB, so that the next image loads it around
them. With several GPUs, the Models page chooses each one's GPU: the chat model's when it starts, pup's on its
card, and the image engine's (Move restarts the engine there; studio.conf `ENGINE_GPU`); it shows a memory bar
per GPU. See `studio.conf.example` for two-GPU setups.

## Memory the engine uses

The image engine uses whatever GPU memory the rest leaves. Weights that do not fit (the image model's blocks get
the GPU first, then the text encoder's layers) stay in CPU memory and stream to the GPU as they are needed,
which costs little speed on PCIe 4.0 and gives identical images. On Linux it needs no CUDA toolkit: it uses the
CUDA 13 and cuDNN libraries that come with PyTorch's packages in `engine/pylib/`, ahead of any on the system. A
C compiler (gcc or clang) lets it compile its GPU kernels (`torch.compile`) the first time they run; without one
it is about 10% slower.

On a Mac the engine runs on MLX: Klein through mflux, with its image model and text encoder quantized to 8 bits
as they load, and Ming-Image from mlx-community's 8-bit conversion. Ming's image model stays loaded (7 GB), and
its text encoder (21 GB) too when the Mac has room for it; otherwise that is loaded for each request, about 16 s
more.

## Where the weights come from

Weights are downloaded from public Hugging Face mirrors of BFL's release (unsloth,
ml-resources, SD-Next, DeepBeepMeep), so no Hugging Face login is needed. Every file is
checked against the SHA-256 that BFL published, and the hashes and sources are listed in
`weights.manifest`. If every mirror of a file disappears, set `HF_TOKEN` to a token whose
account accepted the license on the `black-forest-labs` model pages, and `setup.sh` will
fetch that file from BFL directly.

## AI-generated marking

Every generated PNG is marked as AI-generated, with text chunks and the IPTC digital source
type `trainedAlgorithmicMedia` in its XMP metadata. Uploaded images are left as they are.

[Back to the README](../README.md)
