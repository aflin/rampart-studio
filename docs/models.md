# Chat models and the Models page

Rampart Studio can run a chat model itself, one at a time, with rampart's own `llama-server` (from
rampart-langtools, which `setup.sh` installs: CUDA on Linux, Metal on a Mac) or with MoMoE (below), on
`127.0.0.1:LLM_PORT` (`studio.conf`, default 8190). The **Models** page, for administrators only, shows at the
top what runs (with its log), with Change settings, Restart and Stop, the GPU memory free and the downloads; and
below, four tabs (the last with MoMoE installed):

- **Rampart models**: the models downloaded into rampart's model store (`~/.rampart/models/gen`, shared with
  other rampart programs; or `models/gen` in Rampart Studio's folder, if that was chosen in `setup.sh`), then rampart's model catalog (`rampart-models.js`): its chat models, each quant with
  its size and whether it fits this machine, to download with its projector and draft.
- **Search Hugging Face**: GGUF models outside the catalog (or paste `org/repo`); downloads go to the store.
- **On this machine**: models elsewhere on disk. **Scan folder for models** adds every complete, usable GGUF
  model in a folder and its subfolders (all the parts of a split model; a header that reads as a model), with a
  projector and a draft from beside it; scanned folders can be rescanned.
- **MoMoE models**: see below.

Each model is started with a context size (up to the one it was made for, read from its file), a number of chats
answered at once (each gets the full context), its vision encoder (projector) and a speculative-decoding draft
(MTP, DFlash or EAGLE) when it has them, and memory settings: the KV cache's precision (f16, q8_0, q4_0), and on
a discrete GPU how many layers go on it (all, automatic, or a number) and, for mixture-of-experts models, whose
expert weights stay in system RAM.

**What fits** is estimated: the weights, the KV cache (from the model's header: its layers, KV heads and their
sizes, hybrid and sliding-window layers, compressed MLA caches), the projector and draft, and buffers; against
the memory there is: unified (Apple silicon, NVIDIA GB10: the system's memory, less a share for the system) or a
discrete GPU's own (and system RAM for what goes to the CPU), less what the image engine uses. The catalog shows
only models that fit unless the box is cleared; a model not yet downloaded has its header read from Hugging Face
(the first 256 KB). **Delete** removes a downloaded model's files from the store; **Forget** takes a model found
elsewhere off the list and leaves its files.

Downloads run in the background and resume where they stopped. The model that runs appears in the chat for
everyone, and starts again with Rampart Studio (`./studio.sh start`; `stop` stops it). Only administrators
choose what it runs; users choose among the chat's models, which also include the outside servers administrators
add in the chat's settings. Administrators set the default chat model in the chat's settings (otherwise the one
Rampart Studio runs).

The settings of a model's last start are remembered and offered next time (**Reset to defaults** forgets them).

## GPU sharing: the chat model and the image model taking turns

On a GPU without room for both (one card of 24 GB or less, or a Mac with 32 GB or less), the chat model and the
image model can take turns (the Models page, **GPU sharing**; studio.conf `GPU_TURNS`):

- **Automatic** (the default) takes turns when the chat model Rampart Studio runs and the image engine share one
  GPU of at most `GPU_TURNS_NVIDIA_GB` (24) GiB, or a Mac of at most `GPU_TURNS_MAC_GB` (32) GiB; **Take turns**
  always; **Keep both loaded** never.
- An image (the Images page, or the chat's image tool) waits for answers being written, then stops the chat
  model ("parked": it stays set to run) and the engine loads its model. The chat model comes back only when the
  chat needs it: the engine finishes what it has, unloads, and the chat model starts again with its settings
  (the chat says so while it waits). A chat that makes an image goes on once the chat model is back.
- Enhanced captions are written by the chat model first (it is brought back for them), never pup: pup is not
  loaded while the GPU is shared.
- Each switch costs a load: about 10-25 s for a 35B mixture-of-experts chat model with its experts in RAM on an
  RTX 4070 Ti, a few seconds for the image model. The background memory job does not bring a parked chat model
  back.

## MoMoE: large mixture-of-experts models on one card

Rampart Studio can also run chat models on [MoMoE](https://github.com/aflin/momoe) (0.1.5 or newer), installed
into `./momoe` with its own installer (`studio.conf MOMOE_DIR` for another folder). One that is already on the machine (the `momoe` command's, or
in `~/momoe`; 0.1.5 or newer) can be used instead: `setup.sh` and the Models page offer it. A copy of Studio's own is preferred: Studio then
updates it with itself, and neither changes the other. One that is shared you update yourself (`MOMOE_SHARED=yes` marks it). It is optional: `setup.sh`
asks in a terminal while it is not installed (recommended on Linux or Windows with an NVIDIA card of 32 GB or
less), `--momoe` / `--no-momoe` answer without asking, and the Models page has **Install MoMoE** (then **Update
MoMoE**, which runs MoMoE's `update.sh`), in the background with its log; `./upgrade.sh` updates it too. MoMoE
keeps the experts a mixture-of-experts model uses on the GPU and the rest in system RAM, so a model much larger
than the card runs at a usable speed: on a 12 GB RTX 4070 Ti, Qwen4-35B-A3B writes about 135 tokens a second
against about 35 with llama.cpp's experts on the CPU, and the 37 GB Qwen3.6-35B-A3B Q8_0 about 70. When the
whole model fits on the GPU the two engines are about as fast. Linux with NVIDIA, Apple silicon Macs and Windows
with NVIDIA.

- The start dialog then has an **Engine** choice: llama.cpp or MoMoE, the latter for the models MoMoE runs
  (marked "runs on MoMoE" in the lists), and chosen by itself when the model is larger than the GPU. With MoMoE
  the dialog shows MoMoE's own options for that model on that GPU (`momoe options`: context, KV cache, parallel
  requests, drafting, and so on, with its recommendations; those that do not apply are listed with the reason;
  "Requests at once", `--parallel`, is 1 unless you raise it, for the models whose engine can answer several),
  and checks that the vision encoder and draft are the model's own (`momoe inspect`).
- **Expert pool** (MoMoE 0.2.0, where MoMoE's own engine runs the model: a Mac, a DGX Spark, some models on a PC): the memory that holds the
  model's experts. Empty, MoMoE chooses at each start; on a Mac by the memory free at that moment, so closing other programs first
  makes a model faster. A number of your own stays until the field is emptied.
- MoMoE runs the models in rampart's store where they are (`--gguf FILE --leave-model-folder`): it writes
  nothing beside them, and keeps what it prepares (the first start of a model, quick for most, minutes for a
  few) in its own folder. Removing a model in Studio removes what MoMoE prepared for it.
- A **MoMoE models** tab lists the models MoMoE knows and has measured, for this machine, with what fits and
  what it recommends; Studio downloads their exact files (pinned revision, SHA-256) into the store like any
  other model. When a newer MoMoE replaces a file you have, such as a draft layer, the tab offers to update it.
- One model at a time, on the same `127.0.0.1:LLM_PORT`: the chat, `studio.sh start`/`stop` and the memory bars
  work the same with either engine. MoMoE's settings are kept in `web_server/data/momoe/config`, apart from any
  other MoMoE on the machine; pup stays on llama-server.

[Back to the README](../README.md)
