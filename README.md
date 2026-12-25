# Rampart Studio

Image generation and chat in one web app with accounts, running on [Rampart](https://rampart.dev):
images with Black Forest Labs' FLUX 3 Image Klein and inclusionAI's Ming-Image on its own image
engine, and a chat with an LLM server of your choice that can also make and edit images.

- **Chat** (`web_server/`, at `/chat/`, the start page): a chat with any LLM server that has an
  OpenAI-compatible API (run separately: llama-server, vLLM, ollama or a hosted one), with
  streaming markdown, math and diagrams, thinking and tool sections, image and document
  attachments, web search and MCP servers. Its model can create and edit images (the
  `create_image` and `edit_image` tools), which also land in your Images gallery, and **Ask in
  Chat** in the image viewer opens a chat with that image attached.
- **Images** (`web_server/`, at `/studio/`): a Rampart web app. Prompts are expanded by BFL's
  prompt upsampler LLM through `rampart-llamacpp`, or on smaller GPUs by the chat model Rampart
  Studio runs (`PROMPT_ENHANCER`, below), previews come four at a time, and any
  image can be upscaled or edited with a prompt. Images can also be uploaded (button or
  drag and drop) to upscale or edit them. An upscale's Change slider sets how much it may
  change the image, from Keep to Redraw, or From reference: drawn afresh, shown the image as a
  reference, which keeps people's faces (Ming-Image's default for uploads and full-size
  images). Edit prompts go to the model as written, since the prompt enhancer cannot see
  images in this setup.
- **Accounts**: everyone signs in. Users see their own images and chats; administrators also
  see everyone's images, manage users, choose the image model, and set up the chat's models
  and MCP servers.
- **RIS Engine** (`engine/`), Rampart Studio's image engine: an MIT-licensed image server
  written in Python and run with Rampart's bundled Python (`python3r`). It loads the models
  once and runs one shared GPU loop that steps several users' images together, so previews
  overtake a large upscale and small jobs batch into one pass.

Two image models can be installed, and Studio's Model box switches between them:

- **FLUX 3 Image Klein** (Black Forest Labs): generates and edits; Linux with an NVIDIA GPU,
  or an Apple silicon Mac.
- **Ming-Image-0.2-Design** (inclusionAI, MIT): generates and edits, and is especially good at
  text, layouts and design. On Linux, an NVIDIA GPU of 12 GB or more (on smaller GPUs, or beside
  the prompt enhancer, much of it streams from CPU memory); images take about twice as long as
  Klein's (about 8 s per 1 MP image on an RTX 4070 Ti). On an Apple silicon Mac, 48 GB of memory
  or more (64 GB is better); it is slow there: on an M1 Ultra a 1 MP image takes about a minute,
  four 256 px previews about 30 s and a 1 MP edit about 2.5 minutes (each about 16 s more when the
  Mac is short of memory, as below).

One model is loaded at a time: choosing the other in the Model box unloads the first and loads
the chosen one as soon as the jobs in progress finish (on an RTX 4070 Ti: Ming-Image in about
17 s, Klein in about 12 s; Klein's first load after Studio starts takes about a minute, while its
kernels compile). New images, edits and upscales then use the chosen model. With
`KEEP_MODELS_LOADED=1` in `studio.conf`, both stay loaded once used, for GPUs with room for both
(about 24 GB or more).

Everything lives in this directory: the code is in git, while `setup.sh` installs the
Python packages into `engine/pylib/` and the weights into `weights/`, and uses an installed
Rampart (or, once Rampart's installer supports it, installs one into `rampart/`).

## Requirements

- Rampart 0.7.8 or newer. `setup.sh` adds the modules Rampart Studio needs (`rampart-python`, and
  `rampart-langtools-cu13` on Linux or `rampart-langtools` on a Mac) when they are missing.
- **Linux** with an NVIDIA GPU and a driver from the 580 series or newer, 8 GB or more,
  or two GPUs. The image engine uses whatever GPU memory the rest leaves: weights that do not fit
  (the image model's blocks first get the GPU, then the text encoder's layers) stay in CPU memory
  and stream to the GPU as they are needed, which costs little speed on PCIe 4.0 and gives
  identical images. The prompt enhancer (`PROMPT_ENHANCER`):
  - `pup`, BFL's prompt upsampler, writes the best captions but holds about 7 GB of GPU memory
    while it is loaded; for 32 GB or more, or a GPU of its own. It runs in a llama-server of its
    own (on `PUP_PORT`, by default `LLM_PORT` + 1), which the Models page loads and unloads, on the
    GPU chosen there; it writes a preview's four captions at once.
  - `chat`: the chat model Rampart Studio runs (the Models page) writes them instead, with pup's
    instructions and examples: nearly as good, no memory of its own, and only while that model
    runs (Enhance prompt is off otherwise). Recommended under 24 GB, where pup, the engine and a
    chat model do not fit together. On one 12 GB RTX 4070 Ti, Qwen4 35B-A3B with its experts in
    CPU memory (3 GB of GPU memory, about 36 tokens/s) and Ming-Image (about 7 s per 1 MP image)
    run side by side; a caption takes about 10 s.
  - `none`: prompts go to the image model as written.
  `setup.sh` recommends one for the GPU's memory, and the Models page changes it (its Prompt
  enhancer card). The chat model and pup start before the engine, which sizes itself to what is
  left, and starting either on the Models page unloads the image model when they share a GPU
  under 32 GB, so that the next image loads it around them. With several GPUs, the Models page
  chooses each one's GPU: the chat model's when it starts, pup's on its card, and the image
  engine's (Move restarts the engine there; studio.conf `ENGINE_GPU`); it shows a memory bar
  per GPU. See `studio.conf.example` for two-GPU setups.
  Tested on a DGX Spark (GB10), an RTX 4070 Ti alone, and an RTX 4070 Ti + RTX 3060.
  No CUDA toolkit is needed: the engine and the prompt enhancer both use the CUDA 13 and cuDNN
  libraries that come with PyTorch's packages in `engine/pylib/`, ahead of any toolkit installed
  on the system (`engine/engine.sh` and `studio.sh` put them first on `LD_LIBRARY_PATH`).
  A C compiler (gcc or clang) lets the engine compile its GPU kernels (`torch.compile`) the
  first time they run; without one it runs them uncompiled, about 10% slower.
- RAM: about 16 GB free for the weights the engine keeps in CPU memory.
- **macOS** on Apple silicon, with about 30 GB of memory free: the engine runs on MLX, Klein
  through mflux, with its image model and text encoder quantized to 8 bits as they load
  (`--quantize`), and the prompt enhancer on Metal. Tested on an M1 Ultra (64 GB), where Klein's
  images take about 6-7x as long as on a DGX Spark. Studio and the engine API are the same as on
  Linux. Ming-Image runs from mlx-community's 8-bit MLX conversion (28 GB): its image model stays
  loaded (7 GB), and its text encoder (21 GB) too when the Mac has room for it when Ming loads;
  otherwise it is loaded for each request (about 16 s more per request).
- Disk: about 30 GB, for packages and weights (about 26 GB on Linux, 25 GB on a Mac), plus
  room for the images you keep (1.5-2 MB per 1 MP PNG). Ming-Image adds about 25 GB on Linux,
  28 GB on a Mac.

## Install

Quick install of the latest release:

    curl -fsSL https://rampart.dev/install-studio.sh | sh

It asks where to install (default `./rampart-studio`), downloads the release from GitHub and
runs `setup.sh` there. Run it again on that install to update it to the latest release; its
settings, packages, weights and images are kept.

Or from git:

    git clone https://github.com/aflin/rampart-studio && cd rampart-studio
    ./setup.sh                  # packages + weights for this machine; safe to re-run
    ./studio.sh start           # then open http://127.0.0.1:8088/

`setup.sh` first asks for the web address: the port (default 8088) and the address to listen
on (default 127.0.0.1, this machine only; 0.0.0.0 for every interface, so other machines can
connect). Run again, it offers the current settings and changes only what you change.
`--port` and `--host` set them without asking, as when it runs without a terminal.
It also asks which image models to install, FLUX 3 Image Klein (about 15 GB of weights on Linux,
21 GB on a Mac), Ming-Image (about 25 GB on Linux, 28 GB on a Mac) or both; `--models
klein|ming|both` answers without asking.
With more than one NVIDIA GPU it also asks which runs the image engine (one GPU) and which the
prompt enhancer (one, or several to split it across them), suggesting the GPU with the most
memory for the engine and another for the enhancer; `--engine-gpu` and `--enhancer-gpu` answer
without asking. The enhancer's GPU also runs the chat model Rampart Studio runs.
It asks who writes enhanced captions (`pup`, `chat` or `none`, see Requirements), recommending
one for that GPU's memory (on a Mac, for the memory the GPU may use); `--enhancer` answers
without asking.
`setup.sh --help` lists its options. `git pull` followed by `./setup.sh` picks up new
package pins or weights.

`setup.sh` checks for the GPU driver first, then looks for Rampart 0.7.8 or newer: the one it
chose before (`RAMPART=` in `studio.conf`), `./rampart/`, the `PATH`, `~/.rampart/` and
`/usr/local/rampart/`, in that order (or set `RAMPART=/path/to/bin/rampart`). It installs missing
modules into that Rampart, and if you cannot write to it, prints the `sudo` command instead.
With no Rampart at all, it installs one into `./rampart/` without changing your `PATH` or shell
files, once Rampart's installer has a `--prefix` option; until then it asks you to install
Rampart with `curl -fsSL https://get.rampart.dev/ | sh` and run it again.
`./setup.sh --own-rampart` installs into `./rampart/` even when another Rampart is found, so
Rampart Studio uses no Rampart or CUDA libraries from outside its directory.

Weights are downloaded from public Hugging Face mirrors of BFL's release (unsloth,
ml-resources, SD-Next, DeepBeepMeep), so no Hugging Face login is needed. Every file is
checked against the SHA-256 that BFL published, and the hashes and sources are listed in
`weights.manifest`. If every mirror of a file disappears, set `HF_TOKEN` to a token whose
account accepted the license on the `black-forest-labs` model pages, and `setup.sh` will
fetch that file from BFL directly.

## Run

    ./studio.sh start | stop | restart | status
    ./studio.sh adduser NAME [--admin]       # a new account (asks for its password)
    ./studio.sh users                        # the accounts: "name level" (0: administrator)
    sudo ./studio.sh certsetup               # Let's Encrypt's first certificate (HTTPS=letsencrypt)

Settings are in `studio.conf`, which `setup.sh` creates from `studio.conf.example`:
the web and engine ports, the address to listen on (`HOST`), and which GPU each part uses
(for example the enhancer on one card and the engine on another). The two parts can also be
run separately: `engine/engine.sh` (see `engine/engine.sh help`) and
`rampart web_server/web_server_conf.js`.

Images and job records are kept in `web_server/data/ris/`, the chats' code sandboxes in
`web_server/data/sandbox/`, accounts in
`web_server/data/auth/`, chat settings (and conversations, when kept on the server) in
`web_server/data/chat/`, and logs in `web_server/logs/` and `engine/engine.log`.

## Accounts

Rampart Studio needs signing in (rampart's auth module, `web_server/auth-conf.js`). On a first
install, `setup.sh` creates an administrator; more accounts come from Settings -> Manage users
and sessions (administrators), or `./studio.sh adduser`. Level 0 is an administrator, 50 a user.

- Users see and use only their own images; administrators see their own, or everyone's with
  **All users** above the gallery. Images from before accounts belong to the first administrator.
- Switching the image model switches it for everyone, so only administrators can, unless an
  administrator allows users to (Settings -> Users may switch the image model).
- The chat's own settings (its models, MCP servers, web search, where conversations are kept)
  are in the chat page's Settings, as described below.
- A user changes their password at `/apps/auth/force-reset` (Settings -> Change password).

## HTTPS

Signing in sends a password, and every request the session cookie, so a Rampart Studio that
other machines can reach should serve https. When the address is not this machine only,
`setup.sh` asks how (`--https none|letsencrypt|files` answers without asking):

- **Let's Encrypt** (`--domain NAME`): free certificates for a domain name that points at this
  machine. Studio serves https on port 443 and plain http on port 80, which redirects to https and
  answers certificate renewals. Ports below 1024 need root, so start it with
  `sudo ./studio.sh start`; the web server then runs as, and starts the engine as, the owner of
  this directory. Get the first certificate with `sudo ./studio.sh certsetup` (it runs certbot,
  which must be installed, with port 80 reachable from the internet); certbot renews it, and
  restarts Studio after each renewal.
- **Certificate files** (`--ssl-key FILE --ssl-cert FILE`): a key and certificate (with its chain)
  you already have.
- **None**: plain http. Passwords then travel unencrypted; use it on a trusted network only.

## Chat

The chat's models are all defined in the web page. The **Models** page runs one with rampart's
llama-server (below). Administrators add outside servers with **+ Add model** in the chat's
settings (Administration), and edit and delete them there: a llama-server address such as
`http://host:8080` (run it with `--jinja` for tools) or any OpenAI-compatible server's `/v1` URL,
with an API key if it wants one (kept on the server, never sent to the page), for administrators
only or for everyone; they may also let users add their own. Image support and context size are
read from the server. (An earlier install's `CHAT_URL`/`CHAT_KEY` in `studio.conf` is moved there,
once, by `./studio.sh start`, as "Outside server (host:port)".)

- **Image tools**: whenever the chat's model can call tools, it is offered `create_image` and
  `edit_image`, run on the image engine with the loaded model, as the signed-in user. An edit
  changes the most recent image in the conversation: one attached, or one the tools made (a
  model that cannot see images can still edit an attached one).
- **MCP servers**, from the MCP menu under the message box: administrators add shared ones
  (streamable HTTP, or a program run on this machine) for administrators or for everyone, each
  asking before every tool call, before calls not marked read-only, or never. A setting lets users
  add their own (HTTP only, at public addresses).
- **Web search**: DuckDuckGo, then Exa, Brave, Firecrawl and Wikipedia, the first with results;
  administrators can turn it off. Search and page fetches block the server thread they run on.
- **Rampart's documentation**: a `rampart_docs` tool reads the documentation of the rampart the
  server runs on (`web_server/ide/docs/source/`, starting with `overview.md`, written for coding
  assistants): the overview, a file's sections, one section, a range of lines, or a search. The
  model is told that Rampart is not Node.js, and to read the documentation before answering about
  Rampart or writing Rampart code. It works with or without the code sandbox, for every user;
  administrators can turn it off. (Inside the sandbox the same files are also in
  `/usr/local/rampart/web_server/ide/docs/source/`.)
- **Conversations** are kept in each user's browser, or on the server (an administrator setting).
- Attached documents (PDF, Word, ...) are read with `rampart-totext`; scanned pages are not OCRed.
- The chat page loads markdown-it, DOMPurify, KaTeX, Prism and Mermaid from public CDNs.

### Chat models run by Rampart Studio (the Models page)

With rampart-langtools installed, Rampart Studio can run a chat model itself, with rampart's own
`llama-server` (`<rampart>/modules/llamacpp/llama-server`: CUDA on Linux, Metal on a Mac), one model
at a time, on `127.0.0.1:LLM_PORT` (`studio.conf`, default 8190). The **Models** page, for
administrators only, shows at the top what runs (with its log), with Change settings, Restart
and Stop, the GPU memory free and the downloads; and below, three tabs:

- **Rampart models**: the models downloaded into rampart's model store (`~/.rampart/models/gen`,
  shared with other rampart programs), then rampart's model catalog (`rampart-models.js`): its chat
  models, each quant with its size and whether it fits this machine, to download with its projector
  and draft.
- **Search Hugging Face**: GGUF models outside the catalog (or paste `org/repo`); downloads go to
  the store.
- **On this machine**: models elsewhere on disk. **Scan folder for models** adds every complete,
  usable GGUF model in a folder and its subfolders (all the parts of a split model; a header that
  reads as a model), with a projector and a draft from beside it; scanned folders can be rescanned.

Each model is started with a context size (up to the one it was made for, read from its file), a
number of chats answered at once (each gets the full context), its vision encoder (projector) and a
speculative-decoding draft (MTP, DFlash or EAGLE) when it has them, and memory settings: the KV
cache's precision (f16, q8_0, q4_0), and on a discrete GPU how many layers go on it (all, automatic,
or a number) and, for mixture-of-experts models, whose expert weights stay in system RAM.

**What fits** is estimated: the weights, the KV cache (from the model's header: its layers, KV
heads and their sizes, hybrid and sliding-window layers, compressed MLA caches), the projector and
draft, and buffers; against the memory there is: unified (Apple silicon, NVIDIA GB10: the system's
memory, less a share for the system) or a discrete GPU's own (and system RAM for what goes to the
CPU), less what the image engine uses. The catalog shows only models that fit unless the box is
cleared; a model not yet downloaded has its header read from Hugging Face (the first 256 KB). **Delete** removes a downloaded model's files from the
store; **Forget** takes a model found elsewhere off the list and leaves its files.

#### MoMoE: large mixture-of-experts models on one card

Rampart Studio can also run chat models on [MoMoE](https://github.com/aflin/momoe) (0.1.5 or newer),
installed into `./momoe` with its own installer (`studio.conf MOMOE_DIR` for another folder). It is
optional: `setup.sh` asks in a terminal while it is not installed (recommended on Linux or Windows
with an NVIDIA card of 32 GB or less), `--momoe` / `--no-momoe` answer without asking, and the
Models page has **Install MoMoE** (then **Update MoMoE**, which runs MoMoE's `update.sh`), in the
background with its log; `./setup.sh --momoe` updates it too. MoMoE keeps the experts a mixture-of-experts model uses on the GPU and the
rest in system RAM, so a model much larger than the card runs at a usable speed: on a 12 GB RTX 4070 Ti,
Qwen4-35B-A3B writes about 135 tokens a second against about 35 with llama.cpp's experts on the CPU,
and the 37 GB Qwen3.6-35B-A3B Q8_0 about 70. When the whole model fits on the GPU the two engines are
about as fast. Linux with NVIDIA, Apple silicon Macs and Windows with NVIDIA.

- The start dialog then has an **Engine** choice: llama.cpp or MoMoE, the latter for the models MoMoE
  runs (marked "runs on MoMoE" in the lists), and chosen by itself when the model is larger than the
  GPU. With MoMoE the dialog shows MoMoE's own options for that model on that GPU (`momoe options`:
  context, KV cache, parallel requests, drafting, and so on, with its recommendations; those that do
  not apply are listed with the reason), and checks that the vision encoder and draft are the model's
  own (`momoe inspect`).
- MoMoE runs the models in rampart's store where they are (`--gguf FILE --leave-model-folder`): it
  writes nothing beside them, and keeps what it prepares (the first start of a model, quick for most,
  minutes for a few) in its own folder. Removing a model in Studio removes what MoMoE prepared for it.
- A **MoMoE models** tab lists the models MoMoE knows and has measured, for this machine, with what
  fits and what it recommends; Studio downloads their exact files (pinned revision, SHA-256) into the
  store like any other model.
- One model at a time, on the same `127.0.0.1:LLM_PORT`: the chat, `studio.sh start`/`stop` and the
  memory bars work the same with either engine. MoMoE's settings are kept in
  `web_server/data/momoe/config`, apart from any other MoMoE on the machine; pup stays on llama-server.

Downloads run in the background and resume where they stopped. The model that runs appears in the
chat for everyone, and starts again with Rampart Studio (`./studio.sh start`; `stop` stops it).
Only administrators choose what it runs; users choose among the chat's models, which also include
the outside servers administrators add in the chat's settings. Administrators
set the default chat model in the chat's settings (otherwise the one Rampart Studio runs).

### Code sandbox (Linux and macOS)

The chat's model can also write and run code, with tools like a coding agent's: `run_command`
(bash), `read_file` (with line numbers, or a range of lines), `write_file`, `edit_file` (an exact
piece of text replaced), `list_files` (glob patterns) and `search` (regular expressions, with file
and line). It can use bash, Python, the C compiler, rampart and whatever else is installed on the
server. Everything runs in a sandbox made with bubblewrap, one per chat, kept between commands:

- It sees `/usr` (the system's programs and libraries, read-only, but not `/usr/local`), the rampart
  Rampart Studio runs on (read-only, as `/usr/local/rampart` wherever it is installed, with `rampart`
  and `python3r` in `/usr/local/bin`), a few files of `/etc` and the CA certificates, and its own home, `/home/<user>`, which
  starts empty. Not your `/home`, the rest of `/usr/local`, `/opt`, `/var`, Rampart Studio's own files
  or the GPU. `SANDBOX_PATHS` in `studio.conf` shares more paths, read-only or (`rw:PATH`)
  read-write.
- It has no network of its own; neither this machine's services nor your LAN can be reached from
  it. **Internet access** (a setting, off by default) can be set to *Ask the user*: the model then
  asks for the hosts it needs, with its reason, and the user answers in the chat with **Allow these
  hosts**, **Allow access to all hosts** or **Deny**, for that chat. Allowed traffic goes through a
  proxy outside the sandbox (`https_proxy`, which curl, pip, git over https, Python and rampart-curl
  use by themselves; the model is told never to write it into code, so downloaded apps connect
  directly). The proxy never reaches private, loopback or link-local addresses (this machine, the
  LAN, cloud metadata), whatever was allowed; turning the setting off stops access at once, also in
  running sandboxes. Grants are logged in `web_server/data/sandbox/audit.log`. Programs that do not
  use a proxy (ssh, raw sockets) have no network.
- Each command has a time limit and a memory limit, and each chat a disk limit. Memory, CPU and
  process limits for the whole sandbox need the account's systemd user manager
  (`loginctl enable-linger <account>` keeps it running on a server); without it they apply per process.
- It is off until an administrator turns it on in the chat page's Settings, for administrators or for
  everyone; users then switch **Code** on under the message box. By default `run_command` asks the
  user first (Allow, Always in this chat, Deny); the file tools run nothing of the model's, so they
  do not ask.
- Files a command makes are shown in the chat: images inline, other files as downloads, for that
  user only. With `show_files` the model presents its results: text and code in a viewer (an HTML
  file can also be previewed statically, in an iframe with an origin of its own), and folders as a
  `.zip` download (`.tar.gz` without zip; links are stored as links, never followed).
- With Code on, a message may take up to 60 tool calls (an administrator setting; 12 otherwise).
  At the limit the model says what is done and what is left, and the user can tell it to continue.
- Files attached with Code on are also put in the sandbox, in `~/uploads/` (as the original file;
  the model is told the path, and is shown only the start of a long one).
- Background processes (`start_process`, `process_output`, `list_processes`, `stop_process`,
  `extend_process`), such as a server to test against: the model asks for a duration, capped by an
  administrator setting (30 minutes by default; 3 at once per chat). Later commands run beside them
  in the same sandbox and reach them on `localhost`. The chat page shows what is running, with the
  time left and a Stop button. They stop when their time is up, when the chat is deleted, or when
  the chat's page is closed or reloaded (the sandbox is held by the page's connection).
- A chat's sandbox is removed with the chat, and after it has been unused for 30 days (a setting).
  Every command is logged in `web_server/data/sandbox/audit.log`.

bubblewrap has to be able to make sandboxes. Most Linux systems allow it; Ubuntu 24.04 and later
block it until Ubuntu's AppArmor profile for it is installed, which needs root once.
`./setup.sh` explains and offers to do it (`--sandbox yes`), and `./setup.sh --sandbox remove`
undoes it.

**On a Mac** the sandbox is macOS's own (Seatbelt, `sandbox-exec`), run as Rampart Studio's account,
with no root and no change to the system; it needs Apple's command line tools (`xcode-select
--install`). macOS has no namespaces, so it differs from Linux:

- The home is the chat's real folder (`web_server/data/sandbox/<user>/<chat>/home`), and paths are
  the real ones. It may read the system (`/usr`, `/System`, `/Library`, `/Applications`, Xcode),
  rampart's folder, its home and a private temporary folder, and `SANDBOX_PATHS`; not `/Users`,
  `/Volumes`, `/usr/local`, `/opt` (Homebrew) or the shared temporary folders. It may write only its
  home and temporary folder. Xcode's real `clang`, `python3`, `git` and `make` come first in `PATH`
  (not `/usr/bin`'s stand-ins, which write outside).
- It may signal and see only its own processes; setuid programs (`sudo`, `ps`) do not run.
- No network, and programs may not open ports: macOS's sandbox cannot keep a listening socket on
  loopback (it would also take connections from the LAN). Instead the supervisor binds four free
  ports on `127.0.0.1` before it enters the sandbox and passes them in as open sockets (file
  descriptors 3 and up; `LISTEN_FDS`, `LISTEN_PORTS`); a server uses one of those, and commands may
  connect to those ports only (and to unix sockets in its home). rampart-server takes one with
  `bind: "fd:3"`, rampart's standard `web_server/` layout with `bindFd: 3, port: false, daemon: false`
  in `web_server_conf.js`, Python with `socket.socket(fileno=3)`. Ready-made servers that can only
  open a port of their own (a database server, say) cannot listen here.
- rampart-sql works: each sandbox has its own lock server, on a unix socket in its temporary folder
  (`TEXIS_LOCK_SERVER`). No LMDB (it needs System V semaphores, which cannot be limited to the
  sandbox).
- With Internet access on, the supervisor starts the proxy outside the sandbox, on one more port on
  `127.0.0.1`, the only other one the sandbox may connect to.
- Limits: file size, open files and processes (`setrlimit`); memory is watched and the sandbox
  stopped over it. Its processes are found, to measure and to stop, by asking macOS what their
  sandbox may read (`sandbox_check`), so even one that detaches and clears its environment is
  stopped with the rest.

The chat's code is shared with rampart's chat demo (`unsupported_extras/llm-demo` in the
rampart repository), which is kept in step with it.

## Look and feel

Both pages (and the sign-in pages) take their colours, type, corner rounding and main sizes
from `web_server/html/css/studio-theme.css`, as CSS custom properties with light and dark values.
To change them, set any of them in `web_server/html/css/skin.css`, which every page loads after
the theme: `setup.sh` makes it from `skin.css.example` (which has examples) and never replaces it,
and updates leave it alone. The button at the right of the top bar switches between Auto (the
system's light or dark), Light and Dark; the choice is kept in the browser, for both pages.

## AI-generated marking

Every generated PNG is marked as AI-generated, with text chunks and the IPTC digital source
type `trainedAlgorithmicMedia` in its XMP metadata. Uploaded images are left as they are.

## Layout

    setup.sh                 packages and weights
    studio.sh                start/stop both parts
    studio.conf.example      per-machine settings (copied to studio.conf)
    weights.manifest         every weight file: SHA-256, size, mirrors
    engine/                  RIS Engine (MIT)
      server.py              HTTP API on 127.0.0.1:8189
      engine.sh              start/stop/status for the engine alone
      ris_engine/            base.py: requests, queue and the shared GPU loop;
                             engine.py: the CUDA backend (model code alongside);
                             mlx_engine.py: the Apple silicon backend (mflux);
                             ming/: Ming-Image (DiT, MoE text encoder, VAE);
                             ming_mlx/: Ming-Image on Apple silicon (MLX)
      bench.py, prof.py      load test and per-step profiler
    web_server/              Rampart web server
      web_server_conf.js     server settings (https, accounts); also adduser/listusers and the
                             llm autostart/stop/status that studio.sh uses, from the command line
      caption-job.js         one Images job's enhanced captions, from pup or the chat model, in
                             the background
      auth-conf.js           account settings and the protected paths
      apps/ris.js            the Images API (/apps/ris/...)
      apps/chat.js           the chat's HTTP API (/apps/chat/...): conversations, documents
      apps/auth.js           rampart's sign-in and user pages (/apps/auth/...)
      wsapps/llmchat.js      the chat's websocket
      lib/                   studio-images.js: image jobs, the engine, who may see what;
                             studio-captions.js, studio-caption-examples.json: who writes the
                             enhanced captions (pup, the chat model, or nobody);
                             studio-imagetools.js: the chat's image tools;
                             studio-rampartdocs.js: the rampart_docs tool;
                             studio-llamaserver.js, studio-modelstore.js,
                             studio-model-download.js, studio-momoe.js: the chat model and pup
                             Rampart Studio runs (llama-server, or MoMoE for the chat model), the
                             models on disk, downloads (the Models page: apps/models.js,
                             html/models/);
                             studio-sandbox.js, studio-sandboxtools.js, studio-sandbox-fs.js,
                             studio-sandbox-supervisor.py, studio-netproxy.py: the code sandbox,
                             the chat's code tools, their file operations, what runs them inside
                             it, and the proxy for its internet access;
                             studio-agent.js, -llm, -mcp, -webtools, -store, -models: the chat
      html/studio/index.html the Images page
      html/chat/             the chat page
      html/css/              studio-theme.css: the look, for every page; skin.css: your changes
                             to it (from skin.css.example); auth.css: the sign-in pages
      html/js/studio-theme.js  the Auto/Light/Dark switch
    weights/                 downloaded by setup.sh (not in git)
    rampart/                 a Rampart of its own, when setup.sh installs one (not in git)
    momoe/                   MoMoE, when setup.sh --momoe installs it (not in git)

## Engine API

    POST /generate  {"id"?, "width", "height", "steps"?: 16, "alpha"?: 16,
                     "refs"?: [file], "ref_mp"?: megapixels,
                     "init"?: file, "init_t"?: 0.9,
                     "via"?: [{"width", "height"}, ...], "via_t"?: 0.85,
                     "model"?: "klein"|"ming", "images": [{"prompt", "seed"}, ...]}  -> {"id"}
    GET  /status?id=   -> state (queued|running|done|error), position, per-image steps, files,
                          the model, and "loading" while the engine switches to it
    POST /import       {"name": "upload_<uuid>"}  -> {"file", "width", "height"}
    POST /cancel       {"id"}
    GET  /info         -> loop load, the models installed and which is loaded
    GET  /image?name=  -> PNG

`model` picks one of the installed models (default: the one loaded); a request with `refs` for
a model that cannot edit is refused. `refs` are reference images for editing. `init` starts from an existing image noised to
`init_t` instead of from pure noise, and runs only the steps below that level. `via` lists
sizes to render first: each result is scaled up and noised to `via_t` to start the next, which
keeps large upscales sharp (Studio upscales a 256 px preview to 1 MP at `init_t` 0.941, then
to 2 or 4 MP at `via_t` 0.85). `steps` and per-image `step` in the status count all sizes. File names
refer to the engine's output directory.

## Licenses

The code is MIT licensed (`LICENSE`). Parts of the engine's model code are derived from
BFL's Apache-2.0 reference implementation, the Ming-Image backends from inclusionAI's MIT code
(`LICENSE.ming`) and diffusers' Apache-2.0 VAE, and the Mac's Ming-Image text encoder and
transformer layers from amarck's MIT-licensed MLX port; `NOTICE` lists them.

FLUX is a trademark of Black Forest Labs. Rampart Studio is not made or endorsed by
Black Forest Labs; it names the model only to say what it runs.

The model weights are not part of this repository. FLUX 3 Image Klein is released by Black
Forest Labs under the **FLUX Kommunity License**, which allows non-commercial use, plus
commercial use of outputs by qualifying users (under US$5M annual revenue) subject to its
terms, including content filtering or review and disclosure that images are AI-generated.
Downloading the weights from a mirror does not change those terms. Read the license at
https://huggingface.co/black-forest-labs/flux-3-image-klein before you use them. The Qwen3-VL
text encoder is Apache-2.0. Ming-Image's weights are MIT licensed by inclusionAI; setup.sh
downloads Comfy-Org's INT8 repackaging of them on Linux, and mlx-community's 8-bit MLX conversion
on a Mac.
