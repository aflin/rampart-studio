# How it is built

Two parts, started together by `studio.sh`: a **Rampart web server** (`web_server/`), which serves the pages, accounts, chat
and memory, and starts the chat model's server; and **RIS Engine** (`engine/`), an image server in Python, run with Rampart's
bundled Python, which loads an image model once and steps several people's images together in one GPU loop. Each can be run
alone: `engine/engine.sh help`, `rampart web_server/web_server_conf.js`.

Everything lives in this folder: the code is in git; `setup.sh` puts the Python packages into `engine/pylib/` and the weights
into `weights/`.

The chat's code is shared with rampart's chat demo (`unsupported_extras/llm-demo` in the rampart repository), which is kept in
step with it.

## Layout

    setup.sh                 packages and weights
    studio.sh                start, stop, status, accounts
    upgrade.sh               newer versions of Rampart Studio, its Rampart and MoMoE
    docs/                    these pages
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
      apps/mcp.js            the memory MCP server for other apps (/apps/mcp/memory)
      apps/memory.js         the Memory page's API (/apps/memory/...); the page: html/memory/
      wsapps/llmchat.js      the chat's websocket
      memory-job.js          memory in the background: indexing past chats, reading idle ones
      image-turn.js          an image's turn on a GPU shared with the chat model (GPU sharing)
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
                             studio-rampart-builds.js, studio-bundle.py: single-file apps
                             (Rampart for other systems, and putting them together);
                             studio-gputurns.js: the chat model and the image model taking turns;
                             studio-memory.js, studio-memorytools.js, studio-memorylearn.js:
                             memory (the store, the chat's memory tools, reading idle chats);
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

`model` picks one of the installed models (default: the one loaded); a request with `refs` for a model that
cannot edit is refused. `refs` are reference images for editing. `init` starts from an existing image noised to
`init_t` instead of from pure noise, and runs only the steps below that level. `via` lists sizes to render
first: each result is scaled up and noised to `via_t` to start the next, which keeps large upscales sharp
(Studio upscales a 256 px preview to 1 MP at `init_t` 0.941, then to 2 MP and up at `via_t` 0.85). `steps` and
per-image `step` in the status count all sizes. File names refer to the engine's output directory.

[Back to the README](../README.md)
