# Rampart Studio

A private web app for making images and chatting with AI models, on your own computer. You and the people you give an account
to use it from a browser; the models run on your graphics card, and nothing you make leaves the machine unless you connect it
to something that does.

- **Images**: make, edit and upscale pictures with FLUX 3 Image Klein or Ming-Image.
- **Chat**: talk to a language model that runs here, or to any service with an OpenAI-compatible API. It reads attached images
  and documents, searches the web, makes and edits images, uses MCP servers, and can write and run code in a sandbox.
- **Memory** (if you turn it on): it remembers what you tell it, and can search your earlier chats.
- **Models**: find, download and start chat models from a web page, which shows what fits your machine.

It is MIT licensed, and runs on [Rampart](https://github.com/aflin/rampart). The image models have licenses of their own, and
**FLUX 3 Image Klein's does not allow every commercial use.** See [Licenses](#licenses).

## What you need

| | You need |
| --- | --- |
| **Linux** | An NVIDIA card with 8 GB or more (12 GB for Ming-Image) and driver 580 or newer. No CUDA toolkit. |
| **Mac** | Apple silicon with about 30 GB of memory free (48 GB or more of memory for Ming-Image). Images take several times as long as on an NVIDIA card. |
| **Windows** | Experimental. An NVIDIA card as on Linux, [Rampart](https://rampart.dev) installed first, and Git Bash to run the commands in. No code sandbox. |
| **RAM** | About 16 GB of RAM free, besides what a chat model needs. |
| **Disk** | About 6 GB of packages, plus 15 GB for Klein or 26 GB for Ming-Image (21 and 28 GB on a Mac), plus your chat models. |

## Install

    curl -fsSL https://rampart.dev/install-studio.sh | sh

It asks where to install, downloads the latest release, and runs its `setup.sh`, which asks a few questions (Enter takes the
suggested answer), downloads what is needed, and makes your administrator account. It needs no login to download the models.

Then start it, and open the address it prints:

    cd rampart-studio
    ./studio.sh start          # http://127.0.0.1:8088/ unless you chose otherwise

From git instead: `git clone https://github.com/aflin/rampart-studio && cd rampart-studio && ./setup.sh`

## First steps

1. **Sign in** with the account you made.
2. **Make an image**: on the **Images** page, type what you want and press Generate. You get four small previews; open one to
   make it larger or change it. The first image takes longer, while the model loads.
3. **Start a chat model**: on the **Models** page, pick one that fits (the page says), download it and press Start. On a
   graphics card too small for the model, choose the [MoMoE](https://github.com/aflin/momoe) engine for a mixture-of-experts model: it keeps part of it in
   system memory and is often several times as fast there. Or add a model from an online service: chat's **Settings**,
   **Administration**, **+ Add model**.
4. **Chat**. Everyone with an account now has that model in their menu.
5. **Let others in**: **Settings**, **Administration**, **Manage users and sessions**. For other computers to reach it, run
   `./setup.sh` again, set the address to `0.0.0.0`, and let it set up https, since people sign in with passwords.

**A small card for both?** With one NVIDIA card of 24 GB or less (or a Mac of 32 GB or less), images and chat take turns on
it: each switch takes some seconds, up to half a minute, and happens by itself.

## Upgrade

    ./upgrade.sh               # shows the new versions and what they bring, asks once, upgrades and restarts
    ./upgrade.sh --check       # only shows what is new

It upgrades Rampart Studio, the [Rampart](https://github.com/aflin/rampart) in its folder and
[MoMoE](https://github.com/aflin/momoe), and keeps your settings, accounts, chats, images and models.
From a version before 0.1.6, which has no `upgrade.sh`, run the install command above again and give it your folder.
[What changed in each version](CHANGELOG.md).

## Everyday commands

    ./studio.sh start | stop | restart | status      # start --port 9000 --host 0.0.0.0: another address this time
    ./studio.sh adduser NAME [--admin]
    ./setup.sh                 # change settings; safe to run again

Settings are in `studio.conf`. What people make is in `web_server/data/`: with `studio.conf`, that is what to back up.

**If something goes wrong**: `./studio.sh status` says what is running, each part on the Models page has its **Log**, and the
rest is in `web_server/logs/error.log` and `engine/engine.log`. Report problems at
[github.com/aflin/rampart-studio/issues](https://github.com/aflin/rampart-studio/issues).

## Privacy

Prompts, images, chats and memories stay in Rampart Studio's folder on your machine. These do reach the internet:

- **Web search**, when the chat uses it (an administrator can turn it off), and MCP servers or online models you add.
- **The chat page** loads its text, math and code formatting libraries from public CDNs.
- **Downloads** of models and new versions, when you ask for them.

Each person sees only their own images and chats, except that administrators can see everyone's images. Whoever can read the
files on the machine can read all of it. Generated images are marked as AI-generated in their metadata.

## More

- [Images](docs/images.md): the two models, upscaling and editing, who writes the enhanced prompts, memory use
- [Chat](docs/chat.md): outside models, image tools, MCP servers, web search
- [Memory](docs/memory.md): what is remembered, the Memory page, and using it from other apps such as Claude Code
- [Chat models and the Models page](docs/models.md): what fits, MoMoE, sharing one graphics card
- [The code sandbox](docs/sandbox.md): what the model's code can and cannot reach
- [Running and administering](docs/administration.md): setup's options, settings, accounts, https, upgrading, its look
- [How it is built](docs/development.md): the code, and the image engine's API

## Licenses

Rampart Studio is MIT licensed ([LICENSE](LICENSE)). Some of the image engine's code comes from others' Apache-2.0 and MIT
licensed code; [NOTICE](NOTICE) lists it.

Rampart is MIT licensed, except for its search engine, which is source-available and free for most uses.

The models are not part of Rampart Studio, and have licenses of their own:

- **FLUX 3 Image Klein** is released by Black Forest Labs under the **FLUX Kommunity License**: non-commercial use, plus
  commercial use of what you make with it by qualifying users (under US$5M in annual revenue), subject to its terms, which
  include filtering or reviewing content and saying that images are AI-generated. Downloading it from a mirror, as setup does,
  does not change those terms. [Read the license](https://huggingface.co/black-forest-labs/flux-3-image-klein) before you
  use it. Its Qwen3-VL text encoder is Apache-2.0.
- **Ming-Image** is MIT licensed by inclusionAI. Setup downloads Comfy-Org's INT8 version on Linux and Windows, and
  mlx-community's 8-bit version on a Mac.
- **Chat models** each have their own; see the model's page on Hugging Face.

FLUX is a trademark of Black Forest Labs. Rampart Studio is not made or endorsed by Black Forest Labs; it names the model only
to say what it runs.
