# Running and administering Rampart Studio

## Commands

    ./studio.sh start | stop | restart | status
    ./studio.sh start --port 9000 --host 0.0.0.0   # on that address this time (also restart), not studio.conf's
    ./studio.sh adduser NAME [--admin]       # a new account (asks for its password)
    ./studio.sh users                        # the accounts: "name level" (0: administrator)
    ./studio.sh setlevel NAME admin|user     # make an account an administrator, or a user
    sudo ./studio.sh certsetup               # Let's Encrypt's first certificate
    ./setup.sh                               # settings, packages, weights; safe to run again
    ./upgrade.sh                             # newer versions of Rampart Studio, its Rampart and MoMoE

## Setup

`setup.sh` asks, in a terminal, for what it needs to know, offering the current settings when run again; every question
has an option that answers it (`./setup.sh --help` lists them all):

| Question | Option |
| --- | --- |
| The web address: port, and address to listen on (127.0.0.1: this machine only; 0.0.0.0: every interface) | `--port`, `--host` |
| https, when other machines can reach it | `--https none\|letsencrypt\|files` |
| Which image models | `--models klein\|ming\|both` |
| With several NVIDIA GPUs, which runs the image engine, and which the chat model and prompt enhancer | `--engine-gpu`, `--enhancer-gpu` |
| Who writes the enhanced captions | `--enhancer pup\|chat\|none` |
| Whether to install MoMoE | `--momoe`, `--no-momoe` |
| The code sandbox (Linux) | `--sandbox yes\|no\|remove` |

It looks for Rampart 0.8.4 or newer: the one it chose before (`RAMPART=` in `studio.conf`), `./rampart/`, the `PATH`,
`~/.rampart/` and `/usr/local/rampart/`, in that order (or set `RAMPART=/path/to/bin/rampart`), and installs missing modules
into it; if you cannot write to it, it prints the `sudo` command. With none, it installs one into `./rampart/`, without
changing your `PATH` or shell files. `./setup.sh --own-rampart` does that even when another is found.

## Settings and files

Settings for this machine are in `studio.conf`, made from `studio.conf.example`, which explains each one: ports, address,
https, GPUs, prompt enhancer, GPU sharing. Many are also changed from the web pages. After editing it: `./studio.sh restart`.

| What | Where |
| --- | --- |
| Images and their records | `web_server/data/ris/` |
| Accounts | `web_server/data/auth/` |
| Chat settings, and conversations kept on the server | `web_server/data/chat/` |
| Memory | `web_server/data/memory/` |
| The chat model's settings and log | `web_server/data/llm/` |
| Code sandboxes | `web_server/data/sandbox/` |
| Rampart for other systems, for single-file apps (may be deleted) | `web_server/data/rampart-builds/` |
| Logs | `web_server/logs/`, `engine/engine.log` |
| Chat models | `~/.rampart/models/gen/`, shared with other rampart programs, or `models/gen/` in Rampart Studio's folder (`setup.sh` asks on a first install; `--model-store shared` or `here` changes it later) |

To back up what people made, copy `studio.conf` and `web_server/data/` with Rampart Studio stopped.

### Removing Rampart Studio

    ./studio.sh stop
    ./setup.sh --no-python --no-weights --sandbox remove     # Linux, if setup changed the system for the code sandbox (it says so)

then delete its folder. That removes the images, chats, accounts, image models, MoMoE, and a rampart that `setup.sh` installed there.
What stays: chat models kept in `~/.rampart/models` (not those in the folder), a small copy of rampart's model list there, a rampart
or a MoMoE that was already on the machine, and, where PyTorch or the GPU driver made them, caches such as `~/.triton` and `~/.nv`.

## Accounts

Rampart Studio needs signing in (rampart's auth module, `web_server/auth-conf.js`). On a first install,
`setup.sh` creates an administrator; more accounts come from Settings -> Manage users and sessions
(administrators), or `./studio.sh adduser`. Level 0 is an administrator, 50 a user.

- Users see and use only their own images; administrators see their own, or everyone's with **All users** above
  the gallery.
- Switching the image model switches it for everyone, so only administrators can, unless an administrator allows
  users to (Settings -> Users may switch the image model).
- The chat's own settings (its models, MCP servers, web search, where conversations are kept) are in the chat
  page's Settings, as described below.
- A user changes their password at `/apps/auth/force-reset` (Settings -> Change password).

## HTTPS

Signing in sends a password, and every request the session cookie, so a Rampart Studio that other machines can
reach should serve https. When the address is not this machine only, `setup.sh` asks how (`--https
none|letsencrypt|files` answers without asking):

- **Let's Encrypt** (`--domain NAME`): free certificates for a domain name that points at this machine. Studio
  serves https on port 443 and plain http on port 80, which redirects to https and answers certificate renewals.
  Ports below 1024 need root, so start it with `sudo ./studio.sh start`; the web server then runs as, and starts
  the engine as, the owner of this directory. Get the first certificate with `sudo ./studio.sh certsetup` (it
  runs certbot, which must be installed, with port 80 reachable from the internet); certbot renews it, and
  restarts Studio after each renewal.
- **Certificate files** (`--ssl-key FILE --ssl-cert FILE`): a key and certificate (with its chain) you already
  have.
- **None**: plain http. Passwords then travel unencrypted; use it on a trusted network only.

## Upgrading

./upgrade.sh             # what is new, one question, then all of it ./upgrade.sh --check     # only what is new

This upgrades Rampart Studio (to the latest release, or with `git pull` in a git clone), its Rampart and its
MoMoE, runs `setup.sh` with the settings you have, and restarts Rampart Studio if it was running, which goes on
running until the end. Settings, accounts, chats, images, packages, weights and models are kept. `--yes` does
not ask; `--no-studio`, `--no-rampart` and `--no-momoe` leave one of them as it is.

Only a Rampart in Rampart Studio's own folder (`./rampart/`) is upgraded, since one elsewhere may serve other
programs. When that one is too old for the new release, `upgrade.sh` offers to install one in `./rampart/`
instead (`--own-rampart`), or stops, with nothing changed, and says how to upgrade it.

An install from before 0.1.6 has no `upgrade.sh`: run the quick install above again and name its folder, which
does the same. (In a git clone: `git pull`, then `./upgrade.sh`.)

## Look and feel

The pages (and the sign-in pages) take their colours, type, corner rounding and main sizes from
`web_server/html/css/studio-theme.css`, as CSS custom properties with light and dark values. To change them, set
any of them in `web_server/html/css/skin.css`, which every page loads after the theme: `setup.sh` makes it from
`skin.css.example` (which has examples) and never replaces it, and updates leave it alone. The button at the
right of the top bar switches between Auto (the system's light or dark), Light and Dark; the choice is kept in
the browser, for every page.

[Back to the README](../README.md)
