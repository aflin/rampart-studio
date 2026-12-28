#!/usr/bin/env bash
# MoMoE on Windows, from Git Bash: install it, or update it to the newest release (its Linux and Mac releases do that
# themselves, with update.sh).  Used by setup.sh --momoe, upgrade.sh and the Models page (studio-momoe.js).
#
#   studio-momoe-windows.sh install|update DIR      (XDG_CONFIG_HOME: where its settings are kept)
#
# MoMoE's own installer does both; a model running from DIR has to be stopped first (it says so).
set -eu
action=$1 dir=$2
# MoMoE keeps its settings in APPDATA on Windows.  Studio's own there: from any other MoMoE it knew of, its setup would move
# the model files into this one's folder
[ -z "${XDG_CONFIG_HOME:-}" ] || { mkdir -p "$XDG_CONFIG_HOME"; APPDATA=$(cygpath -w "$XDG_CONFIG_HOME"); export APPDATA; }
feed=https://github.com/aflin/momoe/releases/latest/download
version() { sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$dir/RELEASE.json" 2>/dev/null | head -n 1; }

now=$(version) latest=
if [ "$action" = update ]; then
    latest=$(curl -fsSL --connect-timeout 15 "$feed/install-manifest.txt" | awk '{ print $2 }' | sed -n 's/^momoe-\([^-]*\)-.*/\1/p' | head -n 1)
    [ -n "$latest" ] || { echo "Could not read MoMoE's newest version (no network?)" >&2; exit 1; }
fi
if [ "$action" = update ] && [ "$latest" = "$now" ]; then echo "MoMoE $now is the newest release."
else
    cd "$(dirname "$dir")"          # Windows cannot move a folder something is in
    MOMOE_DIR=$(cygpath -w "$dir") MOMOE_NO_SETUP=1 powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \
        "irm https://rampart.dev/install-momoe.ps1 | iex" </dev/null
    [ -n "$(version)" ] && { [ "$action" = install ] || [ "$(version)" = "$latest" ]; } || { echo "MoMoE's installer did not finish (above)" >&2; exit 1; }
fi
cd "$dir"
# its Python environment and a check of this machine, without installing a model; or, updated, what its models need anew
if [ "$action" = install ] || [ ! -x .venv/Scripts/python.exe ]; then ./momoe.bat setup --check </dev/null
else .venv/Scripts/python.exe setup.py --update </dev/null; fi
