#!/usr/bin/env bash
# Rampart Studio setup: checks the GPU, finds rampart (or installs it into ./rampart) and the
# rampart modules Rampart Studio needs, installs the engine's Python packages into engine/pylib
# (with rampart's pip3r) and downloads the model weights into weights/.  Safe to re-run:
# finished steps are skipped, interrupted downloads resume.
#
#   ./setup.sh               everything for this machine
#   ./setup.sh --fp8         also fetch the FP8 transformer (for NVIDIA GPUs the INT8 kernels don't support)
#   ./setup.sh --verify      re-check the SHA-256 of every downloaded file
#   ./setup.sh --no-python   weights only;  --no-weights: packages only
#   ./setup.sh --own-rampart   install rampart into ./rampart even if one is found elsewhere
#   ./setup.sh --port 8088 --host 127.0.0.1   the web address, without asking (setup.sh asks for
#                            both when run in a terminal; 0.0.0.0 listens on every interface)
#   ./setup.sh --engine-gpu 1 --enhancer-gpu 0   with several NVIDIA GPUs, which runs what, without
#                            asking (the enhancer may be split across several: --enhancer-gpu 0,2)
#   ./setup.sh --enhancer pup|chat|none   who writes the Images page's enhanced captions, without
#                            asking: FLUX's own prompt upsampler (about 7 GB of GPU memory, always),
#                            the chat model Rampart Studio runs, or nobody (setup.sh recommends
#                            one for the GPU's memory and asks in a terminal)
#   ./setup.sh --models klein|ming|both   the image models to install, without asking (setup.sh
#                            asks in a terminal)
#   ./setup.sh --model-store shared|here   where the chat models you download are kept, without asking: ~/.rampart/models,
#                            shared with other Rampart apps, or ./models, so that all of it is in this folder (asked in a
#                            terminal on a first install)
#   ./setup.sh --https none|letsencrypt|files  how to serve https (asked in a terminal when the
#                            address is not this machine only), with --domain NAME for letsencrypt,
#                            --ssl-key FILE --ssl-cert FILE for files
#   ./setup.sh --sandbox yes|no|remove   Linux: set up the code sandbox the chat's code tools
#                            run in (bubblewrap; on Ubuntu 24.04+ this needs sudo once), skip
#                            it, or undo the system change it made (asked in a terminal).
#                            macOS: only checked (Seatbelt; no root, nothing installed)
#   ./setup.sh --momoe | --no-momoe   install MoMoE into ./momoe (or update it), or not, without
#                            asking: a second engine for the chat model, for large mixture-of-
#                            experts models on one graphics card plus system RAM, often 2-4x as fast
#                            as llama.cpp when the model does not fit on the card (Linux with NVIDIA,
#                            Apple silicon Macs, Windows with NVIDIA).  Asked in a terminal while it
#                            is not installed; recommended with an NVIDIA card of 32 GB or less.  The
#                            Models page then offers it (and can install or update it too).
#                            studio.conf MOMOE_DIR: use another folder
#   RAMPART=/path/to/bin/rampart ./setup.sh    use that rampart
#   RAMPART_INSTALLER=URL ./setup.sh           fetch rampart's installer script from URL
#                                              (default https://get.rampart.dev/)
#
# Weights come from public Hugging Face mirrors of Black Forest Labs' release and are
# checked against BFL's SHA-256 (weights.manifest).  If every mirror of a file is gone,
# set HF_TOKEN to a token whose account accepted the FLUX Kommunity License to fetch it
# from black-forest-labs directly.  The weights are under that license; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
# compiled bytecode goes into the project, never next to rampart's python (as engine/engine.sh)
export PYTHONPYCACHEPREFIX=$ROOT/engine/pycache

PYTHON=1 WEIGHTS=1 VERIFY=0 FP8=0 OWN_RAMPART=0 OPT_PORT= OPT_HOST= OPT_ENGINE_GPU= OPT_ENHANCER_GPU= OPT_MODELS= OPT_ENHANCER=
OPT_HTTPS= OPT_DOMAIN= OPT_SSL_KEY= OPT_SSL_CERT= OPT_CHAT_URL= OPT_CHAT_KEY= OPT_SANDBOX= OPT_STORE= MOMOE=
while [ $# -gt 0 ]; do
    case $1 in
        --no-python)  PYTHON=0 ;;
        --no-weights) WEIGHTS=0 ;;
        --verify)     VERIFY=1 ;;
        --fp8)        FP8=1 ;;
        --own-rampart) OWN_RAMPART=1 ;;
        --momoe)      MOMOE=1 ;;
        --no-momoe)   MOMOE=0 ;;
        --port=*)     OPT_PORT=${1#*=} ;;
        --host=*)     OPT_HOST=${1#*=} ;;
        --engine-gpu=*)   OPT_ENGINE_GPU=${1#*=} ;;
        --models=*)       OPT_MODELS=${1#*=} ;;
        --enhancer-gpu=*) OPT_ENHANCER_GPU=${1#*=} ;;
        --enhancer=*)     OPT_ENHANCER=${1#*=} ;;
        --https=*)    OPT_HTTPS=${1#*=} ;;
        --domain=*)   OPT_DOMAIN=${1#*=} ;;
        --ssl-key=*)  OPT_SSL_KEY=${1#*=} ;;
        --ssl-cert=*) OPT_SSL_CERT=${1#*=} ;;
        --chat-url=*) OPT_CHAT_URL=${1#*=} ;;
        --chat-key=*) OPT_CHAT_KEY=${1#*=} ;;
        --sandbox=*)  OPT_SANDBOX=${1#*=} ;;
        --model-store=*) OPT_STORE=${1#*=} ;;
        --port|--host|--engine-gpu|--enhancer-gpu|--enhancer|--models|--https|--domain|--ssl-key|--ssl-cert|--chat-url|--chat-key|--sandbox|--model-store)
            [ $# -gt 1 ] || { echo "$1 needs a value (see --help)" >&2; exit 1; }
            case $1 in
                --port) OPT_PORT=$2 ;; --host) OPT_HOST=$2 ;;
                --engine-gpu) OPT_ENGINE_GPU=$2 ;; --enhancer-gpu) OPT_ENHANCER_GPU=$2 ;; --enhancer) OPT_ENHANCER=$2 ;;
                --models) OPT_MODELS=$2 ;;
                --https) OPT_HTTPS=$2 ;; --domain) OPT_DOMAIN=$2 ;;
                --ssl-key) OPT_SSL_KEY=$2 ;; --ssl-cert) OPT_SSL_CERT=$2 ;; --chat-url) OPT_CHAT_URL=$2 ;; --chat-key) OPT_CHAT_KEY=$2 ;;
                --sandbox) OPT_SANDBOX=$2 ;; --model-store) OPT_STORE=$2 ;;
            esac; shift ;;
        -h|--help)    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
        *)            echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
    shift
done

say() { printf '\n== %s\n' "$*"; }
die() { echo "setup: $*" >&2; exit 1; }
ver_ge() {   # dotted version $1 >= $2
    awk -v a="$1" -v b="$2" 'BEGIN { split(a, x, "."); split(b, y, ".")
        for (i = 1; i <= 3; i++) { if (x[i] + 0 > y[i] + 0) exit 0; if (x[i] + 0 < y[i] + 0) exit 1 }
        exit 0 }'
}
resolve() {   # a path with every symlink followed (readlink -f is missing on older macOS)
    local p=$1 t
    while [ -L "$p" ]; do
        t=$(readlink "$p")
        case $t in /*) p=$t ;; *) p=$(dirname "$p")/$t ;; esac
    done
    echo "$(cd "$(dirname "$p")" && pwd -P)/$(basename "$p")"
}
conf_get() {   # a setting from studio.conf (empty if unset)
    sed -n "s/^$1=\([^ #]*\).*/\1/p" studio.conf 2>/dev/null | tail -1 | tr -d '"' || true
}
conf_set() {   # KEY VALUE [comment]: change KEY in studio.conf, keeping its comment, or add it
    if grep -q "^$1=" studio.conf; then
        awk -v k="$1" -v v="$2" 'index($0, k "=") == 1 { sub("^" k "=[^ #]*", k "=" v) } { print }' \
            studio.conf > studio.conf.tmp && cat studio.conf.tmp > studio.conf && rm -f studio.conf.tmp  # keeps its mode
    else
        printf '%s=%s%s\n' "$1" "$2" "${3:+   # $3}" >> studio.conf
    fi
}
TMPS=()
trap 'rm -rf ${TMPS[@]+"${TMPS[@]}"}' EXIT

# --- tools --------------------------------------------------------------------------
# curl downloads rampart's installer and the weights (macOS always has it; minimal Linux
# installs, containers and older Ubuntu desktops may not)
command -v curl >/dev/null || die "curl is needed to download rampart and the model weights, and it is not installed.
       Install it, then run ./setup.sh again:
           sudo apt install curl     (Debian, Ubuntu)
           sudo dnf install curl     (Fedora, RHEL)"

# --- platform and GPU (before anything is installed) -------------------------------
# The engine's PyTorch and the prompt enhancer bring their own CUDA libraries, so a
# Linux machine needs only the NVIDIA driver (580 series or newer, for CUDA 13), not
# the CUDA toolkit.  nvidia-smi comes with the driver's utilities and can be missing
# where the driver itself works (compute-only installs, containers), so it is not the test.
MIN_DRIVER=580
case "$(uname -s)/$(uname -m)" in
    Linux/*)
        PLATFORM=linux driver=
        if [ -r /proc/driver/nvidia/version ]; then
            driver=$(grep -oE ' [0-9]{3,}\.[0-9]+(\.[0-9]+)? ' /proc/driver/nvidia/version | head -1 | tr -d ' ' || true)
        elif ! { PATH=$PATH:/sbin:/usr/sbin ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1'; }; then
            die "no NVIDIA driver found (the Linux engine needs an NVIDIA GPU with driver $MIN_DRIVER or newer)"
        fi
        [ -z "$driver" ] && command -v nvidia-smi >/dev/null \
            && driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
        if [ -z "$driver" ]; then
            echo "warning: NVIDIA driver found but its version is unknown; Rampart Studio needs $MIN_DRIVER or newer"
        elif ! ver_ge "$driver" "$MIN_DRIVER"; then
            die "NVIDIA driver $driver is too old; Rampart Studio needs $MIN_DRIVER or newer (CUDA 13)"
        fi
        gpus=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | paste -sd ';' - || true)
        echo "NVIDIA driver ${driver:-?}${gpus:+; GPUs: $gpus}" ;;
    Darwin/arm64) PLATFORM=mac ;;
    MINGW*/x86_64|MSYS*/x86_64)   # Windows, in Git Bash (Git for Windows)
        PLATFORM=windows
        command -v nvidia-smi >/dev/null || die "no NVIDIA driver found (nvidia-smi); the Windows engine needs an NVIDIA GPU with driver $MIN_DRIVER or newer"
        driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r' || true)
        if [ -z "$driver" ]; then
            echo "warning: the NVIDIA driver's version is unknown; Rampart Studio needs $MIN_DRIVER or newer"
        elif ! ver_ge "$driver" "$MIN_DRIVER"; then
            die "NVIDIA driver $driver is too old; Rampart Studio needs $MIN_DRIVER or newer (CUDA 13)"
        fi
        gpus=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tr -d '\r' | paste -sd ';' - || true)
        echo "NVIDIA driver ${driver:-?}${gpus:+; GPUs: $gpus}" ;;
    *) die "unsupported platform $(uname -s)/$(uname -m): Linux with an NVIDIA GPU, an Apple silicon Mac, or Windows (in Git Bash)" ;;
esac
# Windows: programs and scripts have extensions, and paths with spaces (C:\Program Files) cannot
# go in studio.conf as they are (KEY=value lines): their short (8.3) form has none
EXE= CMD=
[ $PLATFORM = windows ] && EXE=.exe CMD=.cmd
nospace() { if [ $PLATFORM = windows ] && [[ $1 == *" "* ]]; then cygpath -u "$(cygpath -d "$1")"; else echo "$1"; fi; }

# --- web address ------------------------------------------------------------------
# asked for in a terminal (the current settings offered as the defaults), else kept as they
# are or set by --port/--host; a rerun changes only what differs
[ -f studio.conf ] || { cp studio.conf.example studio.conf; say "Created studio.conf (ports, GPUs): edit as needed"; }
valid_port() { [[ $1 =~ ^[0-9]+$ ]] && [ "$1" -ge 1 ] && [ "$1" -le 65535 ]; }
valid_host() {   # an IPv4 address (localhost: 127.0.0.1)
    local IFS=. o
    [[ $1 =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || return 1
    for o in $1; do [ "$o" -le 255 ] || return 1; done
}
ask() {   # QUESTION DEFAULT CHECK: the answer, asked again until CHECK accepts it
    local a
    while :; do
        read -r -p "$1 [$2]: " a || a=
        a=${a:-$2}; [ "$a" = localhost ] && a=127.0.0.1
        "$3" "$a" && { echo "$a"; return; }
        echo "  not valid: $a" >&2
    done
}
cur_port=$(conf_get WEB_PORT) cur_host=$(conf_get HOST)
if [ -z "$cur_host" ]; then   # settings from before HOST: BIND_ALL=1 listened on every interface
    if [ "$(conf_get BIND_ALL)" = 1 ]; then cur_host=0.0.0.0; else cur_host=127.0.0.1; fi
fi
cur_port=${cur_port:-8088}
[ "$OPT_HOST" = localhost ] && OPT_HOST=127.0.0.1
[ -z "$OPT_PORT" ] || valid_port "$OPT_PORT" || die "--port $OPT_PORT: give a number from 1 to 65535"
[ -z "$OPT_HOST" ] || valid_host "$OPT_HOST" || die "--host $OPT_HOST: give an IPv4 address (0.0.0.0: every interface)"
port=$OPT_PORT host=$OPT_HOST
if [ -t 0 ] && [ -z "$port$host" ]; then
    say "Web address (Enter keeps the value in brackets)"
    port=$(ask "Port for Rampart Studio" "$cur_port" valid_port)
    host=$(ask "Address to listen on (127.0.0.1: this machine only, 0.0.0.0: every interface)" "$cur_host" valid_host)
fi
port=${port:-$cur_port} host=${host:-$cur_host}
url="http://$host:$port/"; [ "$host" = 0.0.0.0 ] && url="http://$(hostname):$port/ (every interface)"
if [ "$port" != "$(conf_get WEB_PORT)" ] || [ "$host" != "$(conf_get HOST)" ] || grep -q '^BIND_ALL=' studio.conf; then
    conf_set WEB_PORT "$port" "Rampart Studio at http://<host>:WEB_PORT/"
    # settings from before HOST: its line takes BIND_ALL's place
    note="address to listen on: 127.0.0.1 this machine only, 0.0.0.0 every interface"
    if ! grep -q '^HOST=' studio.conf; then
        awk -v h="HOST=$host" -v n="$note" '/^BIND_ALL=/ && !done { printf "%-22s # %s\n", h, n; done = 1; next } { print }' \
            studio.conf > studio.conf.tmp && mv studio.conf.tmp studio.conf
    fi
    conf_set HOST "$host" "$note"
    awk '!/^BIND_ALL=/' studio.conf > studio.conf.tmp && mv studio.conf.tmp studio.conf
    echo "Web address: $url, saved in studio.conf"
    if { [ "$port" != "$cur_port" ] || [ "$host" != "$cur_host" ]; } && [ -f web_server/server.pid ] \
        && kill -0 "$(cat web_server/server.pid)" 2>/dev/null; then
        echo "Rampart Studio is running on the old address; restart it to use the new one: ./studio.sh restart"
    fi
else
    echo "Web address: $url, unchanged"
fi

# --- https ---------------------------------------------------------------------------
# Every request carries the session cookie, and signing in the password, so a Studio that other
# machines can reach should serve https: with Let's Encrypt (a domain name that points at this
# machine; ports 80 and 443, so studio.sh runs it with sudo), with certificate files, or not at all.
# Asked in a terminal when the address is not this machine only; --https and its values answer.
https_value() {   # an answer -> letsencrypt, files or none (empty if not one)
    case $(echo "$1" | tr 'A-Z' 'a-z') in
        1|letsencrypt|"let's encrypt") echo letsencrypt ;; 2|files) echo files ;; 3|none|no|off) echo none ;;
    esac
}
valid_https() { [ -n "$(https_value "$1")" ]; }
valid_domain() { [[ $1 =~ ^[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?(\.[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?)+$ ]]; }
valid_path() { [[ $1 == /* ]] && [[ $1 != *[[:space:]]* ]]; }
cur_https=$(conf_get HTTPS); cur_https=${cur_https:-none}
[ -z "$OPT_HTTPS" ] || valid_https "$OPT_HTTPS" || die "--https $OPT_HTTPS: give none, letsencrypt or files"
https=$(https_value "$OPT_HTTPS") domain=$OPT_DOMAIN ssl_key=$OPT_SSL_KEY ssl_cert=$OPT_SSL_CERT
if [ -t 0 ] && [ -z "$https" ] && [ "$host" != 127.0.0.1 ]; then
    say "HTTPS (Enter keeps the value in brackets)"
    echo "Rampart Studio is reachable from other machines, and signing in sends a password."
    echo "  1  Let's Encrypt       free certificates for a domain name that points at this machine"
    echo "                         (serves on port 443, with port 80 for renewals; started with sudo)"
    echo "  2  certificate files   a key and certificate you already have"
    echo "  3  none                plain http: passwords travel unencrypted (a trusted network only)"
    case $cur_https in letsencrypt) d=1 ;; files) d=2 ;; *) d=3 ;; esac
    https=$(https_value "$(ask "Serve https with" "$d" valid_https)")
    if [ "$https" = letsencrypt ]; then
        domain=$(ask "Domain name" "${domain:-$(conf_get DOMAIN)}" valid_domain)
    elif [ "$https" = files ]; then
        ssl_key=$(ask "Private key file (full path)" "${ssl_key:-$(conf_get SSL_KEY)}" valid_path)
        ssl_cert=$(ask "Certificate file, with its chain (full path)" "${ssl_cert:-$(conf_get SSL_CERT)}" valid_path)
    fi
fi
https=${https:-$cur_https}
if [ "$https" = letsencrypt ]; then
    domain=${domain:-$(conf_get DOMAIN)}
    valid_domain "$domain" || die "Let's Encrypt needs a domain name: --domain NAME"
    conf_set DOMAIN "$domain" "the domain name Let's Encrypt certifies (HTTPS=letsencrypt)"
    if [ "$port" != 443 ]; then
        conf_set WEB_PORT 443 "Rampart Studio at http(s)://<host>:WEB_PORT/"
        port=443
        echo "Web port: 443 (https), saved in studio.conf"
    fi
elif [ "$https" = files ]; then
    ssl_key=${ssl_key:-$(conf_get SSL_KEY)} ssl_cert=${ssl_cert:-$(conf_get SSL_CERT)}
    valid_path "$ssl_key" && valid_path "$ssl_cert" || die "https with files needs --ssl-key FILE --ssl-cert FILE (full paths, no spaces)"
    conf_set SSL_KEY "$ssl_key" "https private key (HTTPS=files)"
    conf_set SSL_CERT "$ssl_cert" "https certificate with its chain (HTTPS=files)"
    [ -r "$ssl_key" ] && [ -r "$ssl_cert" ] || echo "Note: $ssl_key or $ssl_cert cannot be read by you; Rampart Studio must be able to read both."
fi
[ "$https" = none ] && https_conf= || https_conf=$https
if [ "$https_conf" != "$(conf_get HTTPS)" ]; then
    conf_set HTTPS "$https_conf" "https: letsencrypt, files or empty for none (setup.sh asks)"
    echo "HTTPS: $https, saved in studio.conf"
else
    echo "HTTPS: $https, unchanged"
fi
[ "$https" = none ] && [ "$host" != 127.0.0.1 ] \
    && echo "Warning: Rampart Studio will serve plain http to other machines; passwords travel unencrypted."

# --- the chat's models ----------------------------------------------------------------
# Defined in the web page, not here: the Models page runs one with rampart's llama-server
# (rampart-langtools), and administrators add outside servers (OpenAI-compatible) in the chat's
# settings.  (A CHAT_URL left in studio.conf by an earlier setup is moved there by studio.sh.)
if [ -n "$OPT_CHAT_URL$OPT_CHAT_KEY" ]; then
    echo "Note: --chat-url and --chat-key are no longer used: add the chat's models in the web page"
    echo "      (the Models page, or the chat's Settings, Administration)."
fi

# --- GPUs ---------------------------------------------------------------------------
# With more than one NVIDIA GPU: which one runs the image engine (it uses one) and which
# the prompt enhancer (one, or several: llama.cpp splits its layers across them).  Asked in
# a terminal like the web address, with the current settings as the defaults, or on a first
# run a suggestion; otherwise set by --engine-gpu/--enhancer-gpu, or the suggestion when unset.
gpu_list=
[ $PLATFORM != mac ] && command -v nvidia-smi >/dev/null \
    && gpu_list=$(nvidia-smi --query-gpu=index,memory.total,compute_cap,name --format=csv,noheader,nounits 2>/dev/null | tr -d '\r' || true)
ngpu=$(printf '%s\n' "$gpu_list" | grep -c . || true)
if [ "$ngpu" -gt 1 ]; then
    # "index GB compute_cap" per GPU, the engine's choice first: the most memory (to the GB,
    # so two 12 GB cards count as equal), then the newest architecture
    ranked=$(printf '%s\n' "$gpu_list" | awk -F', *' '{ printf "%s %d %s\n", $1, ($2 + 0) / 1024 + 0.5, $3 + 0 }' | sort -k2,2nr -k3,3gr)
    gpu_ids=" $(printf '%s\n' "$gpu_list" | cut -d, -f1 | tr '\n' ' ')"
    rec_engine=$(echo "$ranked" | head -1 | cut -d' ' -f1)
    # the enhancer needs about 6.3 GB (an 8 GB card): the largest other GPU that holds it, or the fewest other
    # GPUs that do together, or else the engine's GPU (the engine then takes what is left)
    rec_enhancer=$(echo "$ranked" | tail -n +2 | awk -v e="$rec_engine" '
        { gb += $2; ids = ids (ids == "" ? "" : ",") $1; if (gb >= 8) { print ids; found = 1; exit } }
        END { if (!found) print e }')
    valid_gpu() { [[ $1 =~ ^[0-9]+$ ]] && [[ $gpu_ids == *" $1 "* ]]; }
    valid_gpus() {   # one GPU, or several separated by commas, each once
        local IFS=, g seen=" "
        [[ $1 =~ ^[0-9]+(,[0-9]+)*$ ]] || return 1
        for g in $1; do valid_gpu "$g" && [[ $seen != *" $g "* ]] || return 1; seen+="$g "; done
    }
    gpu_name() { local IFS=, g out=; for g in $1; do out+="${out:+ + }$(printf '%s\n' "$gpu_list" | awk -F', *' -v i="$g" '$1 == i { print $4 }')"; done; echo "$out"; }
    cur_engine=$(conf_get ENGINE_GPU) cur_enhancer=$(conf_get ENHANCER_GPU)
    valid_gpu "$cur_engine" || cur_engine=$rec_engine
    valid_gpus "$cur_enhancer" || cur_enhancer=$rec_enhancer
    [ -z "$OPT_ENGINE_GPU" ] || valid_gpu "$OPT_ENGINE_GPU" || die "--engine-gpu $OPT_ENGINE_GPU: give one GPU number from nvidia-smi ($(echo $gpu_ids))"
    [ -z "$OPT_ENHANCER_GPU" ] || valid_gpus "$OPT_ENHANCER_GPU" || die "--enhancer-gpu $OPT_ENHANCER_GPU: give one GPU number from nvidia-smi, or several like 0,1 ($(echo $gpu_ids))"
    engine_gpu=$OPT_ENGINE_GPU enhancer_gpu=$OPT_ENHANCER_GPU
    if [ -t 0 ] && [ -z "$engine_gpu$enhancer_gpu" ]; then
        say "GPUs (Enter keeps the value in brackets)"
        printf '%s\n' "$gpu_list" | awk -F', *' '{ m = $2 + 0; printf "  %s  %-30s %s\n", $1, $4, m ? sprintf("%.0f GB", m / 1024) : "" }'
        echo "The image engine runs on one GPU.  The prompt enhancer needs about 6.3 GB: on a GPU of its"
        echo "own the engine keeps all of the other, or it can be split across several (like 0,1)."
        engine_gpu=$(ask "GPU for the image engine" "$cur_engine" valid_gpu)
        enhancer_gpu=$(ask "GPU(s) for the prompt enhancer" "$cur_enhancer" valid_gpus)
    fi
    engine_gpu=${engine_gpu:-$cur_engine} enhancer_gpu=${enhancer_gpu:-$cur_enhancer}
    gpus_text="engine on $engine_gpu ($(gpu_name "$engine_gpu")), enhancer on $enhancer_gpu ($(gpu_name "$enhancer_gpu"))"
    if [ "$engine_gpu" != "$(conf_get ENGINE_GPU)" ] || [ "$enhancer_gpu" != "$(conf_get ENHANCER_GPU)" ]; then
        old_gpus="$(conf_get ENGINE_GPU)/$(conf_get ENHANCER_GPU)"
        conf_set ENGINE_GPU "$engine_gpu"
        conf_set ENHANCER_GPU "$enhancer_gpu"
        echo "GPUs: $gpus_text, saved in studio.conf"
        if [ "$old_gpus" != / ] && [ -f web_server/server.pid ] && kill -0 "$(cat web_server/server.pid)" 2>/dev/null; then
            echo "Rampart Studio is running on the old GPUs; restart it to use the new ones: ./studio.sh restart"
        fi
    else
        echo "GPUs: $gpus_text, unchanged"
    fi
fi

# --- prompt enhancer ----------------------------------------------------------------
# Who writes the Images page's enhanced captions (studio.conf PROMPT_ENHANCER).  pup, FLUX 3 Image
# Klein's prompt upsampler, writes the best ones but holds about 7 GB of GPU memory all the time;
# the chat model Rampart Studio runs can write them instead (nearly as good, with pup's
# instructions and examples), which leaves that memory to the chat model and the images.
# Measured on a 12 GB card (2026-12): pup, the engine and a chat model do not fit together.  Needed
# with pup: about 1 GB (desktop) + 5 (engine) + 3-10 (chat model) + 7 (pup) + 1 (margin):
# under 24 GB recommend chat strongly, 24-31 GB recommend chat, 32 GB or more pup.  The memory
# counted is the enhancer's GPU(s) (where the chat model runs too), or on a Mac the share of
# memory the GPU may use (all of it less max(8 GB, 10%), as the Models page counts it).
enhancer_mem=
if [ $PLATFORM = mac ]; then
    m=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
    [ "$m" -gt 0 ] && enhancer_mem=$(( m - (m / 10 > 8 ? m / 10 : 8) ))
elif [ -n "$gpu_list" ]; then
    ids=${enhancer_gpu:-$(printf '%s\n' "$gpu_list" | head -1 | cut -d, -f1)}
    if printf '%s\n' "$gpu_list" | grep -q 'N/A'; then
        # a GPU with no memory of its own (DGX Spark's GB10, Jetson): the system's, less a share for it
        m=$(( $(awk '/^MemTotal:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0) / 1048576 ))
        [ "$m" -gt 0 ] && enhancer_mem=$(( m - (m / 10 > 8 ? m / 10 : 8) ))
    else
        enhancer_mem=$(printf '%s\n' "$gpu_list" | awk -F', *' -v ids=",$ids," 'index(ids, "," $1 ",") { m += $2 } END { printf "%d", m / 1024 + 0.5 }')
    fi
fi
if [ -z "$enhancer_mem" ] || [ "$enhancer_mem" -ge 32 ]; then rec_enh=pup enh_why=""
elif [ "$enhancer_mem" -ge 24 ]; then rec_enh=chat enh_why="recommended with ${enhancer_mem} GB: pup would take 7 GB the chat model could use"
else rec_enh=chat enh_why="strongly recommended with ${enhancer_mem} GB: pup, the image engine and a chat model do not fit together"; fi
valid_enhancer() { case $1 in pup|chat|none) return 0 ;; *) return 1 ;; esac; }
[ -z "$OPT_ENHANCER" ] || valid_enhancer "$OPT_ENHANCER" || die "--enhancer $OPT_ENHANCER: give pup, chat or none"
cur_enh=$(conf_get PROMPT_ENHANCER)
enh=$OPT_ENHANCER
if [ -t 0 ] && [ -z "$enh" ]; then
    say "Prompt enhancer (Enter keeps the value in brackets)"
    echo "  pup   FLUX's own prompt upsampler: the best captions; about 7 GB of GPU memory, always"
    echo "  chat  the chat model Rampart Studio runs writes them (nearly as good); no memory of its"
    echo "        own, and only while an administrator has a chat model running (the Models page)"
    echo "  none  prompts go to the image model as written"
    [ -n "$enhancer_mem" ] && echo "This GPU has ${enhancer_mem} GB for it: $rec_enh${enh_why:+ ($enh_why)}"
    enh=$(ask "Enhancer" "${cur_enh:-$rec_enh}" valid_enhancer)
fi
enh=${enh:-${cur_enh:-$rec_enh}}
if [ "$enh" != "$cur_enh" ]; then
    conf_set PROMPT_ENHANCER "$enh" "who writes the Images page's enhanced captions: pup, chat or none (setup.sh recommends)"
    echo "Prompt enhancer: $enh, saved in studio.conf${enh_why:+ ($rec_enh $enh_why)}"
    if [ -n "$cur_enh" ] && [ -f web_server/server.pid ] && kill -0 "$(cat web_server/server.pid)" 2>/dev/null; then
        echo "Rampart Studio is running with the old setting; restart it to use the new one: ./studio.sh restart"
    fi
else
    echo "Prompt enhancer: $enh, unchanged"
fi
[ "$enh" = pup ] && [ "$rec_enh" = chat ] && echo "Note: $enh_why; consider ./setup.sh --enhancer chat"

# --- where chat models are kept --------------------------------------------------------
# rampart's store, which other rampart programs use too, or ./models: then what Rampart Studio downloads is all in its own
# folder.  Asked on a first install; later --model-store changes it (models already downloaded stay where they are).
valid_store() { case $1 in shared|here) return 0 ;; *) return 1 ;; esac; }
[ -z "$OPT_STORE" ] || valid_store "$OPT_STORE" || die "--model-store $OPT_STORE: give shared or here"
cur_store=$(conf_get MODEL_STORE) store=$OPT_STORE
if [ -t 0 ] && [ -z "$store" ] && [ ! -e web_server/data/llm ]; then
    say "Chat models (Enter keeps the value in brackets)"
    echo "  Where to keep the chat models you download, for llama.cpp and MoMoE (often 5 to 100 GB each):"
    echo "    shared  ~/.rampart/models. Preferred: other Rampart apps can use the same models"
    echo "    here    $ROOT/models. Everything is in Rampart Studio's folder,"
    echo "            so deleting the folder removes the models too"
    d=shared; [ -z "$cur_store" ] || d=here
    store=$(ask "Keep models (shared/here)" $d valid_store)
fi
case $store in shared) store= ;; here) store=models ;; *) store=$cur_store ;; esac
if [ "$store" != "$cur_store" ]; then
    conf_set MODEL_STORE "$store" "chat models are kept here (empty: ~/.rampart/models, shared with other Rampart apps)"
    [ ! -e web_server/data/llm/models.json ] || echo "Models already downloaded stay where they are, and can still be used."
fi
case $store in "") store_text="~/.rampart/models, shared with other Rampart apps" ;; /*) store_text=$store ;; *) store_text=$ROOT/$store ;; esac
echo "Chat models: kept in $store_text"

# --- MoMoE ----------------------------------------------------------------------------
# A second engine for the chat model (installed at the end, see below).  Asked in a terminal while it
# is not installed; recommended on Linux or Windows with an NVIDIA card of 32 GB or less (an RTX 5090
# too), where large mixture-of-experts models do not fit on the card and MoMoE is often 2-4x as fast
# as llama.cpp.  Not recommended where the GPU shares the system's memory (Mac, GB10): there the two
# are about as fast.  Without a terminal and without --momoe, nothing is installed.
momoe_dir=$(conf_get MOMOE_DIR)
case $momoe_dir in "") momoe_dir=$ROOT/momoe ;; /*|[A-Za-z]:*) ;; *) momoe_dir=$ROOT/$momoe_dir ;; esac
momoe_max=$(printf '%s\n' "$gpu_list" | awk -F', *' '$2 ~ /^[0-9]+$/ { if ($2 + 0 > m) m = $2 + 0 } END { print m + 0 }')
rec_momoe=no momoe_why=""
if [ $PLATFORM != mac ] && [ -n "$gpu_list" ] && ! printf '%s\n' "$gpu_list" | grep -q 'N/A' \
   && [ "$momoe_max" -gt 0 ] && [ "$momoe_max" -le 34000 ]; then
    rec_momoe=yes momoe_why="recommended: the largest card here has $(( (momoe_max + 512) / 1024 )) GB"
elif [ $PLATFORM = mac ] || printf '%s\n' "$gpu_list" | grep -q 'N/A'; then
    momoe_why="the GPU here shares the system's memory, so MoMoE and llama.cpp are about as fast"
elif [ -n "$gpu_list" ]; then
    momoe_why="the cards here have more than 32 GB, so most models fit on them"
fi
valid_yn() { case $1 in yes|no|y|n) return 0 ;; *) return 1 ;; esac; }
MIN_MOMOE=0.1.5        # as MIN_VERSION in web_server/lib/studio-momoe.js
momoe_version() {   # of the MoMoE in folder $1: a release's, or a git clone's from its tags; empty when it cannot be told
    if [ -f "$1/RELEASE.json" ]; then sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$1/RELEASE.json" | head -n 1
    else git -C "$1" describe --tags --match 'momoe-*' 2>/dev/null | sed 's/^momoe-//' || true; fi
}
# a MoMoE already on this machine, the `momoe` command's or in ~/momoe, that Studio could use -> momoe_found, momoe_found_v
# (not on Windows, where MoMoE's setup moves model files between the installs it knows of)
momoe_found= momoe_found_v=
momoe_shared=$(conf_get MOMOE_SHARED)
if [ $PLATFORM != windows ] && [ -z "$(conf_get MOMOE_DIR)" ] && [ ! -e "$momoe_dir" ]; then
    c=$(command -v momoe || true)
    for d in "${c:+$(dirname "$(resolve "$c" 2>/dev/null)")}" "$HOME/momoe"; do
        [ -n "$d" ] && [ -x "$d/momoe" ] && [ -f "$d/setup.py" ] || continue
        v=$(momoe_version "$d")
        if [ -z "$v" ]; then echo "MoMoE: one is in $d, but not which version, so Rampart Studio does not offer to use it"
        elif ! ver_ge "$v" $MIN_MOMOE; then echo "MoMoE: $v is in $d; Rampart Studio needs $MIN_MOMOE or newer"
        elif [ ! -d "$d/.venv" ]; then echo "MoMoE: $v is in $d, but is not set up (momoe setup)"
        elif [[ $d == *[[:space:]#\"]* ]]; then continue       # studio.conf could not hold it
        else momoe_found=$d momoe_found_v=$v; break; fi
    done
fi
valid_momoe() { case $1 in fresh|use|no) return 0 ;; *) return 1 ;; esac; }
if [ "$momoe_shared" = yes ]; then
    echo "MoMoE: the copy in $momoe_dir, which is not Rampart Studio's own, so it is left as it is (update it with its"
    echo "       ./update.sh).  For a copy of Studio's own: remove MOMOE_DIR and MOMOE_SHARED from studio.conf, then ./setup.sh --momoe"
    MOMOE=0
elif [ -n "$momoe_found" ] && [ "$MOMOE" != 0 ] && [ -t 0 ] && [ $PLATFORM != cpu ]; then
    say "MoMoE (Enter keeps the value in brackets)"
    echo "  A second engine for the chat model, beside llama.cpp, for large mixture-of-experts models on one"
    echo "  graphics card plus system RAM. MoMoE $momoe_found_v is already on this machine, in $momoe_found."
    echo "    fresh  a copy for Rampart Studio alone, in $momoe_dir (about 0.8 GB). Preferred: Studio then updates it"
    echo "           with itself, and neither changes the other"
    echo "    use    the one that is there. You update it yourself; Studio adds its models' settings to it"
    echo "    no     without MoMoE"
    [ -n "$momoe_why" ] && echo "This machine: $rec_momoe ($momoe_why)"
    d=fresh; [ "$MOMOE" = 1 ] || [ $rec_momoe = yes ] || d=no
    a=$(ask "MoMoE (fresh/use/no)" $d valid_momoe)
    case $a in
        fresh) MOMOE=1 ;;
        use) MOMOE=0 momoe_dir=$momoe_found
             conf_set MOMOE_DIR "$momoe_found" "the MoMoE Rampart Studio uses (empty: ./momoe)"
             conf_set MOMOE_SHARED yes "MOMOE_DIR is not Studio's own: Studio does not update it"
             echo "MoMoE $momoe_found_v in $momoe_found: the Models page offers it as an engine for the chat model." ;;
        *) MOMOE=0 ;;
    esac
elif [ -z "$MOMOE" ] && [ -f "$momoe_dir/RELEASE.json" ]; then
    echo "MoMoE: installed in $momoe_dir (./setup.sh --momoe, or the Models page, updates it)"
elif [ -z "$MOMOE" ] && [ -t 0 ] && [ $PLATFORM != cpu ]; then
    say "MoMoE (Enter keeps the value in brackets)"
    echo "  A second engine for the chat model, beside llama.cpp: it runs large mixture-of-experts"
    echo "  models on one graphics card plus system RAM, keeping the experts the model is using on the"
    echo "  GPU and the rest in RAM. With a model larger than the card it is often two to four times as"
    echo "  fast as llama.cpp. About 0.8 GB, into $momoe_dir; the Models page offers it."
    [ -n "$momoe_why" ] && echo "This machine: $rec_momoe ($momoe_why)"
    a=$(ask "Install MoMoE (yes/no)" "$rec_momoe" valid_yn)
    case $a in y|yes) MOMOE=1 ;; *) MOMOE=0 ;; esac
fi

# --- models -------------------------------------------------------------------------
# FLUX 3 Image Klein, Ming-Image or both (Studio's Model box switches between them; one is loaded
# at a time).  Asked in a terminal with the current choice as the default.  The weights differ by
# platform: Comfy-Org's INT8 files for NVIDIA GPUs, mlx-community's 8-bit MLX files on a Mac.
models_name() { case $1 in klein) echo "FLUX 3 Image Klein" ;; ming) echo "Ming-Image" ;; *) echo "FLUX 3 Image Klein and Ming-Image" ;; esac; }
models_value() {   # an answer -> klein, ming or ming,klein (empty if not one); with both, Ming-Image
    #                  first: the engine loads the first at start, and Ming-Image is the default
    case $(echo "$1" | tr 'A-Z' 'a-z' | tr -d ' ') in
        1|klein|flux) echo klein ;; 2|ming) echo ming ;; 3|both|all|klein,ming|ming,klein) echo ming,klein ;;
    esac
}
valid_models() { [ -n "$(models_value "$1")" ]; }
cur_models=$(conf_get MODELS); cur_models=$(models_value "${cur_models:-klein}"); cur_models=${cur_models:-klein}
[ -z "$OPT_MODELS" ] || valid_models "$OPT_MODELS" || die "--models $OPT_MODELS: give klein, ming or both"
models=$(models_value "$OPT_MODELS")
if [ -t 0 ] && [ -z "$models" ]; then
    say "Image models (Enter keeps the value in brackets)"
    if [ $PLATFORM = mac ]; then
        echo "  1  FLUX 3 Image Klein   about 21 GB; generates and edits (FLUX Kommunity License)"
        echo "  2  Ming-Image           about 28 GB; generates and edits, strong on text and design (MIT);"
        echo "                          slower than Klein, and best with 64 GB of memory (48 GB at least)"
    else
        echo "  1  FLUX 3 Image Klein   about 15 GB; generates and edits (FLUX Kommunity License)"
        echo "  2  Ming-Image           about 25 GB; generates and edits, strong on text and design (MIT)"
    fi
    echo "  3  both                 Studio's Model box switches between them"
    case $cur_models in klein) d=1 ;; ming) d=2 ;; *) d=3 ;; esac
    models=$(models_value "$(ask "Install which" "$d" valid_models)")
fi
models=${models:-$cur_models}
old_models=$(conf_get MODELS)
if [ "$models" != "$old_models" ]; then
    conf_set MODELS "$models" "image models installed: klein, ming or ming,klein (setup.sh asks); the first is the default"
    echo "Models: $(models_name "$models"), saved in studio.conf"
    if [ -n "$old_models" ] && [ -f web_server/server.pid ] && kill -0 "$(cat web_server/server.pid)" 2>/dev/null; then
        echo "Rampart Studio is running with other models; restart it after setup: ./studio.sh restart"
    fi
else
    echo "Models: $(models_name "$models"), unchanged"
fi

# --- rampart ------------------------------------------------------------------------
# The first rampart of at least MIN_RAMPART from: $RAMPART, the one setup.sh chose before
# (studio.conf), ./rampart, the PATH, ~/.rampart and /usr/local/rampart.  With none,
# install one for Rampart Studio alone into ./rampart.  Its modules come from its own tree.
MIN_RAMPART=0.8.4      # 0.8.4: a browser test that fails no longer leaves Chrome running and its profile filling the sandbox's /tmp
RAMPART_INSTALLER=${RAMPART_INSTALLER:-https://get.rampart.dev/}
rampart_version() { "$1" --version 2>/dev/null | awk '$1 == "version:" { print $2; exit }'; }

install_rampart() {
    local tmp bundle
    [ $PLATFORM = windows ] && die "rampart $MIN_RAMPART or newer was not found.  Install rampart for Windows (it goes in
       C:\\Program Files\\rampart), or point setup.sh at one: RAMPART=/c/path/to/bin/rampart.exe ./setup.sh"
    tmp=$(mktemp -d); TMPS+=("$tmp")
    say "Installing rampart into $ROOT/rampart"
    curl -fsSL "$RAMPART_INSTALLER" -o "$tmp/get-rampart.sh" || die "could not download the rampart installer from $RAMPART_INSTALLER"
    (cd "$tmp" && RAMPART_NO_RUN=1 sh get-rampart.sh) || die "could not download rampart"
    bundle=$(ls "$tmp"/rampart-install-* | grep -v '\.sha1$' | head -1)
    # an installer with --prefix installs there without touching PATH, shell files or /usr/local
    if ! "$bundle" --help 2>/dev/null | grep -q -- '--prefix'; then
        cat >&2 <<EOF
setup: rampart $MIN_RAMPART or newer was not found, and this rampart installer cannot yet
       install into a directory of its own choosing.  Install rampart, then run ./setup.sh again:
           curl -fsSL https://get.rampart.dev/ | sh
       (or point setup.sh at a rampart elsewhere: RAMPART=/path/to/bin/rampart ./setup.sh)
EOF
        exit 1
    fi
    # created first: the installer asks for root for any prefix under /usr/ (as a clone in
    # /usr/local/src would be) unless the user already owns that directory
    mkdir -p "$ROOT/rampart"
    "$bundle" --auto --prefix "$ROOT/rampart" || die "the rampart installer failed"
}

RAMPART_SET=${RAMPART:-}
conf_rampart=$(conf_get RAMPART)
RAMPART= rejected=
candidates=("$RAMPART_SET" "$conf_rampart" "$ROOT/rampart/bin/rampart$EXE" "$(command -v rampart || true)"
            "$HOME/.rampart/bin/rampart$EXE" /usr/local/rampart/bin/rampart)
[ $PLATFORM = windows ] && candidates+=("$(cygpath -u "${PROGRAMFILES:-C:\\Program Files}")/rampart/bin/rampart.exe")
if [ $OWN_RAMPART = 1 ]; then
    [ -z "$RAMPART_SET" ] || die "--own-rampart and RAMPART= cannot be used together"
    candidates=("$ROOT/rampart/bin/rampart")
fi
upgradable=
for r in "${candidates[@]}"; do
    [ -n "$r" ] && [ -x "$r" ] || continue
    v=$(rampart_version "$r")
    if [ -n "$v" ] && ver_ge "$v" "$MIN_RAMPART"; then RAMPART=$r; break; fi
    rejected+="  $r: version ${v:-unknown}"$'\n'
    # a 0.8.x older than MIN_RAMPART is updated in place (rampart --upgrade), not replaced by a second rampart here
    case $v in 0.8.*) [ -z "$upgradable" ] && upgradable=$r ;; esac
done
if [ -z "$RAMPART" ] && [ -n "$upgradable" ] && [ $OWN_RAMPART = 0 ]; then
    cat >&2 <<EOF
setup: Rampart Studio needs rampart $MIN_RAMPART or newer; $upgradable is $(rampart_version "$upgradable").
       Upgrade it, then run ./setup.sh again:
           $upgradable --upgrade          (with sudo if you cannot write to it)
       (or have setup.sh install a rampart of its own in ./rampart: ./setup.sh --own-rampart)
EOF
    exit 1
fi
[ -n "$RAMPART_SET" ] && [ "$RAMPART" != "$RAMPART_SET" ] && die "RAMPART=$RAMPART_SET is not rampart $MIN_RAMPART or newer"
if [ -z "$RAMPART" ]; then
    [ -n "$rejected" ] && printf 'rampart older than %s, not used:\n%s' "$MIN_RAMPART" "$rejected"
    install_rampart
    RAMPART=$ROOT/rampart/bin/rampart
fi
case $RAMPART in /*) ;; *) RAMPART=$PWD/$RAMPART ;; esac
RAMPART=$(nospace "$RAMPART")
RAMPART_HOME=$(nospace "$(dirname "$(dirname "$(resolve "$RAMPART")")")")   # its install tree: bin/, modules/
echo "rampart $(rampart_version "$RAMPART") at $RAMPART_HOME"

# modules, by exact package name (an alias like rampart-llamacpp asks which build).  On
# Linux the enhancer needs llama.cpp's CUDA 13 build, which runs on the CUDA libraries
# installed with PyTorch into engine/pylib (studio.sh puts them on LD_LIBRARY_PATH).
modules=() extra=()
# a rampart of Rampart Studio's own gets every module (without the CUDA builds, chosen below): the chat's model can read
# about all of them and write programs with them in its sandbox.  Another one is only given what Studio uses, and
# rampart-chromeview (0.4 MB), with which the model tries the web pages it makes in a browser.
if [ "$RAMPART_HOME" -ef "$ROOT/rampart" ]; then
    [ -e "$RAMPART_HOME/modules/rampart-chromeview.js" ] && [ -e "$RAMPART_HOME/modules/rampart-treesitter.so" ] || modules+=(all)
elif [ ! -e "$RAMPART_HOME/modules/rampart-chromeview.js" ]; then
    extra+=(rampart-chromeview)
fi
[ -e "$RAMPART_HOME/bin/python3r$CMD" ] && [ -e "$RAMPART_HOME/bin/pip3r$CMD" ] \
    && [ -e "$RAMPART_HOME/modules/rampart-python.so" ] || modules+=(rampart-python)
# not in a basic install (rampart 0.8.0's installer leaves them for rampart --install): sign-in
# (the web server's authMod) and the chat's model client
[ -e "$RAMPART_HOME/modules/rampart-auth.so" ] || modules+=(rampart-auth)
[ -e "$RAMPART_HOME/modules/rampart-llm.js" ] || modules+=(rampart-llm)
if [ $PLATFORM = windows ]; then
    # Windows: the CUDA builds are folders beside the module (llamacpp-cu13/ggml-cuda.dll)
    [ -e "$RAMPART_HOME/modules/rampart-llamacpp.so" ] && [ -e "$RAMPART_HOME/modules/llamacpp-cu13/ggml-cuda.dll" ] \
        || die "this rampart lacks llama.cpp's CUDA 13 build (modules/llamacpp-cu13); install rampart-langtools-cu13"
elif [ $PLATFORM = linux ] && [ -e "$RAMPART_HOME/modules/rampart-llamacpp.so" ] \
       && [ -e "$RAMPART_HOME/modules/llamacpp-cu13/libggml-cuda.so" ]; then
    :   # langtools with its GPU builds beside it (llamacpp-cuNN/), chosen when loaded: CUDA 13 is there
elif [ $PLATFORM = linux ]; then
    # older langtools: rampart-llamacpp.so is a link to the build installed
    llama=$(readlink "$RAMPART_HOME/modules/rampart-llamacpp.so" 2>/dev/null || true)
    case $llama in
        *_cu13.so) ;;
        *_cu12.so) die "this rampart has llama.cpp's CUDA 12 build; Rampart Studio needs the CUDA 13 one:
           $RAMPART --install rampart-langtools-cu13
       (this switches every program that uses this rampart to the CUDA 13 build)" ;;
        *) modules+=(rampart-langtools-cu13) ;;   # missing, or the CPU build
    esac
else
    [ -e "$RAMPART_HOME/modules/rampart-llamacpp.so" ] || modules+=(rampart-langtools)
fi
if [ ${#extra[@]} -gt 0 ]; then         # good to have: nothing stops without it
    if [ -w "$RAMPART_HOME/bin" ] && [ -w "$RAMPART_HOME/modules" ]; then
        "$RAMPART" --install "${extra[@]}" || echo "note: rampart --install ${extra[*]} failed; the chat's model cannot try its web pages in a browser"
    else
        echo "note: ${extra[*]} is not in $RAMPART_HOME, which you cannot write to; to let the chat's model try its web pages"
        echo "      in a browser:  sudo $RAMPART --install ${extra[*]}"
    fi
fi
if [ ${#modules[@]} -gt 0 ]; then
    if [ -w "$RAMPART_HOME/bin" ] && [ -w "$RAMPART_HOME/modules" ]; then
        say "Installing rampart modules: ${modules[*]}"
        "$RAMPART" --install "${modules[@]}" || die "rampart --install ${modules[*]} failed"
    else
        die "rampart at $RAMPART_HOME needs ${modules[*]}, and you cannot write to it.  Either run
           sudo $RAMPART --install ${modules[*]}
       or install a rampart of its own, in ./rampart:  ./setup.sh --own-rampart
       or use another rampart of your own:  RAMPART=/path/to/bin/rampart ./setup.sh"
    fi
fi

PY3R=$RAMPART_HOME/bin/python3r$CMD PIP3R=$RAMPART_HOME/bin/pip3r$CMD
pyver=$("$PY3R" -c 'import sys; print("%d.%d" % sys.version_info[:2])' | tr -d '\r')
[ "$pyver" = 3.11 ] || die "rampart's python is $pyver; Rampart Studio's packages are pinned for 3.11"
echo "Rampart Studio setup: $PLATFORM, rampart $(rampart_version "$RAMPART"), python $pyver"

# --- python packages ----------------------------------------------------------------
# Pinned to the versions Rampart Studio is tested with.  TORCH_INDEX picks the CUDA build
# (cu130 needs an NVIDIA driver from the 580 series or newer).
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
if [ $PLATFORM != mac ]; then
    REQS="torch==2.14.1 @$TORCH_INDEX; transformers==5.20.2 safetensors==0.8.0 pillow==13.0.0 numpy==2.4.6; comfy-kitchen==0.2.37 --no-deps"
else
    REQS="mflux==0.23.0 mlx==0.32.4 pillow<13"
fi
PYLIB=engine/pylib
STAMP=$PYLIB/.ris-requirements

if [ $PYTHON = 1 ]; then
    if [ -f $STAMP ] && [ "$(cat $STAMP)" = "$REQS" ]; then
        say "Python packages: up to date ($PYLIB)"
    else
        say "Python packages -> $PYLIB (a few GB; rampart's own site-packages are not touched)"
        rm -rf $PYLIB engine/pycache
        if [ $PLATFORM != mac ]; then
            "$PIP3R" install --target $PYLIB torch==2.14.1 --index-url "$TORCH_INDEX"
            "$PIP3R" install --target $PYLIB transformers==5.20.2 safetensors==0.8.0 pillow==13.0.0 numpy==2.4.6
            "$PIP3R" install --target $PYLIB --no-deps comfy-kitchen==0.2.37   # INT8 kernels
        else
            "$PIP3R" install --target $PYLIB mflux==0.23.0 mlx==0.32.4 "pillow<13"
        fi
        echo "$REQS" > $STAMP
    fi
    if [ $PLATFORM = linux ]; then
        # cuDNN loads its parts by their full version (libcudnn_graph.so.9.24.0) before the
        # major one, so a system cuDNN of the same version would be found first (Debian's
        # libcudnn9-cuda-12, built for CUDA 12); give PyTorch's copies those names as well
        cudnn=$(ls -d $PYLIB/nvidia_cudnn_cu13-*.dist-info 2>/dev/null | sed -E 's/.*-9\.([0-9]+\.[0-9]+).*/\1/' | head -1 || true)
        if [ -n "$cudnn" ]; then
            for f in $PYLIB/nvidia/cudnn/lib/libcudnn*.so.9; do ln -sfn "$(basename "$f")" "$f.$cudnn"; done
        fi
    fi
fi

# --- weights ------------------------------------------------------------------------
if command -v sha256sum >/dev/null; then sha256() { sha256sum "$1" | cut -d' ' -f1; }
else sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi
fsize() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }

OK=weights/.verified   # "sha256 path" of files already checked
mkdir -p weights
touch $OK

verified() { grep -qx "$1 $2" $OK; }
# earlier versions of a file that an install may keep ("accept" lines): "sha256:size" each
accepted() { awk -v d="$1" '$1 == "accept" && $4 == d { print $2 ":" $3 }' weights.manifest; }
# the file is there at the manifest's size or an accepted earlier one's (not yet checked)
present() {   # size dest
    local have alt
    [ -f "weights/$2.part" ] && [ "$(fsize "weights/$2.part")" = "$1" ] && return 0   # finished, unchecked
    [ -f "weights/$2" ] || return 1
    have=$(fsize "weights/$2")
    [ "$have" = "$1" ] && return 0
    for alt in $(accepted "$2"); do [ "$have" = "${alt#*:}" ] && return 0; done
    return 1
}

fetch() {   # sha256 size dest sources...
    local sum=$1 size=$2 rel=$3 dest=weights/$3; shift 3
    if [ -f "$dest" ] && [ "$(fsize "$dest")" = "$size" ]; then
        if [ $VERIFY = 0 ] && verified "$sum" "$dest"; then return 0; fi
        printf '  checking  %s\n' "$dest"
        if [ "$(sha256 "$dest")" = "$sum" ]; then
            verified "$sum" "$dest" || echo "$sum $dest" >> $OK
            return 0
        fi
        echo "  checksum mismatch, downloading again: $dest"
        rm -f "$dest"
    fi
    local alt
    if [ -f "$dest" ]; then   # an earlier version the manifest accepts
        for alt in $(accepted "$rel"); do
            [ "$(fsize "$dest")" = "${alt#*:}" ] || continue
            if [ $VERIFY = 0 ] && verified "${alt%%:*}" "$dest"; then return 0; fi
            printf '  checking  %s\n' "$dest"
            if [ "$(sha256 "$dest")" = "${alt%%:*}" ]; then
                verified "${alt%%:*}" "$dest" || echo "${alt%%:*} $dest" >> $OK
                return 0
            fi
        done
    fi
    # a download that finished in an earlier run without being checked
    if [ -f "$dest.part" ] && [ "$(fsize "$dest.part")" = "$size" ] && [ "$(sha256 "$dest.part")" = "$sum" ]; then
        mv "$dest.part" "$dest"
        echo "$sum $dest" >> $OK
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    local src repo path auth
    for src in "$@"; do
        repo=${src%%::*} path=${src#*::} auth=()
        if [ "${repo%%/*}" = black-forest-labs ]; then
            [ -n "${HF_TOKEN:-}" ] || continue
            auth=(-H "Authorization: Bearer $HF_TOKEN")
        fi
        printf '  fetching  %s  (%s MB from %s)\n' "$dest" $((size / 1048576)) "$repo"
        local progress=-sS
        [ "$size" -gt 104857600 ] && progress=--progress-bar
        # resume a partial download; a mirror holds the same bytes, so any of them can continue it
        if curl $progress -fL --retry 3 --retry-delay 5 -C - ${auth[@]+"${auth[@]}"} -o "$dest.part" \
                "https://huggingface.co/$repo/resolve/main/$path" \
            && [ "$(fsize "$dest.part")" = "$size" ] && [ "$(sha256 "$dest.part")" = "$sum" ]; then
            mv "$dest.part" "$dest"
            echo "$sum $dest" >> $OK
            return 0
        fi
        echo "  failed from $repo"
        # a complete but wrong file cannot be resumed; a short one can
        [ -f "$dest.part" ] && [ "$(fsize "$dest.part")" -ge "$size" ] && rm -f "$dest.part"
    done
    echo "setup: could not download $dest from any source" >&2
    [ -z "${HF_TOKEN:-}" ] && echo "  (set HF_TOKEN to also try black-forest-labs directly)" >&2
    return 1
}

# a manifest file this install needs: in a group it uses, and Klein's own files only with Klein.
# pup's model (5.6 GB) only when pup writes the captions (PROMPT_ENHANCER=pup), or when it is here
# already (then it is kept and checked); its system prompt always (the chat mode uses it too).  The
# Models page downloads pup's model when an administrator switches to pup later.
wanted() {   # group dest
    [[ $1 != \#* && $groups == *" $1 "* ]] || return 1
    case $2 in
        flux-3-image-klein-pup/*.gguf) [ "$enh" = pup ] || [ -e "weights/$2" ] ;;
        flux-3-image-klein-pup/*) return 0 ;;
        flux-3-image-klein*) [[ ,$models, == *,klein,* ]] ;;
    esac
}

if [ $WEIGHTS = 1 ]; then
    # (the manifest's "linux" files are for NVIDIA cards: Windows needs the same)
    groups=" common $([ $PLATFORM = windows ] && echo linux || echo $PLATFORM) "
    [ $FP8 = 1 ] && groups+="fp8 "
    if [[ ,$models, == *,ming,* ]]; then [ $PLATFORM = mac ] && groups+="ming-mac " || groups+="ming "; fi
    total=0
    while read -r group sum size dest rest; do
        wanted "$group" "$dest" || continue
        present "$size" "$dest" || total=$((total + size))
    done < weights.manifest
    say "Weights -> weights/ ($((total / 1073741824)) GB to download)"
    [ "$enh" != pup ] && [ ! -e weights/flux-3-image-klein-pup/flux-3-image-klein-pup-Q4_K_M.gguf ] && \
        echo "  (not pup's model, 5.6 GB: the prompt enhancer is $enh; switching to pup on the Models page downloads it)"
    if [ $total -gt 0 ]; then
        free=$(df -Pk weights | awk 'NR == 2 {print $4 * 1024}')
        [ "$free" -gt $((total + 1073741824)) ] || die "not enough disk space in weights/ (need $((total / 1073741824)) GB)"
    fi
    failed=0
    while read -r group sum size dest rest; do
        wanted "$group" "$dest" || continue
        # shellcheck disable=SC2086  # rest is the list of sources
        fetch "$sum" "$size" "$dest" $rest </dev/null || failed=1
    done < weights.manifest
    [ $failed = 0 ] || die "some weights are missing; run ./setup.sh again to retry"
    echo "  all weights present and verified"
fi

# --- check the modules load ---------------------------------------------------------
# with the CUDA libraries studio.sh gives the web server, not a CUDA toolkit's
CUDA_LIBS=$ROOT/engine/pylib/nvidia/cu13/lib
check_js=$(mktemp); TMPS+=("$check_js")
echo 'require("rampart-curl"); require("rampart-llamacpp");' > "$check_js"
if [ $PLATFORM = windows ]; then
    "$RAMPART" "$(cygpath -m "$check_js")" >/dev/null 2>&1 || die "rampart-llamacpp or rampart-curl does not load; try: $RAMPART $check_js"
elif [ $PLATFORM = linux ] && [ ! -d "$CUDA_LIBS" ]; then
    echo "Not checking rampart-llamacpp: engine/pylib is not installed yet (./setup.sh without --no-python)"
elif ! LD_LIBRARY_PATH=$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "$RAMPART" "$check_js" >/dev/null 2>&1; then
    die "rampart-llamacpp or rampart-curl does not load; try: $RAMPART $check_js"
fi

# --- local settings -----------------------------------------------------------------
# remember the rampart (studio.sh and engine/engine.sh use it and its python3r)
conf_set RAMPART "$RAMPART" "the rampart that Rampart Studio runs on; set by setup.sh"
mkdir -p web_server/data web_server/logs
# your changes to the look (colours, type, sizes), loaded by every page after css/studio-theme.css;
# made once from the example and never replaced
[ -f web_server/html/css/skin.css ] || cp web_server/html/css/skin.css.example web_server/html/css/skin.css

# --- accounts -----------------------------------------------------------------------
# Rampart Studio needs signing in.  With no accounts yet, create the first administrator
# (asked in a terminal; otherwise the command to do it is printed).
admins=$({ "$RAMPART" web_server/web_server_conf.js listusers 2>/dev/null || true; } | awk '$2 == 0' | wc -l)
if [ "$admins" -gt 0 ]; then
    echo "Accounts: $admins administrator(s); ./studio.sh users lists them"
elif [ -t 0 ]; then
    say "Administrator account"
    echo "Rampart Studio needs signing in.  Create the first administrator (more accounts can be"
    echo "added later under Settings, or with ./studio.sh adduser NAME [--admin])."
    valid_name() { [[ $1 =~ ^[A-Za-z0-9._@-]{1,64}$ ]]; }
    admin=$(ask "Administrator's user name" "${USER:-admin}" valid_name)
    while :; do
        read -r -s -p "Password (at least 8 characters): " pw1; echo
        read -r -s -p "Again: " pw2; echo
        [ "$pw1" = "$pw2" ] || { echo "  they differ; again"; continue; }
        [ ${#pw1} -ge 8 ] || { echo "  at least 8 characters"; continue; }
        break
    done
    printf '%s\n' "$pw1" | "$RAMPART" web_server/web_server_conf.js adduser "$admin" --admin 2>/dev/null \
        || die "could not create the account"
    pw1= pw2=
else
    echo "No accounts yet; create an administrator:  ./studio.sh adduser NAME --admin"
fi

# --- code sandbox (Linux) ------------------------------------------------------------
# The chat's code tools (write and run code: bash, Python, C, rampart, ...) run every command in a
# bubblewrap sandbox.  Where bubblewrap works already (most Linux systems) there is nothing to do.
# Ubuntu 24.04 and later block it until Ubuntu's own AppArmor profile for it is installed, which
# needs root once; setup.sh explains, and runs the commands only when told to (--sandbox yes, or
# yes in a terminal), with sudo asking for the password as usual.  --sandbox remove undoes it.
SANDBOX_PROFILE=/etc/apparmor.d/bwrap-userns-restrict
SANDBOX_EXTRA=/usr/share/apparmor/extra-profiles/bwrap-userns-restrict
sandbox_works() {   # can bubblewrap make a sandbox with its own users, processes and (no) network?
    command -v bwrap >/dev/null || return 1
    bwrap --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
        --proc /proc --dev /dev --tmpfs /tmp --unshare-all --die-with-parent /bin/sh -c 'exit 0' >/dev/null 2>&1
}
apparmor_blocks() { [ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null)" = 1 ]; }
sandbox_steps() {   # the commands that make bubblewrap work here, one per line (run as root)
    if ! command -v bwrap >/dev/null; then
        if command -v apt-get >/dev/null; then echo "apt-get install -y bubblewrap"
        elif command -v dnf >/dev/null; then echo "dnf install -y bubblewrap"
        elif command -v pacman >/dev/null; then echo "pacman -S --noconfirm bubblewrap"
        elif command -v zypper >/dev/null; then echo "zypper install -y bubblewrap"
        fi
    fi
    if apparmor_blocks; then
        [ -f "$SANDBOX_EXTRA" ] || echo "apt-get install -y apparmor-profiles"
        echo "install -m 644 $SANDBOX_EXTRA /etc/apparmor.d/"
        echo "apparmor_parser -r $SANDBOX_PROFILE"
    fi
}
as_root() {   # a command as root: directly when root, else through sudo (which asks for the password)
    if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi
}
OPT_SANDBOX=$(echo "$OPT_SANDBOX" | tr 'A-Z' 'a-z')
case $OPT_SANDBOX in ""|yes|no|remove) ;; *) die "--sandbox $OPT_SANDBOX: give yes, no or remove" ;; esac
if [ $PLATFORM = linux ]; then
    if [ "$OPT_SANDBOX" = remove ]; then
        say "Code sandbox: removing what setup.sh installed for it"
        if [ -f "$SANDBOX_PROFILE" ]; then
            echo "  sudo apparmor_parser -R $SANDBOX_PROFILE   (unload bubblewrap's AppArmor profile)"
            echo "  sudo rm $SANDBOX_PROFILE"
            as_root apparmor_parser -R "$SANDBOX_PROFILE" || true
            as_root rm -f "$SANDBOX_PROFILE"
            echo "Removed.  The apparmor-profiles package is left installed (sudo apt remove apparmor-profiles"
            echo "removes it); bubblewrap too, as other programs (Flatpak, ...) may use it."
        else
            echo "Nothing to remove: $SANDBOX_PROFILE is not there."
        fi
        conf_set CODE_SANDBOX no "the chat's code sandbox: yes once set up, no when declined (setup.sh --sandbox)"
        sandbox_works && echo "(bubblewrap still works here without it, so the code tools still can.)" \
            || echo "The chat's code tools are unavailable now.  ./setup.sh --sandbox yes sets it up again."
    elif sandbox_works; then
        echo "Code sandbox: bubblewrap works here; administrators can turn on the code tools in the chat's settings"
        [ "$(conf_get CODE_SANDBOX)" = yes ] || conf_set CODE_SANDBOX yes "the chat's code sandbox: yes once set up, no when declined (setup.sh --sandbox)"
    else
        steps=$(sandbox_steps)
        answer=$OPT_SANDBOX
        if [ -z "$steps" ]; then
            echo "Code sandbox: bubblewrap does not work here, and setup.sh does not know how to fix that on this"
            echo "system; the chat's code tools stay off.  (Test: bwrap --ro-bind / / --unshare-all true)"
        elif [ -z "$answer" ] && [ "$(conf_get CODE_SANDBOX)" = no ]; then
            echo "Code sandbox: not set up (declined before); ./setup.sh --sandbox yes sets it up"
        elif [ -z "$answer" ] && [ ! -t 0 ]; then
            echo "Code sandbox: not set up; ./setup.sh --sandbox yes sets it up (it runs, with sudo:)"
            echo "$steps" | sed 's/^/    /'
        else
            say "Code sandbox (optional)"
            cat <<EOT
The chat's model can be given tools to write and run code: bash, Python, the C compiler, rampart,
and the other programs installed here.  Every command runs in a sandbox (bubblewrap): it sees only
its own workspace and the system's programs (read-only), not Rampart Studio's files, your files or
other users'; it has no network, so it cannot reach this machine's services, your LAN or the
internet; and it has time, memory and process limits.  Administrators turn the tools on in the
chat's Settings, for themselves or for every user, and by default each run asks first.

EOT
            if apparmor_blocks; then
                cat <<EOT
On this system Ubuntu's AppArmor setting blocks bubblewrap (as it does any program making such a
sandbox) until Ubuntu's own AppArmor profile for bubblewrap is installed.  That takes these
commands, run as root:

EOT
            else
                echo "bubblewrap is not installed.  That takes this command, run as root:"
                echo
            fi
            echo "$steps" | sed 's/^/    sudo /'
            cat <<EOT

  With it:     the code tools can be turned on.  The change is to the system, not just Rampart Studio:
               bubblewrap may make sandboxes for any user of this machine (Flatpak apps and others
               use it too), and Ubuntu's profile confines what runs inside them.  apt may also update
               the apparmor package itself to the matching version.  Nothing else changes.
  Without it:  Rampart Studio works as before, without the code tools.
  To undo:     ./setup.sh --sandbox remove

EOT
            if [ -z "$answer" ]; then
                read -r -p "Run these commands now (sudo asks for your password)? [y/N]: " a || a=
                case $(echo "$a" | tr 'A-Z' 'a-z') in y|yes) answer=yes ;; *) answer=no ;; esac
            fi
            if [ "$answer" = yes ]; then
                failed=0
                while IFS= read -r step; do
                    echo "  sudo $step"
                    # shellcheck disable=SC2086  # a command and its arguments
                    as_root $step || { failed=1; break; }
                done <<< "$steps"
                if [ $failed = 0 ] && sandbox_works; then
                    echo "Code sandbox: ready.  Administrators can turn on the code tools in the chat's settings."
                    conf_set CODE_SANDBOX yes "the chat's code sandbox: yes once set up, no when declined (setup.sh --sandbox)"
                else
                    echo "Code sandbox: still not working after those commands; the code tools stay off."
                    echo "  (Test: bwrap --ro-bind / / --unshare-all true;  ./setup.sh --sandbox remove undoes the change.)"
                fi
            else
                echo "Code sandbox: not set up; the code tools stay off.  ./setup.sh --sandbox yes sets it up later."
                conf_set CODE_SANDBOX no "the chat's code sandbox: yes once set up, no when declined (setup.sh --sandbox)"
            fi
        fi
    fi
elif [ $PLATFORM = mac ]; then
    # macOS: Seatbelt (sandbox-exec, part of macOS) as this user: nothing to install, no root, no
    # system change.  It needs Apple's developer tools (python3 for its supervisor, the compilers).
    if [ "$OPT_SANDBOX" = remove ]; then
        echo "Code sandbox: macOS's needs no system change, so there is nothing to remove."
    elif ! /usr/bin/sandbox-exec -p '(version 1) (allow default)' /usr/bin/true 2>/dev/null; then
        echo "Code sandbox: sandbox-exec does not work here; the code tools stay off."
    elif ! xcode-select -p >/dev/null 2>&1; then
        echo "Code sandbox: needs Apple's command line tools (python3, clang, git, make): run"
        echo "    xcode-select --install"
        echo "then ./setup.sh again.  Until then the code tools stay off."
    else
        echo "Code sandbox: macOS's sandbox works here (no root, no system change); administrators can turn on"
        echo "the code tools in the chat's settings.  On a Mac: no ports of its own (servers use the sockets"
        echo "it is given), and no rampart-sql or LMDB inside it."
    fi
else
    echo "Code sandbox: not available on Windows yet; the chat's code tools stay off."
fi

# ---- MoMoE (--momoe): installed with its own installer, or updated with its own update.sh; its
# settings kept in Studio's data folder (XDG_CONFIG_HOME), apart from any other MoMoE here
if [ "$MOMOE" = 1 ]; then
    momoe_cfg=$ROOT/web_server/data/momoe/config
    mkdir -p "$momoe_cfg"
    if [ -f "$momoe_dir/RELEASE.json" ]; then
        say "MoMoE: updating $momoe_dir"
        if [ $PLATFORM = windows ]; then
            XDG_CONFIG_HOME="$momoe_cfg" web_server/lib/studio-momoe-windows.sh update "$momoe_dir" || die "MoMoE's update did not finish (above)"
        else
            (cd "$momoe_dir" && XDG_CONFIG_HOME="$momoe_cfg" ./update.sh </dev/null) || die "MoMoE's update did not finish (above)"
        fi
    elif [ -e "$momoe_dir" ]; then
        die "$momoe_dir exists and is not a MoMoE release: move it, or set MOMOE_DIR in studio.conf to another folder"
    else
        say "MoMoE: installing into $momoe_dir"
        if [ $PLATFORM = windows ]; then
            XDG_CONFIG_HOME="$momoe_cfg" web_server/lib/studio-momoe-windows.sh install "$momoe_dir" || die "MoMoE's installer did not finish (above)"
        else
            tmp=$(mktemp)
            curl -fsSL -o "$tmp" https://rampart.dev/install-momoe.sh || { rm -f "$tmp"; die "could not download MoMoE's installer"; }
            MOMOE_DIR="$momoe_dir" MOMOE_NO_SETUP=1 sh "$tmp" || { rm -f "$tmp"; die "MoMoE's installer did not finish (above)"; }
            rm -f "$tmp"
            # its Python environment and a check of this machine, without installing a model
            (cd "$momoe_dir" && XDG_CONFIG_HOME="$momoe_cfg" ./momoe setup --check </dev/null) || die "MoMoE's setup check did not finish (above)"
        fi
    fi
    v=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$momoe_dir/RELEASE.json" 2>/dev/null | head -n 1)
    echo "MoMoE ${v:-?} is in $momoe_dir: the Models page offers it as an engine for the chat model."
fi

say "Done."
# the engine's torch.compile needs a C compiler; without one it runs uncompiled (engine/engine.sh)
if [ $PLATFORM = linux ] && [ -z "${CC:-}" ] && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
    echo "Note: no C compiler (gcc or clang) found.  Rampart Studio works without one, but the"
    echo "      image engine then runs about 10% slower.  For full speed install one:"
    echo "          sudo apt install gcc     (Debian, Ubuntu)"
    echo "          sudo dnf install gcc     (Fedora, RHEL)"
fi
if [ "$https" = letsencrypt ] && [ ! -f "/etc/letsencrypt/live/$domain/fullchain.pem" ]; then
    echo "Get the Let's Encrypt certificate (certbot, port 80):  sudo ./studio.sh certsetup"
    echo "Then start Rampart Studio with:  sudo ./studio.sh start"
elif [ "$https" = letsencrypt ]; then
    echo "Start Rampart Studio with:  sudo ./studio.sh start"
else
    echo "Start Rampart Studio with:  ./studio.sh start"
fi
