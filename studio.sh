#!/usr/bin/env bash
# Start/stop/status for Rampart Studio: the image engine (engine/), the Rampart web server with
# the chat (web_server/), and the models it runs with llama-server (the chat model and the prompt
# enhancer, pup: the Models page).  Settings: studio.conf.
#   ./studio.sh {start|stop|restart|status}
#   ./studio.sh start --port 9000 --host 0.0.0.0   on that address this time, not studio.conf's (also restart)
#   ./studio.sh engine-restart            restart the image engine alone (with studio.conf's
#                                         ENGINE_GPU: the Models page runs it after a change)
#   ./studio.sh adduser NAME [--admin]    create an account (asks for its password)
#   ./studio.sh users                     list the accounts ("name level"; 0 is an administrator)
#   sudo ./studio.sh certsetup            get Let's Encrypt certificates (HTTPS=letsencrypt)
# With HTTPS=letsencrypt, start, stop and restart need sudo (ports 80 and 443); the web server and
# the engine then run as the owner of this directory.
cd "$(dirname "$0")" || exit 1
ROOT=$PWD

RAMPART= WEB_PORT=8088 HOST= BIND_ALL= ENGINE_PORT=8189 ENGINE_GPU= ENHANCER_GPU= ENHANCER_SEQS=8 ENHANCER_GPU_LAYERS=all MODELS=klein KEEP_MODELS_LOADED=0 IMAGE_MAX_MP=4 ENGINE_ARGS=
HTTPS= DOMAIN= SSL_KEY= SSL_CERT= CHAT_URL= CHAT_KEY= SANDBOX_PATHS= LLM_PORT=8190 PUP_PORT= PROMPT_ENHANCER=pup
[ -f studio.conf ] && . ./studio.conf
# HOST: the address to listen on, 0.0.0.0 for every interface (settings from before HOST: BIND_ALL=1)
[ -n "$HOST" ] || { [ "$BIND_ALL" = 1 ] && HOST=0.0.0.0 || HOST=127.0.0.1; }
# start and restart --port N --host ADDRESS: that web address, until the next start; kept for status while it runs
CONF_ADDRESS="$HOST $WEB_PORT" ADDRESS_FILE=web_server/server.address OPT_ADDRESS=
bad() { echo "$*"; exit 1; }
valid_host() {   # an IPv4 address, as setup.sh takes it
    local IFS=. o
    [[ $1 =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || return 1
    for o in $1; do [ "$((10#$o))" -le 255 ] || return 1; done
}
address_options() {
    local o v
    while [ $# -gt 0 ]; do
        case $1 in
            --port=*|--host=*) o=${1%%=*} v=${1#*=}; shift ;;
            --port|--host)     o=$1 v=${2:-}; shift; [ $# = 0 ] || shift ;;
            *) bad "unknown option: $1 (start and restart take --port N and --host ADDRESS)" ;;
        esac
        if [ "$o" = --port ]; then
            [[ $v =~ ^[0-9]{1,5}$ ]] && [ "$((10#$v))" -ge 1 ] && [ "$((10#$v))" -le 65535 ] || bad "--port: give a number from 1 to 65535"
            WEB_PORT=$((10#$v))
        else
            [ "$v" = localhost ] && v=127.0.0.1
            valid_host "$v" || bad "--host: give an IPv4 address (127.0.0.1: this machine only, 0.0.0.0: every interface)"
            HOST=$v
        fi
        OPT_ADDRESS=1
    done
}
case $1 in
    start|restart) address_options "${@:2}" ;;
    *) [ -s $ADDRESS_FILE ] && read -r HOST WEB_PORT < $ADDRESS_FILE ;;
esac
# who writes the Images page's enhanced captions: pup (FLUX's own, loaded at start), chat (Studio's
# chat model), none (setup.sh recommends one for the GPU's memory)
case $PROMPT_ENHANCER in pup|chat|none) ;; *) PROMPT_ENHANCER=pup ;; esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # GPU numbers match nvidia-smi
export RIS_WEB_PORT=$WEB_PORT RIS_HOST=$HOST RIS_ENGINE_PORT=$ENGINE_PORT RIS_ENHANCER_SEQS=$ENHANCER_SEQS
export RIS_ENHANCER_GPU_LAYERS=$ENHANCER_GPU_LAYERS RIS_PROMPT_ENHANCER=$PROMPT_ENHANCER
export RIS_ENGINE_GPU=$ENGINE_GPU RIS_ENHANCER_GPU=$ENHANCER_GPU   # the Models page: do they share a GPU?
export RIS_PUP_PORT=${PUP_PORT:-$((LLM_PORT + 1))}                   # the prompt enhancer's llama-server
# https (none, letsencrypt or files) and the chat's model server
case $HTTPS in letsencrypt|files) ;; *) HTTPS= ;; esac
export RIS_HTTPS=$HTTPS RIS_DOMAIN=$DOMAIN RIS_SSL_KEY=$SSL_KEY RIS_SSL_CERT=$SSL_CERT RIS_CHAT_URL=$CHAT_URL RIS_CHAT_KEY=$CHAT_KEY RIS_LLM_PORT=$LLM_PORT
export RIS_SANDBOX_PATHS=$SANDBOX_PATHS   # extra paths the chat's code sandbox sees (studio.conf)
# run as root (Let's Encrypt: ports below 1024): the web server switches to, and the engine runs as,
# the owner of this directory
OWNER=$(stat -c %U . 2>/dev/null || stat -f %Su .)
export RIS_USER=
[ "$(id -u)" = 0 ] && [ "$OWNER" != root ] && RIS_USER=$OWNER
as_owner() {   # (the web server runs as RIS_USER already when it runs engine-restart)
    if [ -n "$RIS_USER" ] && [ "$(id -un)" != "$RIS_USER" ]; then sudo -E -u "$RIS_USER" "$@"; else "$@"; fi
}

# the rampart setup.sh chose (studio.conf), and the python3r of the same install
[ -n "$RAMPART" ] || RAMPART=$(command -v rampart || echo /usr/local/rampart/bin/rampart)
resolve() {
    local p=$1 t
    while [ -L "$p" ]; do
        t=$(readlink "$p")
        case $t in /*) p=$t ;; *) p=$(dirname "$p")/$t ;; esac
    done
    echo "$(cd "$(dirname "$p")" && pwd -P)/$(basename "$p")"
}
export PYTHON3R
PYTHON3R=$(dirname "$(resolve "$RAMPART")")/python3r
case $(uname -s) in MINGW*|MSYS*)   # Windows (Git Bash): python3r.cmd, by a path without spaces (cmd splits them)
    PYTHON3R=$(cygpath -u "$(cygpath -d "$PYTHON3R.cmd")") ;; esac
# the prompt enhancer's llama.cpp (CUDA 13 build) runs on the CUDA libraries PyTorch
# installed into engine/pylib, so no CUDA toolkit is needed
CUDA_LIBS=$ROOT/engine/pylib/nvidia/cu13/lib
# where to reach the web server from here, and the address to show for it
if [ "$HOST" = 0.0.0.0 ]; then CHECK_HOST=127.0.0.1 SHOW_HOST=$(hostname); else CHECK_HOST=$HOST SHOW_HOST=$HOST; fi
SCHEME=http
[ -n "$HTTPS" ] && SCHEME=https
[ "$HTTPS" = letsencrypt ] && [ -n "$DOMAIN" ] && SHOW_HOST=$DOMAIN
SHOW_URL="$SCHEME://$SHOW_HOST:$WEB_PORT"
case $SCHEME:$WEB_PORT in https:443|http:80) SHOW_URL="$SCHEME://$SHOW_HOST" ;; esac
CHECK_URL="$SCHEME://$CHECK_HOST:$WEB_PORT"

web() {
    mkdir -p web_server/data web_server/logs
    [ -d "$CUDA_LIBS" ] && local -x LD_LIBRARY_PATH=$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    if [ "$(uname -s)" = Darwin ]; then
        web_foreground "$@"
    elif [ -n "$ENHANCER_GPU" ]; then
        CUDA_VISIBLE_DEVICES=$ENHANCER_GPU "$RAMPART" web_server/web_server_conf.js "$@"
    else
        "$RAMPART" web_server/web_server_conf.js "$@"
    fi
}

# macOS: rampart's daemon mode starts the server through launchd, which an ssh session cannot
# use (and a forked daemon loses Metal), so run it in the foreground under nohup instead
web_foreground() {
    local pidfile=web_server/server.fg.pid pid
    pid=$(cat $pidfile 2>/dev/null)
    alive() { [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; }
    case $1 in
        start)
            if alive; then echo "Server is already running."; return; fi
            RIS_FOREGROUND=1 nohup "$RAMPART" web_server/web_server_conf.js start >> web_server/logs/server.out 2>&1 &
            pid=$!
            echo $pid > $pidfile
            # a failure to start (a port in use, a bad setting) ends it within a moment
            for _ in 1 2 3 4 5 6; do sleep 0.5; alive || break; done
            if ! alive; then
                rm -f $pidfile
                echo "The web server failed to start: $(grep -E 'Error|error' web_server/logs/server.out | tail -1) (see web_server/logs/server.out)"
                return 1
            fi
            echo "Server has been started." ;;
        stop)
            if alive; then
                kill "$pid"
                for _ in $(seq 20); do alive || break; sleep 0.5; done
            fi
            rm -f $pidfile
            echo "Server has been stopped." ;;
        status)
            if alive; then echo "server is running"; else echo "server is not running"; fi ;;
    esac
}

engine() {
    if [ -n "$ENGINE_GPU" ]; then
        CUDA_VISIBLE_DEVICES=$ENGINE_GPU as_owner engine/engine.sh "$@"
    else
        as_owner engine/engine.sh "$@"
    fi
}

# Let's Encrypt needs ports 80 and 443, which only root may open
need_root() {
    if [ "$HTTPS" = letsencrypt ] && [ "$(id -u)" != 0 ]; then
        echo "Rampart Studio serves https with Let's Encrypt on ports 80 and 443, which need root:"
        echo "  sudo ./studio.sh $1"
        echo "(the server then runs as $OWNER)"
        exit 1
    fi
}

# who listens on port $1: "pid N: command", "another program" when that is unknown, or nothing
port_owner() {
    local pid=
    command -v lsof >/dev/null && pid=$(lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | head -1)
    [ -z "$pid" ] && command -v ss >/dev/null \
        && pid=$(ss -ltnpH "sport = :$1" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
    if [ -n "$pid" ]; then
        echo "pid $pid: $(ps -o command= -p "$pid" 2>/dev/null | cut -c1-160)"
    elif (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null || { [ "$HOST" != 0.0.0.0 ] && (exec 3<>"/dev/tcp/$HOST/$1") 2>/dev/null; }; then
        echo "another program (another user's, or not visible to lsof/ss)"
    fi
}

# the chat server studio.conf used to name (CHAT_URL, CHAT_KEY): once, into the chat's settings,
# where models are added, edited and deleted; the lines are then commented out of studio.conf
move_chat_url() {
    [ -n "$CHAT_URL" ] || return 0
    if as_owner "$RAMPART" web_server/web_server_conf.js chaturl | grep -q "^moved"; then
        sed -i.bak -e 's|^CHAT_URL=|# (now in the chat'"'"'s settings) CHAT_URL=|' -e 's|^CHAT_KEY=|# (now in the chat'"'"'s settings) CHAT_KEY=|' studio.conf \
            && rm -f studio.conf.bak
        echo "The chat server in studio.conf ($CHAT_URL) is now a model in the chat's settings (Settings, Administration)."
    fi
}

start() {
    # curl tells when the web server is up
    command -v curl >/dev/null || { echo "studio.sh needs curl to start Rampart Studio; install it (e.g. sudo apt install curl)"; return 1; }
    if [ "$HTTPS" = letsencrypt ] && [ ! -f "/etc/letsencrypt/live/$DOMAIN/fullchain.pem" ]; then
        echo "No Let's Encrypt certificate for $DOMAIN yet; get one first:  sudo ./studio.sh certsetup"
        return 1
    fi
    if [ "$HTTPS" = files ] && { [ ! -r "$SSL_KEY" ] || [ ! -r "$SSL_CERT" ]; }; then
        echo "The certificate files in studio.conf cannot be read: SSL_KEY=$SSL_KEY SSL_CERT=$SSL_CERT"
        return 1
    fi
    [ -n "$(users_list 2>/dev/null)" ] || echo "Note: there are no accounts yet. Create an administrator:  ./studio.sh adduser NAME --admin"
    # what of this install is already running is left running
    local web_up=0 engine_up=0
    web status 2>/dev/null | grep -q "is running" && web_up=1
    engine status >/dev/null 2>&1 && engine_up=1
    if [ $web_up = 1 ] && [ $engine_up = 1 ]; then
        # where it runs, which can be another address than this start's
        local on; on=$(cat $ADDRESS_FILE 2>/dev/null); on=${on:-$CONF_ADDRESS}
        if [ "$on" != "$HOST $WEB_PORT" ]; then
            echo "Rampart Studio is already running, on ${on% *} port ${on#* }."
            [ -z "$OPT_ADDRESS" ] || { echo "To change it:  ./studio.sh restart --host $HOST --port $WEB_PORT"; return 1; }
            return 0
        fi
        echo "Rampart Studio is already running: $SHOW_URL/  (./studio.sh restart to restart it)"
        return 0
    fi
    # a port held by something else (another program, or a Rampart Studio started from another
    # directory) would make the new server fail, while startup took the old one's answers for its own
    local port owner f ours=" "
    for f in web_server/server.pid web_server/server.fg.pid engine/engine.pid; do   # (rampart's has no newline)
        [ -f $f ] && ours+="$(cat $f) "
    done
    for port in "$WEB_PORT" "$ENGINE_PORT"; do
        owner=$(port_owner "$port")
        [ -n "$owner" ] || continue
        case $owner in "pid "*) [[ $ours == *" $(echo "$owner" | cut -d' ' -f2 | tr -d :) "* ]] && continue ;; esac
        echo "Port $port is already in use by $owner"
        echo "Stop that first, or choose other ports (./setup.sh for the web port; ENGINE_PORT in studio.conf)."
        return 1
    done
    move_chat_url
    # the web server first: the engine sizes itself to the GPU memory the prompt enhancer leaves (pup)
    if [ $web_up = 1 ]; then
        echo "Web server already running."
    else
        web start | tail -1
        [ "${PIPESTATUS[0]}" = 0 ] || return 1
        if [ "$HOST $WEB_PORT" != "$CONF_ADDRESS" ]; then echo "$HOST $WEB_PORT" > $ADDRESS_FILE; else rm -f $ADDRESS_FILE; fi
    fi
    # it answers once it has started
    local up=0
    for _ in $(seq 120); do
        curl -sk -o /dev/null --max-time 2 "$CHECK_URL/studio/" && { up=1; break; }
        sleep 1
    done
    [ $up = 1 ] || { echo "The web server did not answer within 2 minutes; see web_server/logs/error.log"; return 1; }
    # the chat model Rampart Studio runs (the Models page), if it was running before: on the web
    # server's GPU(s), as when the Models page starts it (the web server's child inherits them);
    # before the engine, which sizes itself to the GPU memory left (autostart waits for it to load)
    if [ -n "$ENHANCER_GPU" ] && [ "$(uname -s)" != Darwin ]; then
        CUDA_VISIBLE_DEVICES=$ENHANCER_GPU as_owner "$RAMPART" web_server/web_server_conf.js llm autostart
    else
        as_owner "$RAMPART" web_server/web_server_conf.js llm autostart
    fi
    if [ $engine_up = 1 ]; then
        echo "RIS Engine already running."
    else
        echo "Starting the image engine..."
        # it loads the image model it had when it stopped, if any; not beside a chat model it takes turns with
        local noload=
        [ "$(as_owner "$RAMPART" web_server/web_server_conf.js llm hasgpu 2>/dev/null | tail -1)" = yes ] && noload=--no-load
        # shellcheck disable=SC2086  # ENGINE_ARGS is a list of options
        # all or nothing: a page that is up but cannot make images looks like a working Studio
        if ! engine start --port "$ENGINE_PORT" --out "$ROOT/web_server/data/ris/images" \
                --models "$MODELS" --max-mp "${IMAGE_MAX_MP:-4}" $noload $([ "$KEEP_MODELS_LOADED" = 1 ] && echo --keep-loaded) $ENGINE_ARGS; then
            web stop >/dev/null 2>&1 || true
            echo "Stopped the web server as well: Rampart Studio is not running."
            echo "Fix the problem above, then run ./studio.sh start again."
            return 1
        fi
    fi
    echo "Rampart Studio ready: $SHOW_URL/"
    [ -n "$SANDBOX_PATHS" ] && echo "The chat's code sandbox also sees (SANDBOX_PATHS): $SANDBOX_PATHS"
    [ -z "$HTTPS" ] && [ "$HOST" != 127.0.0.1 ] && [ "$HOST" != localhost ] && [ "$HOST" != "::1" ] \
        && echo "Warning: this serves plain http to other machines, so passwords travel unencrypted. Run ./setup.sh to set up https."
    return 0
}

stop() {
    web stop | tail -1
    rm -f $ADDRESS_FILE
    engine stop
    as_owner "$RAMPART" web_server/web_server_conf.js llm stop
}

status() {
    local rc=0
    engine status || rc=3
    as_owner "$RAMPART" web_server/web_server_conf.js llm status
    if web status | grep -q "is running"; then
        echo "Web server running: $SHOW_URL/"
    else
        echo "Web server not running"; rc=3
    fi
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total \
        --format=csv,noheader 2>/dev/null | sed "s/^/  GPU /"
    return $rc
}

# accounts, through the web server's config (rampart's auth module); the password on stdin
users_list() {
    "$RAMPART" web_server/web_server_conf.js listusers
}
adduser() {
    [ -n "$1" ] || { echo "usage: $0 adduser NAME [--admin]"; exit 1; }
    mkdir -p web_server/data
    as_owner "$RAMPART" web_server/web_server_conf.js adduser "$@"
}

# the first Let's Encrypt certificate: a plain http server on port 80 answers the challenge
# (web_server/letsencrypt_wd) while certbot runs; renewals are answered by the running server
certsetup() {
    [ "$HTTPS" = letsencrypt ] && [ -n "$DOMAIN" ] || { echo "Set HTTPS=letsencrypt and DOMAIN in studio.conf first (./setup.sh asks)."; exit 1; }
    [ "$(id -u)" = 0 ] || { echo "Getting a certificate needs root (port 80, /etc/letsencrypt):  sudo ./studio.sh certsetup"; exit 1; }
    command -v certbot >/dev/null || { echo "certbot is not installed (e.g. sudo apt install certbot), then run this again."; exit 1; }
    if [ -f "/etc/letsencrypt/live/$DOMAIN/fullchain.pem" ]; then
        echo "There is already a certificate for $DOMAIN; certbot renews it on its own while Rampart Studio runs."
        exit 0
    fi
    stop >/dev/null 2>&1
    mkdir -p web_server/data web_server/logs
    "$RAMPART" web_server/web_server_conf.js letssetup || exit 1
    local rc=0
    certbot certonly --webroot -w "$ROOT/web_server/letsencrypt_wd" -d "$DOMAIN" \
        --deploy-hook "cd '$ROOT' && ./studio.sh restart" || rc=1
    "$RAMPART" web_server/web_server_conf.js stop >/dev/null 2>&1
    if [ $rc = 0 ]; then
        echo "Certificate ready.  Start Rampart Studio with:  sudo ./studio.sh start"
    else
        echo "certbot could not get a certificate.  $DOMAIN must point at this machine, and port 80 must be"
        echo "reachable from the internet."
    fi
    return $rc
}

case $1 in
    start)     need_root start; start ;;
    stop)      need_root stop; stop ;;
    restart)   need_root restart; stop; start ;;
    status)    status ;;
    adduser)   shift; adduser "$@" ;;
    users)     users_list ;;
    setlevel)  shift; as_owner "$RAMPART" web_server/web_server_conf.js setlevel "$@" ;;
    certsetup) certsetup ;;
    engine-restart)   # the image engine alone, e.g. on another GPU (studio.conf ENGINE_GPU; the Models page)
               engine stop >/dev/null 2>&1 || true
               # shellcheck disable=SC2086  # ENGINE_ARGS is a list of options
               engine start --port "$ENGINE_PORT" --out "$ROOT/web_server/data/ris/images" \
                   --models "$MODELS" --max-mp "${IMAGE_MAX_MP:-4}" $([ "$KEEP_MODELS_LOADED" = 1 ] && echo --keep-loaded) $ENGINE_ARGS ;;
    *)         echo "usage: $0 {start|stop|restart|status|adduser NAME [--admin]|users|setlevel NAME admin|user|certsetup|engine-restart}"
               echo "start and restart take --port N and --host ADDRESS, for that run; otherwise studio.conf's (WEB_PORT=${CONF_ADDRESS#* } HOST=${CONF_ADDRESS% *})"; exit 1 ;;
esac
