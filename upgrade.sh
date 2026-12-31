#!/usr/bin/env bash
# Upgrade Rampart Studio, the rampart it runs on, and MoMoE (if installed here), in one go:
#
#   ./upgrade.sh             show the new versions and what they bring, ask once, upgrade, and restart Rampart Studio if it
#                            was running
#   ./upgrade.sh --check     only show what is new
#   ./upgrade.sh --yes       without asking
#   ./upgrade.sh --own-rampart   if the rampart it uses is too old and elsewhere on this machine: install one for Rampart
#                            Studio alone, in ./rampart, without asking
#   ./upgrade.sh --no-rampart | --no-studio | --no-momoe     leave that one as it is
#   ./upgrade.sh --no-restart   do not restart Rampart Studio (nor upgrade MoMoE, which needs its model stopped)
#
# Settings, accounts, chats, images, packages, weights and models are kept.  Rampart Studio keeps running until
# the end, then restarts (a minute or two).  Works in a folder made by install-studio.sh (which runs this for an update)
# and in a git clone (git pull).  Run it as the user who owns the folder.
#
# Only a rampart in this folder (./rampart) is upgraded.  One elsewhere may serve other programs and is never changed:
# when it is too old for the new Rampart Studio, this offers to install one in ./rampart instead, or stops, before
# anything is changed, and says how to upgrade that one.
#
# Environment:  STUDIO_VERSION=v0.1.6   that release instead of the latest (not in a git clone)
set -eu      # (no pipefail: `... | grep -q` and `... | head -1` end their left side early, which is no failure)

# all of it in a function, read before it runs: this very file is replaced on the way
main() {
    cd "$(dirname "${BASH_SOURCE[0]}")"
    SRC=                         # --from DIR VERSION: that unpacked release (install-studio.sh)
    ROOT=${STUDIO_DIR:-$PWD}     # the install to upgrade: this folder (install-studio.sh: another one)
    REPO=aflin/rampart-studio MOMOE_FEED=${MOMOE_FEED:-https://github.com/aflin/momoe/releases/latest/download}
    AGAIN="./upgrade.sh" CHECK=0 YES=0 OWN=0 DO_RAMPART=1 DO_STUDIO=1 DO_MOMOE=1 RESTART=1 TMP= NEW=
    while [ $# -gt 0 ]; do
        case $1 in
            --check) CHECK=1 ;;  --yes|-y) YES=1 ;;  --no-restart) RESTART=0 ;;  --own-rampart) OWN=1 ;;
            --no-rampart) DO_RAMPART=0 ;;  --no-studio) DO_STUDIO=0 ;;  --no-momoe) DO_MOMOE=0 ;;
            --from) SRC=$2 NEW=$3 AGAIN="curl -fsSL https://rampart.dev/install-studio.sh | sh"; shift 2 ;;
            -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
            *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
        esac
        shift
    done
    case $SRC in ""|/*) ;; *) SRC=$PWD/$SRC ;; esac
    cd "$ROOT"; ROOT=$PWD
    [ -f setup.sh ] && [ -f studio.sh ] || die "$ROOT is not a Rampart Studio install"
    [ -f studio.conf ] || die "$ROOT is not set up yet: run ./setup.sh"
    command -v curl >/dev/null || die "curl is needed, and it is not installed"
    if [ "$(id -u)" = 0 ] && [ "$(owner .)" != root ]; then
        die "run it as $(owner .), who owns $ROOT, not as root"
    fi
    TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

    look
    show
    case $TODO in *studio*) whats_new ;; esac
    [ -z "$BLOCKED" ] || { echo; [ $CHECK = 0 ] || { echo "Rampart Studio cannot be upgraded yet: $BLOCKED"; exit 0; }; die "nothing was changed: $BLOCKED"; }
    if [ -z "$TODO" ]; then
        echo; [ -z "$UNKNOWN" ] || { echo "Nothing was upgraded: not everything could be checked (above)."; exit 1; }
        echo "Nothing to upgrade."; exit 0
    fi
    [ $CHECK = 0 ] || { echo; echo "To upgrade: ./upgrade.sh"; exit 0; }
    [ $TOO_OLD = 0 ] || own_rampart_or_stop
    confirm

    case $TODO in *rampart*) upgrade_rampart ;; esac
    case $TODO in *studio*) upgrade_studio ;; esac
    # what a new Rampart Studio or rampart needs (packages, modules, weights): the settings as they are, no questions
    case $TODO in *studio*|*rampart*|*own*)
        say "Setup (packages, modules and weights that changed)"
        ./setup.sh $([ $OWN = 0 ] || echo --own-rampart) </dev/null || die "setup did not finish: see above.  Rampart Studio still runs as before, if it was running.
         Fix that, then:  cd $ROOT && ./setup.sh && ./studio.sh restart" ;;
    esac
    restart_and_momoe
    say "Done."
    look; show
}

die() { echo "upgrade: $*" >&2; exit 1; }
say() { printf '\n== %s\n' "$*"; }
owner() { stat -c %U "$1" 2>/dev/null || stat -f %Su "$1"; }
conf() { sed -n "s/^$1=\([^ #]*\).*/\1/p" studio.conf 2>/dev/null | tail -1 | tr -d '"'; }
json_version() { sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$1" 2>/dev/null | head -1; }
# is dotted version $1 newer than $2?  (anything after the numbers, as -pre3, is left out)
newer() {
    [ "$1" != "$2" ] && [ -n "$1" ] && awk -v a="${1#v}" -v b="${2#v}" 'BEGIN { split(a, x, /[.-]/); split(b, y, /[.-]/)
        for (i = 1; i <= 3; i++) if (x[i] + 0 != y[i] + 0) exit !(x[i] + 0 > y[i] + 0); exit 1 }'
}

# ---- what is installed, and what is new: *_NOW, *_NEW ("" when unknown), and TODO
look() {
    TODO= BLOCKED= UNKNOWN= NOTE_RAMPART= NOTE_STUDIO= NOTE_MOMOE=
    # Rampart Studio
    GIT=0; [ -e .git ] && GIT=1
    if [ $GIT = 1 ]; then
        STUDIO_NOW=$(git describe --tags 2>/dev/null || git rev-parse --short HEAD) STUDIO_NEW=$STUDIO_NOW
        if [ $DO_STUDIO = 1 ]; then
            if ! git rev-parse -q --verify '@{upstream}' >/dev/null 2>&1; then NOTE_STUDIO="a git clone whose branch follows no other: not upgraded"
            elif ! git fetch -q --tags </dev/null 2>"$TMP/git"; then NOTE_STUDIO="could not check: $(tail -1 "$TMP/git")"; STUDIO_NEW= UNKNOWN=1
            elif [ "$(git rev-list --count 'HEAD..@{upstream}')" != 0 ]; then
                STUDIO_NEW=$(git describe --tags '@{upstream}' 2>/dev/null || git rev-parse --short '@{upstream}')
                TODO+=" studio"
                git_blocked
            fi
        fi
    else
        STUDIO_NOW=$(cat .studio-release 2>/dev/null || echo "an earlier release") STUDIO_NEW=$NEW
        if [ $DO_STUDIO = 1 ]; then
            [ -n "$STUDIO_NEW" ] || STUDIO_NEW=${STUDIO_VERSION:-}
            if [ -z "$STUDIO_NEW" ]; then
                STUDIO_NEW=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" 2>/dev/null | sed -n 's|.*/releases/tag/||p' || true)
            fi
            [ -n "$STUDIO_NEW" ] || { NOTE_STUDIO="could not check: GitHub cannot be reached"; UNKNOWN=1; }
            if [ -n "$STUDIO_NEW" ] && [ "$STUDIO_NEW" != "$STUDIO_NOW" ]; then
                if newer "$STUDIO_NEW" "$STUDIO_NOW" || [ -n "${STUDIO_VERSION:-}$SRC" ]; then TODO+=" studio"; else NOTE_STUDIO="newer than the latest release"; fi
            fi
        fi
    fi
    # rampart: the one Rampart Studio runs on (as setup.sh finds it), and the oldest the (new) Rampart Studio works with
    RAMPART= RAMPART_NOW= RAMPART_NEW= TOO_OLD=0 MINE=0
    local r need
    case $TODO in *studio*) [ $GIT = 1 ] || unpack ;; esac
    need=$(needed)
    for r in "$(conf RAMPART)" "$ROOT/rampart/bin/rampart" "$(command -v rampart || true)" "$HOME/.rampart/bin/rampart" /usr/local/rampart/bin/rampart; do
        [ -n "$r" ] && [ -x "$r" ] || continue
        [ -n "$RAMPART" ] || RAMPART=$r                 # the first there is, unless a later one is new enough
        newer "$need" "$("$r" --version 2>/dev/null | awk '$1 == "version:" { print $2; exit }')" || { RAMPART=$r; break; }
    done
    if [ -n "$RAMPART" ]; then
        RAMPART_NOW=$("$RAMPART" --version 2>/dev/null | awk '$1 == "version:" { print $2; exit }') RAMPART_NEW=$RAMPART_NOW
        case $(real "$RAMPART") in "$(pwd -P)"/*) MINE=1 ;; esac
        newer "$need" "${RAMPART_NOW:-0}" && TOO_OLD=1
        # (rampart --upgrade came with 0.8.0)
        if [ $DO_RAMPART = 1 ] || [ $TOO_OLD = 1 ]; then
            case $RAMPART_NOW in
                ""|0.[0-7].*) ;;
                *)  if ! "$RAMPART" --upgrade --check </dev/null >"$TMP/rampart" 2>&1; then
                        [ $MINE = 0 ] || UNKNOWN=1
                        [ $MINE = 0 ] || NOTE_RAMPART="could not check: $(sed -n 's/^ERROR: *//p' "$TMP/rampart" | head -1)"
                    elif ! grep -q "up to date" "$TMP/rampart"; then
                        RAMPART_NEW=$(sed -n 's/.*Available: *\([0-9][0-9.]*\).*/\1/p' "$TMP/rampart" | head -1)
                        if [ $MINE = 1 ]; then
                            TODO+=" rampart"; TOO_OLD=0
                            [ "$RAMPART_NEW" != "$RAMPART_NOW" ] || NOTE_RAMPART="some of its modules are newer"
                        elif [ "$RAMPART_NEW" != "$RAMPART_NOW" ]; then
                            NOTE_RAMPART="$RAMPART_NEW is out; not in this folder, so left as it is ($RAMPART --upgrade)"
                        fi
                    fi ;;
            esac
        fi
        if [ $TOO_OLD = 1 ] && [ $MINE = 1 ]; then        # its own, from before --upgrade: installed again
            TOO_OLD=0 OWN=1 NOTE_RAMPART="installed again, in ./rampart"; TODO+=" rampart"
        elif [ $TOO_OLD = 1 ]; then NOTE_RAMPART="too old: Rampart Studio $STUDIO_NEW needs $need or newer"; TODO+=" own"; fi
    fi
    # MoMoE: a release of it, in ./momoe or studio.conf MOMOE_DIR
    MOMOE=$(conf MOMOE_DIR); case $MOMOE in "") MOMOE=$ROOT/momoe ;; /*|[A-Za-z]:*) ;; *) MOMOE=$ROOT/$MOMOE ;; esac
    MOMOE_NOW= MOMOE_NEW=
    if [ -f "$MOMOE/RELEASE.json" ]; then
        MOMOE_NOW=$(json_version "$MOMOE/RELEASE.json") MOMOE_NEW=$MOMOE_NOW
        if [ "$(conf MOMOE_SHARED)" = yes ]; then NOTE_MOMOE="not Studio's own copy ($MOMOE), so left as it is (its ./update.sh)"
        elif [ $DO_MOMOE = 1 ]; then
            MOMOE_NEW=$(curl -fsSL --connect-timeout 15 "${MOMOE_FEED%/}/install-manifest.txt" 2>/dev/null | awk '{ print $2 }' | sed -n 's/^momoe-\([^-]*\)-.*/\1/p' | head -1 || true)
            [ -n "$MOMOE_NEW" ] || { NOTE_MOMOE="could not check: its newest version cannot be read"; UNKNOWN=1; }
            if newer "$MOMOE_NEW" "$MOMOE_NOW"; then TODO+=" momoe"
                [ $RESTART = 1 ] || { TODO=${TODO% momoe}; NOTE_MOMOE="not with --no-restart (its model must be stopped)"; }
            fi
        fi
    fi
}

# what git pull would refuse to do, found before anything is changed -> BLOCKED: why
git_blocked() {
    git merge-base --is-ancestor HEAD '@{upstream}' || { BLOCKED="this clone has commits of its own: merge or rebase them (git pull)"; return 0; }
    git diff --name-only HEAD '@{upstream}' | sort >"$TMP/new"
    { git diff --name-only HEAD; git ls-files --others --exclude-standard; } | sort >"$TMP/own"
    local both; both=$(comm -12 "$TMP/new" "$TMP/own")
    [ -z "$both" ] || BLOCKED="files changed or added here are also in the new version.  Commit them, or set them aside (git stash -u):
$(printf '%s\n' "$both" | head -8 | sed 's/^/    /')$([ "$(printf '%s\n' "$both" | wc -l)" -le 8 ] || printf '\n    ... %d in all' "$(printf '%s\n' "$both" | wc -l)")"
}

# the oldest rampart that Rampart Studio works with, once upgraded
needed() {
    local f=setup.sh
    case $TODO in *studio*)
        if [ -n "$SRC" ]; then f=$SRC/setup.sh
        elif [ $GIT = 1 ]; then git show '@{upstream}:setup.sh' >"$TMP/setup.sh"; f=$TMP/setup.sh
        fi ;;
    esac
    sed -n 's/^MIN_RAMPART=\([0-9.]*\).*/\1/p' "$f" | head -1
}

show() {
    echo
    row "Rampart Studio" "$STUDIO_NOW" "$STUDIO_NEW" studio $DO_STUDIO "$NOTE_STUDIO"
    [ -z "$RAMPART" ] || row "Rampart" "$RAMPART_NOW" "$RAMPART_NEW" rampart $DO_RAMPART "$NOTE_RAMPART"
    [ -z "$MOMOE_NOW" ] || row "MoMoE" "$MOMOE_NOW" "$MOMOE_NEW" momoe $DO_MOMOE "$NOTE_MOMOE"
}
row() {   # name now new key asked note
    local t="up to date"
    case " $TODO " in *" $4 "*) t="-> $3" ;; esac
    [ "$5" = 1 ] || t="left as it is"
    [ "$4 $TOO_OLD" != "rampart 1" ] || { printf '  %-15s %-14s %s\n' "$1" "$2" "$6"; return; }
    case " $TODO " in *" $4 "*) [ -z "$6" ] || t+=" ($6)" ;; *) [ -z "$6" ] || t=$6 ;; esac
    printf '  %-15s %-14s %s\n' "$1" "$2" "$t"
}

# what the new Rampart Studio brings: every section of its CHANGELOG.md newer than the version here, in short: the headings,
# and each item's name (its bold start), or its first words
whats_new() {
    local log=$TMP/changelog tag=$STUDIO_NEW now=${STUDIO_NOW#v}
    if [ $GIT = 1 ]; then git show '@{upstream}:CHANGELOG.md' >"$log" 2>/dev/null || return 0; tag=$(git rev-parse '@{upstream}')
    else cp "$SRC/CHANGELOG.md" "$log" 2>/dev/null || return 0; fi
    awk -v now="$now" '
        function newer(a, b,   x, y, i) { split(a, x, /[.-]/); split(b, y, /[.-]/)
            for (i = 1; i <= 3; i++) if (x[i] + 0 != y[i] + 0) return x[i] + 0 > y[i] + 0; return 0 }
        function out(t, first, next_,   n, w, i, l, e) { n = split(t, w, " "); l = first; e = 1
            for (i = 1; i <= n; i++) { if (!e && length(l) + length(w[i]) + 1 > 100) { print l; l = next_; e = 1 }
                l = l (e ? "" : " ") w[i]; e = 0 } if (!e) print l }
        function item() { if (it == "") return
            if (match(it, /^\*\*[^*]+\*\*/)) { t = substr(it, 3, RLENGTH - 4); sub(/[.:]+$/, "", t); names = names (names == "" ? "" : ", ") t }
            else { t = it; gsub(/\*\*/, "", t); if (match(t, /; |[.] [A-Z]/)) t = substr(t, 1, RSTART - 1)
                if (match(t, /: /) && RSTART > 60) t = substr(t, 1, RSTART - 1)
                sub(/[.:;]$/, "", t)
                if (length(t) > 185) { t = substr(t, 1, 185); sub(/[ ,]+[^ ]*$/, "", t); t = t "..." } rest = rest t "\n" }
            it = "" }
        function part(   k, i, r) { item(); if (head != "" && names rest != "") {
                if (head != " ") print "  " head
                if (names != "") out(names, "    ", "    ")
                k = split(rest, r, "\n"); for (i = 1; i < k; i++) out(r[i], "    - ", "      ") }
            head = names = rest = "" }
        { sub(/\r$/, ""); gsub(/`/, "") }
        /^## / { part(); v = $2; sub(/^v/, "", v)
            on = v ~ /^[0-9]/ && (now ~ /^[0-9]/ ? newer(v, now) : !seen); seen = 1
            if (on) { print ""; print "New in Rampart Studio " v ":"; head = " " } next }
        !on { next }
        /^### / { part(); head = substr($0, 5); next }
        /^- / { item(); it = substr($0, 3); next }
        /^  / && it != "" { t = $0; sub(/^ +/, "", t); it = it " " t; next }
        /^[ \t]*$/ { item() }
        END { part() }' "$log" >"$TMP/new-in"
    [ -s "$TMP/new-in" ] || return 0
    sed 's/^ *$//' "$TMP/new-in"
    echo; echo "  All of it: https://github.com/$REPO/blob/$tag/CHANGELOG.md"
}

confirm() {
    RUNNING=0; ./studio.sh status 2>/dev/null | grep -q "^Web server running" && RUNNING=1
    echo
    if [ $RUNNING = 1 ] && [ $RESTART = 1 ]; then echo "Rampart Studio is running; it restarts at the end (answers and images being made then are lost)."; fi
    [ $YES = 0 ] || return 0
    local a=
    # (install-studio.sh may itself come from a pipe: the question goes to the terminal)
    (: </dev/tty) 2>/dev/null || die "no terminal to ask on: run it with --yes"
    read -r -p "Upgrade? [Y/n] " a </dev/tty || a=n
    case $a in ""|[Yy]*) ;; *) echo "Nothing changed."; exit 0 ;; esac
}

real() { local p=$1 l; while [ -L "$p" ]; do l=$(readlink "$p"); case $l in /*) p=$l ;; *) p=$(dirname "$p")/$l ;; esac; done; (cd "$(dirname "$p")" && echo "$(pwd -P)/$(basename "$p")"); }

# ---- the steps

# the rampart in use is elsewhere, and too old
own_rampart_or_stop() {
    local a= how="rampart --upgrade"
    case $RAMPART_NOW in ""|0.[0-7].*) how="curl -fsSL https://get.rampart.dev/ | sh" ;; *) how="$RAMPART --upgrade       (with sudo if you cannot write to it)" ;; esac
    if [ $OWN = 0 ]; then
        echo
        echo "Rampart Studio runs on $RAMPART, which is too old."
        echo "It is not in Rampart Studio's folder and other programs may use it, so it is not changed.  Rampart Studio can"
        echo "have one of its own instead, in $ROOT/rampart (about 1.3 GB with its modules)."
        if [ $YES = 0 ] && (: </dev/tty) 2>/dev/null; then
            read -r -p "Install rampart there? [Y/n] " a </dev/tty || a=n
            case $a in ""|[Yy]*) OWN=1 ;; esac
        fi
    fi
    [ $OWN = 1 ] || { cat >&2 <<END

Nothing was changed.  To upgrade the rampart you have, then Rampart Studio:
    $how
    $AGAIN
or, to give Rampart Studio its own, $([ "$AGAIN" = ./upgrade.sh ] && echo "run:
    ./upgrade.sh --own-rampart" || echo "run the second one alone, in a terminal, and answer y.")
END
        exit 1; }
}

upgrade_rampart() {
    [ $OWN = 0 ] || return 0            # (setup.sh installs it)
    say "Rampart $RAMPART_NOW -> $RAMPART_NEW"
    "$RAMPART" --upgrade </dev/null || die "Rampart was not upgraded (above): nothing else was changed"
}

unpack() {   # the release STUDIO_NEW -> SRC
    [ -z "$SRC" ] || return 0
    curl -fsSL "https://github.com/$REPO/archive/refs/tags/$STUDIO_NEW.tar.gz" -o "$TMP/studio.tar.gz" || die "could not download Rampart Studio $STUDIO_NEW"
    mkdir "$TMP/x" && tar xzf "$TMP/studio.tar.gz" -C "$TMP/x" || die "could not unpack Rampart Studio $STUDIO_NEW"
    SRC=$(find "$TMP/x" -mindepth 1 -maxdepth 1 -type d | head -1)
    [ -n "$SRC" ] && [ -f "$SRC/setup.sh" ] || die "$STUDIO_NEW does not look like Rampart Studio"
}

upgrade_studio() {
    say "Rampart Studio $STUDIO_NOW -> $STUDIO_NEW"
    if [ $GIT = 1 ]; then
        git pull --ff-only </dev/null || die "git pull did not succeed (above): Rampart Studio was not changed.  Commit or set aside your own changes, then run
         ./upgrade.sh again"
    else
        unpack
        cp -R "$SRC/." "$ROOT/"
        echo "$STUDIO_NEW" > .studio-release
        echo "Its files are in place."
    fi
}

restart_and_momoe() {
    local root=
    # Let's Encrypt: studio.sh starts and stops as root (ports 80 and 443)
    [ "$(conf HTTPS)" = letsencrypt ] && [ "$(id -u)" != 0 ] && root=sudo
    if [ $RUNNING = 1 ] && [ $RESTART = 1 ]; then say "Stopping Rampart Studio"; $root ./studio.sh stop; fi
    local bad=
    case $TODO in *momoe*)
        say "MoMoE $MOMOE_NOW -> $MOMOE_NEW"
        mkdir -p web_server/data/momoe/config
        case $(uname -s) in
            MINGW*|MSYS*) XDG_CONFIG_HOME="$ROOT/web_server/data/momoe/config" web_server/lib/studio-momoe-windows.sh update "$MOMOE" || bad=1 ;;
            *) (cd "$MOMOE" && XDG_CONFIG_HOME="$ROOT/web_server/data/momoe/config" MOMOE_FEED="$MOMOE_FEED" ./update.sh </dev/null) || bad=1 ;;
        esac ;;
    esac
    if [ $RUNNING = 1 ] && [ $RESTART = 1 ]; then
        say "Starting Rampart Studio"
        $root ./studio.sh start || die "Rampart Studio did not start: see above"
    elif [ $RUNNING = 1 ]; then echo; echo "Rampart Studio still runs the version it was started with.  When it suits:  ./studio.sh restart"; fi
    [ -z "$bad" ] || die "MoMoE's update did not finish (above); the rest was upgraded.  Try again with ./upgrade.sh"
}

main "$@"; exit $?
