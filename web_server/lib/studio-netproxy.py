"""Rampart Studio: the internet proxy of a chat's sandbox (lib/studio-sandbox.js), run outside
the sandbox, one per session.  The sandbox has no network of its own; with the administrator's
"Internet access: ask the user", its https_proxy/http_proxy point here, and this lets through only
the hosts the user allowed for the chat (the request_internet tool's prompt).

  --allow FILE    JSON {"all": bool, "hosts": ["api.example.com", "*.example.org"]}, read again
                  when it changes (Studio writes it as the user answers; the sandbox cannot)
  --off FILE      while this file exists (the administrator turned access off), nothing is allowed
  --log FILE      a JSON line per request: {t, host, port, ok, why}
  --fd N          listen on this inherited TCP socket (macOS: bound on 127.0.0.1 by the supervisor)
  --unix PATH     or on a unix socket (Linux: mounted into the sandbox, which forwards to it)
  --parent PID    exit when that process is gone (macOS: the session's supervisor)
  --stdin         exit when stdin closes (Linux: Studio holds the other end)

HTTPS goes through as a tunnel (CONNECT): nothing is decrypted.  Plain HTTP is forwarded with
"Connection: close", one request per connection.  Private, loopback, link-local and other
non-public addresses are always refused, whatever the host's name, and the address checked is
the one connected to.
"""
import ipaddress
import json
import os
import select
import socket
import sys
import threading
import time

ARGS = {}
i = 1
while i < len(sys.argv):
    k = sys.argv[i]
    if k == "--stdin":
        ARGS["stdin"] = True
        i += 1
    else:
        ARGS[k.lstrip("-")] = sys.argv[i + 1]
        i += 2

HEAD_MAX = 64 * 1024
IDLE = 300            # seconds a connection may be idle
CONNECT_TIMEOUT = 15
MAX_CONN = 64
LOG_MAX = 1024 * 1024
slots = threading.Semaphore(MAX_CONN)
lock = threading.Lock()
cache = {"mtime": None, "all": False, "hosts": []}


def allowed_hosts():
    path = ARGS.get("allow")
    try:
        m = os.stat(path).st_mtime_ns
    except (OSError, TypeError):
        return False, []
    with lock:
        if m != cache["mtime"]:
            try:
                with open(path) as f:
                    j = json.load(f)
                cache["all"] = bool(j.get("all"))
                cache["hosts"] = [str(h).lower().rstrip(".") for h in j.get("hosts") or []]
            except (OSError, ValueError):
                cache["all"], cache["hosts"] = False, []
            cache["mtime"] = m
        return cache["all"], cache["hosts"]


def is_allowed(host):
    if ARGS.get("off") and os.path.exists(ARGS["off"]):
        return False
    every, hosts = allowed_hosts()
    if every:
        return True
    for h in hosts:
        if host == h or (h.startswith("*.") and (host == h[2:] or host.endswith(h[1:]))):
            return True
    return False


def log(host, port, ok, why=""):
    path = ARGS.get("log")
    if not path:
        return
    try:
        with lock:
            if os.path.exists(path) and os.path.getsize(path) > LOG_MAX:
                os.replace(path, path + ".old")
            with open(path, "a") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": host, "port": port,
                                    "ok": ok, "why": why}) + "\n")
    except OSError:
        pass


def public(addr):
    ip = ipaddress.ip_address(addr.split("%")[0])
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def open_upstream(host, port):
    """a connection to host:port at a public address, or (None, why)"""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return None, "the name %s was not found" % host
    addrs = [x for x in infos if public(x[4][0])]
    if not addrs:
        return None, "%s is not a public address" % host
    err = "could not connect to %s:%d" % (host, port)
    for fam, typ, proto, _, sa in addrs[:4]:
        s = socket.socket(fam, typ, proto)
        s.settimeout(CONNECT_TIMEOUT)
        try:
            s.connect(sa)
            s.settimeout(None)
            return s, None
        except OSError as e:
            err = "could not connect to %s:%d (%s)" % (host, port, e.strerror or e)
            s.close()
    return None, err


def reply(c, code, text, body):
    b = body.encode()
    c.sendall(("HTTP/1.1 %d %s\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: %d\r\n"
               "Connection: close\r\n\r\n" % (code, text, len(b))).encode() + b)


def refuse_host(host):
    return ("Rampart Studio's sandbox: internet access to %s is not allowed for this chat. Ask the user "
            "for it with the request_internet tool (hosts: [\"%s\"]).\n" % (host, host))


def pipe(a, b):
    socks = [a, b]
    peer = {a: b, b: a}
    done = set()
    while len(done) < 2:
        r, _, _ = select.select([s for s in socks if s not in done], [], [], IDLE)
        if not r:
            return
        for s in r:
            try:
                d = s.recv(65536)
            except OSError:
                return
            if not d:
                done.add(s)
                try:
                    peer[s].shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                continue
            try:
                peer[s].sendall(d)
            except OSError:
                return


def handle(c):
    up = None
    try:
        c.settimeout(30)
        data = b""
        while b"\r\n\r\n" not in data:
            d = c.recv(16384)
            if not d:
                return
            data += d
            if len(data) > HEAD_MAX:
                return reply(c, 431, "Request Header Fields Too Large", "Request head too large.\n")
        head, rest = data.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        if len(parts) != 3:
            return reply(c, 400, "Bad Request", "Bad request.\n")
        method, target, version = parts
        if method == "CONNECT":
            host, _, port = target.rpartition(":")
            path = None
        else:
            if not target.lower().startswith("http://"):
                return reply(c, 400, "Bad Request", "Rampart Studio's sandbox proxy takes http:// URLs, and "
                             "https through CONNECT.\n")
            rest_url = target[7:]
            hostport, slash, tail = rest_url.partition("/")
            path = "/" + tail if slash else "/"
            if "?" in hostport:
                hostport, q = hostport.split("?", 1)
                path = "/?" + q
            host, sep, port = hostport.rpartition(":")
            if not sep or not port.isdigit() or "]" in port:
                host, port = hostport, "80"
        host = host.strip("[]").lower().rstrip(".")
        if "@" in host:
            host = host.rsplit("@", 1)[1]
        try:
            port = int(port)
            if not 0 < port < 65536:
                raise ValueError
        except ValueError:
            return reply(c, 400, "Bad Request", "Bad port.\n")
        if not host:
            return reply(c, 400, "Bad Request", "No host.\n")
        if not is_allowed(host):
            log(host, port, False, "not allowed")
            return reply(c, 403, "Forbidden", refuse_host(host))
        up, why = open_upstream(host, port)
        if not up:
            log(host, port, False, why)
            return reply(c, 502, "Bad Gateway", "Rampart Studio's sandbox proxy: %s.\n" % why)
        log(host, port, True)
        c.settimeout(None)
        if method == "CONNECT":
            c.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if rest:
                up.sendall(rest)
        else:
            keep = [l for l in lines[1:] if l.split(":", 1)[0].strip().lower() not in
                    ("proxy-connection", "proxy-authorization", "connection", "keep-alive")]
            if not any(l.lower().startswith("host:") for l in keep):
                keep.insert(0, "Host: " + (host if port == 80 else "%s:%d" % (host, port)))
            up.sendall(("%s %s %s\r\n" % (method, path, version) + "\r\n".join(keep) +
                        "\r\nConnection: close\r\n\r\n").encode("latin-1") + rest)
        pipe(c, up)
    except Exception:
        pass
    finally:
        for s in (c, up):
            if s:
                try:
                    s.close()
                except OSError:
                    pass
        slots.release()


def watch():
    parent = int(ARGS.get("parent") or 0)
    if ARGS.get("stdin"):
        def w():
            try:
                while sys.stdin.buffer.read(4096):
                    pass
            except Exception:
                pass
            os._exit(0)
        threading.Thread(target=w, daemon=True).start()
    while parent:
        time.sleep(2)
        try:
            os.kill(parent, 0)
        except ProcessLookupError:
            os._exit(0)
        except PermissionError:
            pass
        if os.getppid() != parent:
            os._exit(0)


def main():
    if ARGS.get("fd"):
        srv = socket.socket(fileno=int(ARGS["fd"]))
    else:
        path = ARGS["unix"]
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        os.chmod(path, 0o666)
    srv.listen(128)
    threading.Thread(target=watch, daemon=True).start()
    while True:
        try:
            c, _ = srv.accept()
        except OSError:
            continue
        if not slots.acquire(blocking=False):
            try:
                reply(c, 503, "Service Unavailable", "Too many connections.\n")
            finally:
                c.close()
            continue
        threading.Thread(target=handle, args=(c,), daemon=True).start()


main()
