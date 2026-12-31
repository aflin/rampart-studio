"""Rampart Studio: makes single-file Rampart programs (rampart-extras.rst, "Single-File Bundles") of an app in a chat's
sandbox; run inside the sandbox by the bundle_app tool (lib/studio-sandboxtools.js), its job as JSON in $RUN_DIR/input.

  {"op": "scan", "app", "entry", "modules"}   -> {"entry", "server", "modules", "warnings"} or {"error"}
  {"op": "build", ... + "name", "data", "builds", "platforms": {name: {dir, exe, files}}, "scan"}
                                              -> {"made": [{"platform", "path", "size"}]} or {"error"}

A bundle is the platform's rampart executable with a zip appended: the app, the modules it needs beside it, and
entry_script.js, which rampart runs.  For an app in the web server's layout that is WRAPPER, which starts
web_server_conf.js with its data and logs outside the bundle and rampart's options for bundles (--port, --host...)."""
import json, os, re, shutil, subprocess, sys, zipfile

ENTRIES = ("entry_script.js", "entry-script.js", "entryScript.js", "entryscript.js")
SKIP_DIRS = {".git", ".svn", "__pycache__"}
SKIP = re.compile(r"(\.pid|\.swp|~|^\.DS_Store)$")
REQUIRE = re.compile(r"""require\s*\(\s*["'](rampart-[A-Za-z0-9_-]+)(?:\.js|\.so)?["']\s*\)""")
WRAPPER = """/* starts web_server_conf.js from the bundle, with its data and logs outside it: bundleSetup() whether or not it is
   called there, and any other setting that names a file in data/ or logs/ (accessLog, errorLog...) moved with them */
var ws = require("rampart-webserver"), start = ws.web_server_conf, setup = ws.bundleSetup, done = false;
ws.bundleSetup = function (conf) {
    done = true;
    if (conf.bindFd !== undefined) { delete conf.bindFd; conf.port = conf.port || 8088; }   /* a Mac's sandbox: a port passed in */
    conf = setup(conf);
    for (var k in conf)
        if (typeof conf[k] == "string")
            conf[k] = conf[k].replace(/^:zip:\\/+(data|logs)(?=\\/|$)/, function (x, d) { return d == "data" ? conf.dataRoot : conf.logRoot; });
    return conf;
};
ws.web_server_conf = function (conf) { return start(done ? conf : ws.bundleSetup(conf)); };
rampart.include(":zip:/web_server_conf.js");
"""


def files(app, data):
    """the app's files -> (path, name in the bundle); not its data (unless asked), logs, or bundles made before"""
    for d, dirs, names in os.walk(app, followlinks=False):
        rel = os.path.relpath(d, app)
        rel = "" if rel == "." else rel + "/"
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and
                         not (rel == "" and (x in ("logs", "bundles") or x == "data" and not data)))
        for n in sorted(names):
            p = os.path.join(d, n)
            if not SKIP.search(n) and os.path.isfile(p):
                yield p, rel + n


def code(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        s = f.read()
    s = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), s, flags=re.S)
    return re.sub(r"(^|[^:\"'\\])//.*$", r"\1", s, flags=re.M)


def scan(job):
    app = job["app"]
    if not os.path.isdir(app):
        return {"error": "no such folder: " + app}
    root = [n for n in sorted(os.listdir(app)) if n.endswith(".js")]
    entry = job.get("entry") or next((e for e in ENTRIES if e in root), None) or \
        ("web_server_conf.js" if "web_server_conf.js" in root else root[0] if len(root) == 1 else None)
    if not entry or not os.path.isfile(os.path.join(app, entry)):
        return {"error": (("no such file in the folder: " + entry) if entry else "which script starts the app? Give it as `entry`") +
                ". The folder's scripts: " + (", ".join(root) or "none")}
    if "/" in entry:
        return {"error": "the entry script must be in the folder itself, not in a subfolder"}
    if os.path.islink(os.path.join(app, entry)) and os.path.realpath(os.path.join(app, entry)) == os.path.realpath(os.path.join(app, "web_server_conf.js")):
        entry = "web_server_conf.js"
    mods, warn = set(job.get("modules") or []), []
    for p, name in files(app, False):
        if not name.endswith(".js") or name.startswith("html/"):
            continue
        src = code(p)
        mods.update(REQUIRE.findall(src))
        if re.search(r"""^\s*["']use babel""", src, re.M):
            mods.update(("babel", "babel-polyfill"))
        if name == "web_server_conf.js" and re.search(r"^\s*authMod\s*:\s*true", src, re.M):
            mods.add("rampart-auth")
        for i, line in enumerate(src.split("\n")):
            if name != "web_server_conf.js" and re.search(r"scriptPath.*\b(data|logs?|db|tmp)\b", line):
                warn.append("%s:%d: %s" % (name, i + 1, line.strip()[:120]))
    server = entry == "web_server_conf.js"
    if server:
        mods.add("rampart-webserver")
    return {"entry": entry, "server": server, "modules": sorted(mods), "warnings": warn[:10]}


def defaults(app):
    """how the server starts, for the bundle's --help"""
    js = ('var c=require(process.scriptPath+"/web_server_conf.js")();rampart.utils.printf("%J",{bindAll:!!c.bindAll,'
          'ipAddr:c.ipAddr,port:c.port||c.ipPort||8088,secure:!!c.secure});')
    try:
        d = json.loads(subprocess.run(["rampart", "-c", js], cwd=app, capture_output=True, text=True, timeout=15).stdout)
        return d if isinstance(d, dict) else {"port": 8088}
    except Exception:
        return {"port": 8088}


def build(job):
    app, sc, made = job["app"], job["scan"], []
    out = os.path.join(os.path.expanduser("~"), "bundles")
    os.makedirs(out, exist_ok=True)
    info = {"name": job["name"], "dataDir": "~/.rampart/%s/data" % job["name"], "logsDir": "~/.rampart/%s/logs" % job["name"],
            "seedPolicy": "first", "defaults": defaults(app)} if sc["server"] else None
    for plat, b in job["platforms"].items():
        base = os.path.join(job["builds"], b["dir"])
        dest = os.path.join(out, job["name"] + "-" + plat + (".exe" if plat.startswith("windows") else ""))
        tmp = dest + ".part"
        # the zip on its own first: its offsets count from its own start, as rampart reads them
        with zipfile.ZipFile(tmp + ".zip", "w", zipfile.ZIP_DEFLATED, allowZip64=False, strict_timestamps=False) as z:
            names = set()
            for p, name in files(app, job.get("data")):
                if name in ENTRIES:
                    continue
                if sc["server"] and name == "web_server_conf.js":       # include() takes no #! line
                    with open(p, "rb") as f:
                        z.writestr(name, re.sub(rb"\A#!", b"//#!", f.read()))
                else:
                    z.write(p, name)
                names.add(name)
            for f in b["files"]:
                n = os.path.basename(f)
                if n not in names:
                    z.write(os.path.join(base, f), n)
            if sc["server"]:
                z.writestr("entry_script.js", WRAPPER)
            else:
                z.write(os.path.join(app, sc["entry"]), "entry_script.js")
            if info:
                z.writestr("bundle.json", json.dumps(dict(info, platform=plat)))
        with open(tmp, "wb") as o:
            for part in (os.path.join(base, b["exe"]), tmp + ".zip"):
                with open(part, "rb") as i:
                    shutil.copyfileobj(i, o, 1 << 20)
        os.remove(tmp + ".zip")
        os.chmod(tmp, 0o755)
        os.replace(tmp, dest)
        made.append({"platform": plat, "path": dest, "size": os.path.getsize(dest)})
    return {"made": made}


with open(os.path.join(os.environ["RUN_DIR"], "input"), encoding="utf-8") as f:
    job = json.load(f)
try:
    print(json.dumps(scan(job) if job["op"] == "scan" else build(job)))
except Exception as e:
    print(json.dumps({"error": "%s: %s" % (type(e).__name__, e)}))
