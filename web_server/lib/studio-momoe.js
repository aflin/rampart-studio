/* Rampart Studio: MoMoE (https://github.com/aflin/momoe), a second engine for the chat model, beside
   rampart's llama-server: it runs large mixture-of-experts models on one graphics card plus system RAM,
   keeping the experts in use on the GPU (much faster than llama.cpp when the model does not fit on the
   card).  lib/studio-llamaserver.js runs the chat model with it when the model's config says
   engine: "momoe"; the Models page (apps/models.js) asks it what it runs and with what options.

   MoMoE is a folder of its own: <studio>/momoe (studio.conf MOMOE_DIR to use another), installed by
   ./setup.sh --momoe with MoMoE's installer (MOMOE_DIR=..., MOMOE_NO_SETUP=1) and updated with its
   ./update.sh.  It runs the models in Studio's store (~/.rampart/models/gen) where they are: setup
   --gguf FILE with the model's own projector and draft (Studio's manifest), --leave-model-folder (it
   writes nothing beside them: what it prepares goes into its own folder).  Its settings are kept in
   data/momoe/config (XDG_CONFIG_HOME; on Windows APPDATA), apart from those of any other MoMoE on this machine:
   on Windows its setup moves the model files of every install it knows of into its own folder.

   One MoMoE folder runs one server: the chat model (pup stays on llama-server).  Each model gets a
   MoMoE config named studio-<model>; setup runs before every start (quick once the model is
   prepared; the first time, minutes for some models), as a job in the background:

     data/llm/momoe-job.pid        the job (setup, then start), while it runs
     data/llm/momoe-job.log        setup's and the start's messages
     data/llm/momoe-progress.jsonl setup's steps, a JSON line each (--progress-file)
     data/llm/momoe-setup.json     setup's result ({ok, config, ...} or {ok: false, error, hint})

   MoMoE's JSON commands (0.1.5): models, inspect, options, setup --json, status --json,
   remove NAME --yes --json. */

rampart.globalize(rampart.utils);

var ROOT = process.scriptPath + "/..";
var DATA = serverConf.dataRoot;
var CONFIG_HOME = DATA + "/momoe/config";
var JOB = DATA + "/llm/momoe-job";
var WINDOWS = /^win/i.test(process.platform || "") || /MINGW|MSYS/i.test(shell("uname -s").stdout);

function quote(s) {
    return "'" + String(s).replace(/'/g, "'\\''") + "'";
}

/* studio.conf MOMOE_DIR, else <studio>/momoe */
function dir() {
    var d = null;
    try {
        var m = /^MOMOE_DIR=([^ #\n]*)/m.exec(readFile(ROOT + "/studio.conf", true));
        if (m && m[1]) d = m[1].replace(/"/g, "");
    } catch (e) {}
    if (d && d.charAt(0) !== "/" && !/^[A-Za-z]:/.test(d)) d = ROOT + "/" + d;
    return d || ROOT + "/momoe";
}

/* a MoMoE of the user's own that Studio was told to use (setup.sh, the Models page): Studio never updates it */
function shared() {
    try { return /^MOMOE_SHARED="?yes/m.test(readFile(ROOT + "/studio.conf", true)); } catch (e) { return false; }
}

/* a MoMoE already on this machine that Studio could use, as setup.sh looks for it: the `momoe` command's, or ~/momoe
   -> {dir, version} or null */
var foundCache, foundAt = 0;
function found() {
    if (WINDOWS || stat(dir())) return null;
    if (Date.now() - foundAt < 30000) return foundCache;
    foundAt = Date.now();
    var hit = null, c = shell("command -v momoe").stdout.trim(), ds = [];
    try { if (c.charAt(0) === "/") ds.push(realPath(c).replace(/\/[^\/]*$/, "")); } catch (e) {}
    ds.push((process.env.HOME || "/nowhere") + "/momoe");
    ds.forEach(function (d) {
        if (hit || /[\s#"]/.test(d) || !stat(d + "/momoe") || !stat(d + "/setup.py") || !stat(d + "/.venv")) return;
        var v = null;
        try { v = JSON.parse(readFile(d + "/RELEASE.json", true)).version; }
        catch (e) { v = shell("git -C " + quote(d) + " describe --tags --match 'momoe-*' 2>/dev/null").stdout.trim().replace(/^momoe-/, ""); }
        if (v && recentEnough(v)) hit = { dir: d, version: v };
    });
    return (foundCache = hit);
}

function exe() {
    var d = dir(), e = d + "/momoe" + (WINDOWS ? ".bat" : "");
    return stat(e) ? e : null;
}

/* the oldest MoMoE with the JSON commands Studio uses (models, inspect, options, setup --json, ...) */
var MIN_VERSION = "0.1.5";

function version() {
    try { return JSON.parse(readFile(dir() + "/RELEASE.json", true)).version || null; } catch (e) { return null; }
}

/* a.b.c(-pre) against MIN_VERSION, or `than': a pre-release of it counts as it */
function recentEnough(v, than) {
    var a = String(v || "0").split("-")[0].split(".").map(Number), b = (than || MIN_VERSION).split(".").map(Number);
    for (var i = 0; i < 3; i++) if ((a[i] || 0) !== b[i]) return (a[i] || 0) > b[i];
    return true;
}

/* installed: its launcher and its Python environment; a release recent enough (a git clone: assumed) */
function installed() {
    var d = dir();
    return !!exe() && !!stat(d + "/.venv");
}
function available() {
    return installed() && (!stat(dir() + "/RELEASE.json") || recentEnough(version()));
}
/* why it is not available, or null */
function why() {
    if (available()) return null;
    if (!exe()) return "MoMoE is not installed (./setup.sh --momoe)";
    if (!stat(dir() + "/.venv")) return "MoMoE is not set up (./setup.sh --momoe)";
    return "MoMoE " + version() + " is older than " + MIN_VERSION + ", which Rampart Studio needs (./setup.sh --momoe updates it)";
}

/* for every MoMoE command (shell assignments): its own settings folder, GPUs numbered as nvidia-smi */
function env() {
    mkdir(CONFIG_HOME);
    return "XDG_CONFIG_HOME=" + quote(CONFIG_HOME) + (WINDOWS ? " APPDATA=\"$(cygpath -w " + quote(CONFIG_HOME) + ")\"" : "") +
           " CUDA_DEVICE_ORDER=PCI_BUS_ID";
}
function envPrefix() {
    return "cd " + quote(dir()) + " && " + env() + " ";
}

/* run `momoe args...` and read its JSON answer -> the object, or {ok: false, error} */
function run(args) {
    if (!available()) return { ok: false, error: why() };
    var r = shell(envPrefix() + quote(exe()) + " " + args.map(quote).join(" ") + " </dev/null 2>/dev/null");
    try { return JSON.parse(r.stdout); }
    catch (e) { return { ok: false, error: "MoMoE gave no answer to " + args[0] + (r.stdout ? ": " + r.stdout.slice(-300) : "") }; }
}

/* ---- what it runs ---- */

/* a small cache on disk, kept by key; entries made by another MoMoE version are dropped */
function cacheGet(name, key, maxAge) {
    try {
        var c = JSON.parse(readFile(DATA + "/momoe/" + name + ".json", true));
        var e = c[key];
        if (e && e.version === version() && (!maxAge || Date.now() - e.at < maxAge)) return e.value;
    } catch (x) {}
    return null;
}
function cachePut(name, key, value) {
    var p = DATA + "/momoe/" + name + ".json", c = {};
    try { c = JSON.parse(readFile(p, true)); } catch (x) {}
    c[key] = { version: version(), at: Date.now(), value: value };
    mkdir(DATA + "/momoe");
    writeFile(p + ".tmp", JSON.stringify(c));
    rename(p + ".tmp", p);
}

/* a file's identity for the caches: its path, size and time */
function fileKey(f) {
    var s = f ? stat(f) : null;
    return s ? f + "|" + s.size + "|" + (s.mtime && s.mtime.getTime ? s.mtime.getTime() : s.mtime) : String(f);
}

/* a file's SHA-256, kept until the file changes (2 GB takes a few seconds) -> hex or null */
function sha256(f) {
    var key = fileKey(f), hit = cacheGet("sha256", key);
    if (hit) return hit;
    var m = /^\\?([0-9a-f]{64})\b/.exec(shell("sha256sum " + quote(f) + " 2>/dev/null || shasum -a 256 " + quote(f)).stdout);
    if (m) cachePut("sha256", key, m[1]);
    return m ? m[1] : null;
}

/* a file of a model where MoMoE's setup looks for one shared by a family's sizes: beside the model, one folder up, or in
   a ...-shared folder there -> its path or null */
function beside(file, name) {
    var dir = file.replace(/\/[^\/]*$/, ""), up = dir.replace(/\/[^\/]*$/, ""), ds = [dir, up];
    try { readDir(up).forEach(function (n) { if (/-shared$/.test(n)) ds.push(up + "/" + n); }); } catch (e) {}
    return ds.filter(function (d) { return stat(d + "/" + name); }).map(function (d) { return d + "/" + name; })[0] || null;
}

/* a model of MoMoE's list whose files are not all named as parts of it (DeepSeek-V4.1-Flash: part 6 of 6 is the table
   its sizes share, under a name of its own).  By its first file MoMoE does not take it ("missing beside it"), by its name in
   the list and the folder it is in it does.  -> {f: family, z: size, dir} when file is its first and all are here, or null */
function byName(file) {
    var m = /-00001-of-(\d{5})\.gguf$/i.exec(file), cat, hit = null;
    if (!m || stat(file.replace(/-00001-of-(\d{5})\.gguf$/i, "-$1-of-$1.gguf"))) return null;
    cat = catalog();
    ((cat && cat.families) || []).forEach(function (f) { (f.sizes || []).forEach(function (z) {
        var fs = z.files || [], first = fs.filter(function (x) { return x.role === "model"; })[0], dir = file.replace(/\/[^\/]*$/, "");
        if (hit || !first || first.name !== file.split("/").pop() || !fs.some(function (x) { return x.role === "table"; })) return;
        if (fs.every(function (x) { return x.role === "model" ? stat(dir + "/" + x.name) : x.role !== "table" || beside(file, x.name); }))
            hit = { f: f, z: z, dir: dir };
    }); });
    return hit;
}

/* what inspect says of such a model, from the list */
function inspectByName(n) {
    var d = n.f.drafting || {};
    return { schema: 1, ok: true, name: n.f.title + " " + n.z.id, family: n.f.id, arch: n.f.arch || null, runs: !!n.f.runs_here, why_not: n.f.why_not || null,
             engine: n.f.runs_here ? n.f.engine : null, listed: { family: n.f.id, size: n.z.id, key: n.z.key || n.z.id }, ram_gb: n.z.ram_gb || null,
             prepared_gb: null, images: { possible: !!n.f.images, mmproj: null }, drafting: { possible: d.kind ? [d.kind] : [], draft: null } };
}

/* whether MoMoE runs this model file (and with these companions), and as what (momoe inspect) */
function inspect(file, mmproj, draft) {
    var n = byName(file);
    if (n) return inspectByName(n);
    var key = [fileKey(file), mmproj ? fileKey(mmproj) : "", draft ? fileKey(draft) : ""].join("#");
    var hit = cacheGet("inspect", key);
    if (hit) return hit;
    var a = ["inspect", file, "--json"];
    if (mmproj) a.push("--mmproj", mmproj);
    if (draft) a.push("--draft", draft);
    var r = run(a);
    if (r.schema) cachePut("inspect", key, r);
    return r;
}

/* MoMoE's own engines keep the experts in use in a pool, whose size setup takes from 0.2.0 (--pool-gib), though it does not list
   the option.  (a git clone has no version here: not offered) */
function hasPool(file) {
    return recentEnough(version(), "0.2.0") && /^momoe-(metal|cuda)$/.test(inspect(file).engine || "");
}
function withPool(file, r) {
    if (!r.ok || !r.options || r.options.some(function (o) { return o.flag === "--pool-gib"; }) || !hasPool(file)) return r;
    var was = null;
    try {
        var c = JSON.parse(readFile(dir() + "/config/" + configName(file) + ".json", true)), i = (c.args || []).indexOf("--pool-gib");
        if (c.pool_gib === undefined && i >= 0) was = c.args[i + 1];
    } catch (e) {}
    r.options.push({ flag: "--pool-gib", label: "Expert pool (GiB)", type: "float", applies: true, min: 1, default: null,
                     help: "how much memory holds the model's experts; the rest are read from the SSD, or computed by the processor. Empty: MoMoE " +
                           "chooses at each start, on a Mac by the memory free then" + (was ? " (" + was + " last time)" : "") +
                           ". Larger is faster, until other programs need the memory" });
    return r;
}

/* the setup options for this model on GPU gpu (momoe options): [{flag, label, type, choices, default,
   applies, why, applies_if, ...}] with an estimate */
function options(file, gpu) {
    var n = byName(file), d = n && n.f.drafting, noDrafter = !!(d && d.file && !beside(file, d.file));
    var key = fileKey(file) + "#" + (gpu || "") + (noDrafter ? "#nodrafter" : "");
    var hit = cacheGet("options", key, 3600000);
    if (hit) return withPool(file, hit);
    var a = ["options"].concat(n ? ["--family", n.f.id, "--model", n.z.id] : ["--gguf", file], "--json");
    if (gpu !== undefined && gpu !== null && gpu !== "") a.push("--gpu", String(gpu));
    var r = run(a);
    /* its drafter is a file of its own, which setup wants to find there */
    if (noDrafter) (r.options || []).forEach(function (o) {
        if (o.flag === "--draft") { o.applies = false; o.why = "its drafter, " + d.file + ", is not here"; }
    });
    if (r.schema && r.ok) cachePut("options", key, r);
    return withPool(file, r);
}

/* MoMoE's own catalog for this machine (momoe models): families, sizes, files */
function catalog() {
    var hit = cacheGet("models", "all", 6 * 3600000);
    if (hit) return hit;
    var r = run(["models", "--json"]);
    if (r.schema && r.ok !== false) cachePut("models", "all", r);
    return r;
}

/* ---- the server ---- */

var stCache = null, stAt = 0;
/* momoe status --json, cached briefly (the Models page and the chat ask often) */
function serverStatus(fresh) {
    if (!fresh && stCache && Date.now() - stAt < 1500) return stCache;
    stCache = available() ? run(["status", "--json"]) : { running: false, state: "stopped" };
    stAt = Date.now();
    return stCache;
}

/* how many requests the running server answers at once (its --parallel): what the engine really does, which may be
   fewer than asked (its GET /metrics has "live": {parallel, running, waiting, slots} only while it takes several) */
var slCache = null, slAt = 0;
function slots(s) {
    if (slCache && Date.now() - slAt < 1500) return slCache;
    var n = 1;
    try {
        var r = require("rampart-curl").fetch("http://127.0.0.1:" + s.port + "/metrics", { "max-time": 2, "connect-timeout": 1 });
        n = +((JSON.parse(r.text).live || {}).parallel) || 1;
    } catch (e) {}
    slAt = Date.now();
    return (slCache = n);
}

/* the config name for a model file: studio-<its name> */
function configName(file) {
    var b = String(file).split("/").pop().replace(/-\d{5}-of-\d{5}\.gguf$/i, "").replace(/\.gguf$/i, "");
    return "studio-" + b.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60);
}

/* the command line of process p, as shell() answers (Git Bash's ps has no -o; its /proc has it) */
function commandOf(p) {
    return shell(WINDOWS ? "tr '\\0' ' ' </proc/" + p + "/cmdline" : "ps -o command= -p " + p + " 2>/dev/null");
}

function jobPid() {
    var p = 0;
    try { p = parseInt(readFile(JOB + ".pid", true), 10); } catch (e) {}
    if (!(p > 1)) return 0;
    var r = commandOf(p);
    return r.exitStatus === 0 && /studio-momoe-job/.test(r.stdout) ? p : 0;
}

/* the flags setup gets for config c ({model, mmproj, draft: {file}, gpu, momoe: {flag: value}}, port):
   Studio's own (the files, the port, the GPU, in place, no questions), then the chosen options */
function setupArgs(c, port) {
    var n = byName(c.model), gpu = String(c.gpu || ""), o = c.momoe || {}, drafter = n && (n.f.drafting || {}).file;
    var a = ["setup"].concat(n ? ["--family", n.f.id, "--model", n.z.id, "--gguf-dir", n.dir] : ["--gguf", c.model]);
    a.push("--leave-model-folder", "--config-name", configName(c.model),
           "--yes", "--no-start", "--port", String(port), "--json", "--progress-file", JOB.replace(/-job$/, "-progress.jsonl"));
    if (gpu.indexOf(",") > 0) a.push("--gpus", gpu); else if (gpu !== "") a.push("--gpu", gpu);
    if (n)          /* a model by its name uses the files of the list: no --mmproj or --draft FILE with it */
        a.push("--draft", drafter && beside(c.model, drafter) && (c.draft || o["--draft"] === "on") ? "on" : "off");
    else {
        a.push("--mmproj", c.mmproj || "none");
        if (c.draft && c.draft.file) a.push("--draft", c.draft.file);
        else if (o["--draft"]) a.push("--draft", String(o["--draft"]));
        else a.push("--draft", "off");
    }
    for (var f in o) {
        if (f === "--draft" || f === "--mmproj") continue;
        var v = o[f];
        if (v === true) a.push(f);
        else if (v !== false && v !== null && v !== undefined && v !== "") a.push(f, String(v));
    }
    /* none given: MoMoE's own choice again (it keeps an earlier number otherwise) */
    if (a.indexOf("--pool-gib") < 0 && hasPool(c.model)) a.push("--pool-gib", "setup");
    return a;
}

/* run setup then start, in the background (llamaserver's launch).  -> {ok, pid} or {error} */
function start(c, port, launch) {
    if (!available()) return { error: why() };
    stopJob();
    ["-progress.jsonl", "-setup.json"].forEach(function (s) {
        var p = JOB.replace(/-job$/, s);
        if (stat(p)) rmFile(p);
    });
    var M = quote(exe()), name = configName(c.model);
    /* a running MoMoE server (another model, or this one with other settings) stops first: one at a time */
    var script = "export " + env() + "; cd " + quote(dir()) + "; " +
                 M + " stop >/dev/null 2>&1; echo '== MoMoE setup'; " +
                 M + " " + setupArgs(c, port).map(quote).join(" ") + " </dev/null > " + quote(JOB.replace(/-job$/, "-setup.json")) +
                 " || exit 1; echo '== MoMoE start'; " + M + " start " + quote(name) + " </dev/null";
    mkdir(DATA + "/llm");
    var p = launch(DATA + "/llm", ["sh", "-c", script, "studio-momoe-job"], JOB + ".log");
    if (!p) return { error: "could not start MoMoE" };
    writeFile(JOB + ".pid", String(p));
    stCache = null;
    return { ok: true, pid: p };
}

function stopJob() {
    var p = jobPid();
    if (p) {
        shell(WINDOWS ? "taskkill //T //F //PID $(cat /proc/" + p + "/winpid) >/dev/null 2>&1; kill " + p + " 2>/dev/null" :
                        "pkill -TERM -P " + p + " 2>/dev/null; kill " + p + " 2>/dev/null");
        for (var i = 0; i < 30 && jobPid(); i++) sleep(0.1);
    }
    if (stat(JOB + ".pid")) rmFile(JOB + ".pid");
}

/* stop the job, if one runs, and the server */
function stop() {
    stopJob();
    if (available() && serverStatus(true).running)
        shell(envPrefix() + quote(exe()) + " stop </dev/null >/dev/null 2>&1");   /* (it prints text, no JSON) */
    stCache = null;
    return { ok: true };
}

/* setup's last step, from the progress file: {step, name} or null */
function progress() {
    var last = null;
    try {
        readFile(JOB.replace(/-job$/, "-progress.jsonl"), true).split("\n").forEach(function (l) {
            if (!l) return;
            try { var j = JSON.parse(l); if (j.event === "step") last = { step: j.step, name: j.name }; else if (j.event === "bytes" && last) last.bytes = j; } catch (e) {}
        });
    } catch (e) {}
    return last;
}

function setupResult() {
    try { return JSON.parse(readFile(JOB.replace(/-job$/, "-setup.json"), true)); } catch (e) { return null; }
}

function logTail(n) {
    var t = "";
    try { t = readFile(JOB + ".log", true); } catch (e) {}
    var s = serverStatus();
    if (s && s.log) {
        try { t += "\n== MoMoE server log (" + s.log + ")\n" + readFile(s.log, true).split("\n").slice(-(n || 40)).join("\n"); } catch (e) {}
    }
    return t.split("\n").slice(-(n || 40)).join("\n");
}

/* the state of config c's server: {state: "stopped"|"loading"|"ready"|"failed", pids, phase, props, log} */
function status(c) {
    var out = { engine: "momoe", version: version(), available: available() };
    if (jobPid()) {
        out.state = "loading";
        out.job = true;
        var pr = progress();
        out.phase = pr ? "preparing (" + pr.step + " of 7: " + pr.name + ")" : "starting MoMoE";
        if (pr) out.progress = pr;
        var s0 = serverStatus();
        if (s0.running) out.phase = s0.state === "ready" ? "ready" : "loading the model";
        return out;
    }
    var s = serverStatus(), mine = s.running && s.config_name === configName(c.model);
    out.pids = mine && s.pids ? s.pids : {};
    if (mine) {
        out.pid = s.pid;
        out.state = s.ready ? "ready" : "loading";
        if (!s.ready) out.phase = s.state || "loading";
        out.props = { ctx: s.max_context, slots: s.ready ? slots(s) : 1, vision: !!s.images, model: s.model };
        out.vram = s.vram_by_process || [];
        return out;
    }
    out.state = c.running && !c.paused ? "failed" : "stopped";
    if (out.state === "failed") {
        var r = setupResult();
        if (r && r.ok === false) out.error = r.error + (r.hint ? " (" + r.hint + ")" : "");
        out.log = logTail(30);
    }
    return out;
}

/* ---- installing and updating it (the Models page; ./setup.sh --momoe does the same) ----
   data/momoe/install.json {action, started, finished, ok}, install.log, install.pid while it runs */
var INSTALL = DATA + "/momoe/install";

function installPid() {
    var p = 0;
    try { p = parseInt(readFile(INSTALL + ".pid", true), 10); } catch (e) {}
    if (!(p > 1)) return 0;
    var r = commandOf(p);
    return r.exitStatus === 0 && /studio-momoe-install/.test(r.stdout) ? p : 0;
}

/* {running, action, started, finished, ok, error} of the last install or update, or null */
function installState() {
    var j = null;
    try { j = JSON.parse(readFile(INSTALL + ".json", true)); } catch (e) { return null; }
    j.running = !!installPid();
    if (!j.running && !j.finished) {
        var code = null;
        try { code = parseInt(readFile(INSTALL + ".exit", true), 10); } catch (e) {}
        j.finished = Date.now();
        j.ok = code === 0;
        if (!j.ok) j.error = code === null ? "it stopped before finishing (see the log)" : "it ended with an error (see the log)";
        if (j.ok && !available()) { j.ok = false; j.error = why(); }
        mkdir(DATA + "/momoe");
        writeFile(INSTALL + ".json", JSON.stringify(j));
        stCache = null;
    }
    return j;
}

function installLog(n) {
    try { return readFile(INSTALL + ".log", true).split("\n").slice(-(n || 200)).join("\n"); } catch (e) { return ""; }
}

/* install MoMoE into dir() with its own installer, or update it with its own update.sh, in the
   background (llamaserver's launch).  -> {ok} or {error} */
function install(action, launch) {
    if (installPid()) return { error: "MoMoE is being installed or updated already" };
    var d = dir(), rel = !!stat(d + "/RELEASE.json");
    if (action === "update" && !rel) return { error: "there is no MoMoE release in " + d + " to update" };
    if (action === "install" && stat(d)) return rel ? { error: "MoMoE is installed already: update it instead" } :
                                                       { error: d + " exists and is not a MoMoE release (studio.conf MOMOE_DIR picks another folder)" };
    if (action !== "install" && action !== "update") return { error: "install or update" };
    if (action === "update" && shared()) return { error: d + " is not Rampart Studio's own copy: update it there, with its ./update.sh" };
    if (jobPid() || (installed() && serverStatus(true).running)) return { error: "MoMoE runs the chat model now: stop it first (it starts again afterwards with its Start button)" };
    var exports = "export " + env() + "; ", script;
    if (WINDOWS)
        script = exports + "bash " + quote(ROOT + "/web_server/lib/studio-momoe-windows.sh") + " " + action + " " + quote(d);
    else if (action === "update")
        script = exports + "cd " + quote(d) + " && ./update.sh </dev/null";
    else
        script = exports + "t=$(mktemp) && curl -fsSL -o \"$t\" https://rampart.dev/install-momoe.sh && MOMOE_DIR=" + quote(d) +
                 " MOMOE_NO_SETUP=1 sh \"$t\"; r=$?; rm -f \"$t\"; [ $r = 0 ] && cd " + quote(d) + " && ./momoe setup --check </dev/null";
    script = "( " + script + " ); echo $? > " + quote(INSTALL + ".exit");
    mkdir(DATA + "/momoe");
    if (stat(INSTALL + ".exit")) rmFile(INSTALL + ".exit");
    writeFile(INSTALL + ".json", JSON.stringify({ action: action, started: Date.now() }));
    var p = launch(DATA + "/momoe", ["sh", "-c", script, "studio-momoe-install"], INSTALL + ".log");
    if (!p) return { error: "could not start the " + action };
    writeFile(INSTALL + ".pid", String(p));
    return { ok: true };
}

/* when a model leaves the store: its MoMoE config and what setup prepared for it, never the model's files */
function remove(file) {
    if (!available()) return { ok: true };
    var name = configName(file);
    if (!stat(dir() + "/config/" + name + ".json")) return { ok: true };
    return run(["remove", name, "--yes", "--json"]);
}

module.exports = { dir: dir, available: available, installed: installed, why: why, version: version, shared: shared, found: found, inspect: inspect, options: options, catalog: catalog, sha256: sha256,
                   serverStatus: serverStatus, configName: configName, start: start, stop: stop, status: status,
                   logTail: logTail, remove: remove, jobPid: jobPid, install: install, installState: installState, installLog: installLog,
                   _test: { setupArgs: setupArgs, byName: byName } };
