/* The models Rampart Studio runs itself with rampart's llama-server (from rampart-langtools:
   <installPath>/modules/llamacpp/llama-server), started and stopped by Rampart Studio:

     the chat model   one at a time, on 127.0.0.1:LLM_PORT (studio.conf; default 8190), in data/llm/.
                      Only administrators choose what it runs (the Models page, apps/models.js);
                      everyone may chat with it (the chat lists it while it is set to run).
     pup              FLUX 3 Image Klein's prompt upsampler, which writes the Images page's captions
                      when studio.conf PROMPT_ENHANCER=pup (lib/studio-captions.js), on
                      127.0.0.1:PUP_PORT (default LLM_PORT + 1), in data/llm/pup/.  This module's
                      exports are the chat model's; .pup has the same functions for pup.

   State, in each one's folder:
     config.json   the model and its settings ({name, model, mmproj, draft: {file, kind}, ctx,
                   parallel, ngl, cpuMoe, kv, gpu, extra}) and whether it should run ("running"):
                   studio.sh starts it again with Rampart Studio, and stops it with Rampart Studio
                   (keeping that).  gpu: the GPU(s) it runs on, as nvidia-smi numbers them ("" =
                   those the web server has, studio.conf ENHANCER_GPU)
     llama.pid     the server's process
     llama.log     its output (the last start's)

   The chat model can instead run on MoMoE (config engine: "momoe"; lib/studio-momoe.js), on the same
   port, for large mixture-of-experts models on a small card: the same functions here (start, stop,
   status, where, pid) then drive it, so the chat and studio.sh do not need to know which runs.

   Outside servers (those administrators add in the chat's settings) are not managed here. */

rampart.globalize(rampart.utils);
var curl = require("rampart-curl");

var DIR = serverConf.dataRoot + "/llm";
var PORT = parseInt(process.env.RIS_LLM_PORT, 10) || 8190;
var PUP_PORT = parseInt(process.env.RIS_PUP_PORT, 10) || PORT + 1;
var CTX_DEFAULT = 32768;

var WINDOWS = /^win/i.test(process.platform || "") || /MINGW|MSYS/i.test(shell("uname -s").stdout);

function binary() {
    var b = process.installPath + "/modules/llamacpp/llama-server" + (WINDOWS ? ".exe" : "");
    return stat(b) ? b : null;
}

/* is process p a llama-server?  (Git Bash's ps on Windows has no -o: its COMMAND column instead) */
function isLlama(p) {
    var r = shell(WINDOWS ? "ps -p " + p + " 2>/dev/null" : "ps -o command= -p " + p + " 2>/dev/null");
    return r.exitStatus === 0 && /llama-server/.test(r.stdout);
}

function available() {
    return !!binary();
}

function quote(s) {
    return "'" + String(s).replace(/'/g, "'\\''") + "'";
}

/* run argv in the background, in dir, its output to dir/log: every other file the server has
   open (its listening sockets, its pipes) closed first, so it holds none of them, and the
   program in place of that shell, so the pid returned is its own; nothing is left holding
   shell()'s pipe, so this returns at once.  -> pid, or 0 */
function launch(dir, argv, log) {
    var inner = "exec 0</dev/null >" + quote(log) + " 2>&1; for f in /dev/fd/*; do n=${f##*/}; " +
                "case $n in 0|1|2) ;; *) eval \"exec $n>&-\" 2>/dev/null ;; esac; done; exec " +
                argv.map(quote).join(" ");
    var r = shell("cd " + quote(dir) + " && { ( " + inner + " ) & echo $!; }");
    var p = parseInt(r.stdout, 10);
    return p > 1 ? p : 0;
}

/* a GPU sharing the CPU's memory (GB10): free some of the page cache first, or CUDA may not start
   (lib/studio-reclaim.py; nothing is done on other GPUs) */
var unifiedGpu = null;
function reclaim() {
    if (WINDOWS) return;
    if (unifiedGpu === null) unifiedGpu = /N\/A/.test(shell("nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null").stdout);
    if (!unifiedGpu) return;
    var py = process.installPath + "/bin/python3r";
    if (stat(py)) shell(quote(py) + " " + quote(process.scriptPath + "/lib/studio-reclaim.py") + " 8");
}

/* the functions of one managed llama-server, in folder dir, on defaultPort unless its extra options
   say otherwise; other(): the other one's {port}, so that two do not take the same port */
function make(DIR, defaultPort, other, canMomoe) {
    var momoe = canMomoe ? require(process.scriptPath + "/lib/studio-momoe.js") : null;
    function isMomoe(c) { return !!(momoe && c && c.engine === "momoe"); }

    function config() {
        try { return JSON.parse(readFile(DIR + "/config.json", true)); } catch (e) { return null; }
    }

    function saveConfig(c) {
        mkdir(DIR);
        writeFile(DIR + "/config.json.tmp", JSON.stringify(c, null, 2));
        rename(DIR + "/config.json.tmp", DIR + "/config.json");
    }

    /* the running server's pid, or 0 (a pid file left by a server that is gone, or whose pid now
       belongs to something else, does not count) */
    function pid() {
        var c0 = config();
        if (isMomoe(c0)) {
            var ms = momoe.serverStatus();
            return ms.running && ms.config_name === momoe.configName(c0.model) ? ms.pid : 0;
        }
        var p = 0;
        try { p = parseInt(readFile(DIR + "/llama.pid", true), 10); } catch (e) {}
        if (!(p > 1)) return 0;
        return isLlama(p) ? p : 0;
    }

    /* c: {model, ctx (per chat; 0 = the model's own), parallel, ngl ("all", "auto" or a number of
       layers on the GPU), cpuMoe ("none", "all" or the first N layers' expert weights in RAM), kv
       (the KV cache's type: f16, q8_0, q4_0), mmproj, draft, extra}.  -c is the KV pool of all the
       chats (llama-server divides it among them), so ctx x parallel: each gets the full context. */
    /* the extra options, less --host, --port and --api-key (either "--port 9000" or "--port=9000"):
       those replace Studio's own, and Studio has to know them to reach the server.
       -> {host, port, key, rest: [the other options], error} */
    function net(c) {
        var out = { host: "127.0.0.1", port: defaultPort, key: null, rest: [] };
        var w = String((c && c.extra) || "").split(/\s+/).filter(function (x) { return x; });
        for (var i = 0; i < w.length; i++) {
            var m = /^(--host|--port|--api-key)(?:=(.*))?$/.exec(w[i]);
            if (!m) { out.rest.push(w[i]); continue; }
            var v = m[2] !== undefined ? m[2] : w[++i];
            if (v === undefined || v === "") { out.error = m[1] + " needs a value"; continue; }
            if (m[1] === "--port") {
                var n = parseInt(v, 10);
                if (!/^\d+$/.test(v) || n < 1 || n > 65535) out.error = "--port: a number from 1 to 65535";
                else out.port = n;
            } else if (m[1] === "--host") out.host = v;
            else out.key = v;
        }
        return out;
    }

    /* where Studio itself reaches it: a server on every interface (0.0.0.0, ::) is reached on loopback */
    function connectHost(n) {
        return n.host === "0.0.0.0" || n.host === "::" || n.host === "[::]" ? "127.0.0.1" :
               n.host.indexOf(":") >= 0 && n.host.charAt(0) !== "[" ? "[" + n.host + "]" : n.host;
    }

    function args(c) {
        var par = c.parallel || 1, ctx = c.ctx === 0 ? 0 : (c.ctx || CTX_DEFAULT), n = net(c);
        var ngl = c.ngl === "auto" ? "auto" : (c.ngl === undefined || c.ngl === null || c.ngl === "all") ? "999" : String(c.ngl);
        var a = ["-m", c.model, "--host", n.host, "--port", String(n.port),
                 "-c", String(ctx * par), "-np", String(par),
                 "-ngl", ngl, "-fa", "on", "--jinja", "--alias", c.name || "local"];
        if (c.gpu) a.unshift("env", "CUDA_VISIBLE_DEVICES=" + c.gpu, binary());   /* its own GPU(s) */
        else a.unshift(binary());
        if (c.cpuMoe === "all") a.push("--cpu-moe");
        else if (c.cpuMoe && c.cpuMoe !== "none") a.push("--n-cpu-moe", String(c.cpuMoe));
        if (c.kv && c.kv !== "f16") a.push("-ctk", c.kv, "-ctv", c.kv);
        if (c.mmproj) a.push("--mmproj", c.mmproj);
        if (c.draft && c.draft.file)
            a.push("-md", c.draft.file, "--spec-type", "draft-" + c.draft.kind, "-ngld", "999");
        if (n.key) a.push("--api-key", n.key);
        n.rest.forEach(function (x) { a.push(x); });
        return a;
    }

    /* start it with config c (saved, as running), stopping what runs now.  -> {ok} or {error} */
    function start(c) {
        if (isMomoe(c)) return startMomoe(c);
        var bin = binary();
        if (!bin) return { error: "rampart's llama-server is not installed (rampart-langtools)" };
        if (!c || !c.model || !stat(c.model)) return { error: "no such model file: " + (c && c.model) };
        if (c.mmproj && !stat(c.mmproj)) return { error: "no such projector file: " + c.mmproj };
        if (c.draft && c.draft.file && !stat(c.draft.file)) return { error: "no such draft file: " + c.draft.file };
        if (c.draft && !/^[a-z0-9]+$/.test(c.draft.kind || "")) return { error: "unknown draft kind" };
        var n = net(c);
        if (n.error) return { error: "extra options: " + n.error };
        if (c.gpu !== undefined && c.gpu !== "" && !/^\d+(,\d+)*$/.test(String(c.gpu))) return { error: "gpu: GPU numbers, like 0 or 0,1" };
        var taken = [parseInt(process.env.RIS_ENGINE_PORT, 10), parseInt(process.env.RIS_WEB_PORT, 10), other().port];
        if (taken.indexOf(n.port) >= 0) return { error: "--port " + n.port + " is Rampart Studio's own" };
        stop({ keep: true });
        reclaim();
        mkdir(DIR);
        c.running = true;
        c.started = Date.now();
        delete c.paused;
        delete c.parked;
        saveConfig(c);
        var p = launch(DIR, args(c), "llama.log");
        if (!p) return { error: "could not start llama-server" };
        writeFile(DIR + "/llama.pid", String(p));
        return { ok: true, pid: p };
    }

    /* the same with MoMoE: setup (quick once the model is prepared) then start, in the background */
    function startMomoe(c) {
        if (!momoe.available()) return { error: momoe.why() };
        if (!c.model || !stat(c.model)) return { error: "no such model file: " + c.model };
        if (c.mmproj && !stat(c.mmproj)) return { error: "no such projector file: " + c.mmproj };
        if (c.draft && c.draft.file && !stat(c.draft.file)) return { error: "no such draft file: " + c.draft.file };
        if (c.gpu !== undefined && c.gpu !== "" && !/^\d+(,\d+)*$/.test(String(c.gpu))) return { error: "gpu: GPU numbers, like 0 or 0,1" };
        var taken = [parseInt(process.env.RIS_ENGINE_PORT, 10), parseInt(process.env.RIS_WEB_PORT, 10), other().port];
        if (taken.indexOf(defaultPort) >= 0) return { error: "port " + defaultPort + " is Rampart Studio's own" };
        stop({ keep: true });
        reclaim();
        mkdir(DIR);
        c.extra = "";                          /* MoMoE's options are c.momoe; it listens on 127.0.0.1:LLM_PORT */
        c.running = true;
        c.started = Date.now();
        delete c.paused;
        delete c.parked;
        saveConfig(c);
        return momoe.start(c, defaultPort, launch);
    }

    /* stop it; opts.keep: leave config.running as it is (studio.sh stop: it starts again with Studio) */
    function stop(opts) {
        if (momoe && momoe.available() && (isMomoe(config()) || momoe.jobPid() || momoe.serverStatus().running)) momoe.stop();
        var c1 = config();
        var p = isMomoe(c1) ? 0 : pid();
        if (p) {
            shell("kill " + p + " 2>/dev/null");
            for (var i = 0; i < 50 && pid(); i++) sleep(0.1);
            if (pid()) shell("kill -9 " + p + " 2>/dev/null");
        }
        if (stat(DIR + "/llama.pid")) rmFile(DIR + "/llama.pid");
        var c = config();
        if (opts && opts.keep && isMomoe(c) && c.running) p = 1;      /* (was running: paused below) */
        if (!(opts && opts.keep)) {
            if (c && c.running) { c.running = false; saveConfig(c); }
        } else if (c && c.running && p) {
            c.paused = true;                    /* stopped with Rampart Studio: not a failure */
            saveConfig(c);
        }
        return { ok: true };
    }

    /* stop it for the image engine (lib/studio-gputurns.js: the two take turns on one GPU): it stays set to run
       ("parked"), and starts again when the chat needs it */
    function park() {
        setParked(true);           /* before it stops, which takes a while: a question asked meanwhile waits for it */
        stop({ keep: true });
        setParked(true);           /* (stop() marks it paused) */
        return { ok: true };
    }
    function setParked(on) {
        var c = config();
        if (!c || !c.running) return;
        if (on) { c.parked = true; delete c.paused; } else delete c.parked;
        saveConfig(c);
    }

    /* studio.sh start: run it again if it was running when Rampart Studio stopped */
    function autostart() {
        var c = config();
        if (!c || !c.running || pid()) return { ok: true, skipped: true };
        return start(c);
    }

    function logTail(n) {
        if (isMomoe(config())) return momoe.logTail(n);
        try {
            var l = readFile(DIR + "/llama.log", true).split("\n");
            return l.slice(-(n || 40)).join("\n");
        } catch (e) { return ""; }
    }

    /* the address Studio reaches the running (or configured) server at, and its key */
    function where() {
        var n = net(config());
        return { host: connectHost(n), port: n.port, key: n.key, listen: n.host };
    }

    function get(path, timeout) {
        var w = where(), o = { "max-time": timeout || 2, "connect-timeout": 1 };
        if (w.key) o.headers = ["Authorization: Bearer " + w.key];
        try {
            var r = curl.fetch("http://" + w.host + ":" + w.port + path, o);
            return r;
        } catch (e) { return null; }
    }

    /* {available, port, running (process), state: "stopped"|"loading"|"ready"|"failed", config,
        props (when ready: ctx, slots, vision...), log (when failed)} */
    function status() {
        var c = config(), w = where();
        if (isMomoe(c)) {
            var ms = momoe.status(c);
            var mo = { available: available() || momoe.available(), port: w.port, host: w.listen, keyed: false, defaultPort: defaultPort,
                       pid: ms.pid || 0, config: c, running: !!(ms.pid || ms.job), state: ms.state, engine: "momoe",
                       momoe: { version: ms.version, phase: ms.phase || null, progress: ms.progress || null, error: ms.error || null } };
            if (ms.props) mo.props = ms.props;
            if (ms.state === "failed" && c.paused) { mo.state = "stopped"; mo.paused = true; }
            if (ms.state === "failed" && c.parked) { mo.state = "stopped"; mo.parked = true; }
            if (mo.state === "failed") mo.log = ms.log;
            return mo;
        }
        var p = pid();
        var out = { available: available(), port: w.port, host: w.listen, keyed: !!w.key, defaultPort: defaultPort,
                    pid: p, config: c, running: !!p };
        if (!p) {
            out.state = c && c.running && !c.paused && !c.parked ? "failed" : "stopped";
            if (c && c.running && c.paused) out.paused = true;     /* starts again with Rampart Studio */
            if (c && c.running && c.parked) out.parked = true;     /* stopped for the image engine; starts again when needed */
            if (out.state === "failed") out.log = logTail(30);
            return out;
        }
        var h = get("/health");
        if (!h || h.status === 503 || !h.status) { out.state = "loading"; return out; }
        if (h.status !== 200) { out.state = "loading"; return out; }
        out.state = "ready";
        var pr = get("/props");
        try {
            var j = JSON.parse(pr.text);
            out.props = { ctx: j.default_generation_settings && j.default_generation_settings.n_ctx,
                          slots: j.total_slots, vision: !!(j.modalities && j.modalities.vision),
                          model: j.model_alias || j.model_path };
        } catch (e) {}
        return out;
    }

    /* the processes holding its memory (MoMoE: its server and its engine) */
    function memPids() {
        var c = config();
        if (isMomoe(c)) {
            var ms = momoe.serverStatus();
            if (!(ms.running && ms.config_name === momoe.configName(c.model)) || !ms.pids) return [];
            return Object.keys(ms.pids).map(function (k) { return ms.pids[k]; }).filter(function (x) { return x > 1; });
        }
        var p = pid();
        return p ? [p] : [];
    }

    return { config: config, saveConfig: saveConfig, start: start, stop: stop, park: park, setParked: setParked, autostart: autostart,
             status: status, logTail: logTail, where: where, pid: pid, memPids: memPids, DIR: DIR, PORT: defaultPort };
}

var chat = make(DIR, PORT, function () { return pup.where(); }, true);
var pup = make(DIR + "/pup", PUP_PORT, function () { return chat.where(); });
var config = chat.config, start = chat.start, stop = chat.stop, autostart = chat.autostart, status = chat.status,
    logTail = chat.logTail, where = chat.where, pid = chat.pid;

/* the GPU/memory devices of this machine, all of them (the web server itself may have only some,
   studio.conf ENHANCER_GPU): [{id, name, total, free}] (MiB); NVIDIA's CUDA<n> is GPU n as
   nvidia-smi numbers them (studio.sh: CUDA_DEVICE_ORDER=PCI_BUS_ID, so llama.cpp agrees); cached a
   little */
var devCache = null, devAt = 0;
function devices() {
    if (devCache && Date.now() - devAt < 15000) return devCache;
    var out = [], ramMiB = 0;
    /* NVIDIA: nvidia-smi, which needs no CUDA context (a nearly full GPU cannot even be queried
       through CUDA, and listing through llama-server opened a context on every GPU), and numbers
       the GPUs as studio.conf and the Models page do.  Memory "N/A": the GPU uses the system's (GB10) */
    var smi = shell("nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null");
    if (smi.exitStatus === 0 && /\S/.test(smi.stdout)) {
        try { ramMiB = (parseInt((/MemTotal:\s+(\d+)/.exec(shell("cat /proc/meminfo").stdout) || [])[1], 10) || 0) / 1024; } catch (e) {}
        smi.stdout.split("\n").forEach(function (l) {
            var m = /^\s*(\d+),\s*([^,]+),\s*([^,]+),\s*(\S+)/.exec(l);
            if (!m) return;
            var tot = /^\d+$/.test(m[3].trim()) ? +m[3] : Math.round(ramMiB), free = /^\d+$/.test(m[4]) ? +m[4] : 0;
            out.push({ id: "CUDA" + m[1], name: m[2].trim(), total: tot, free: free });
        });
    }
    /* others (Apple's Metal, AMD, Vulkan): as llama-server sees them, with every GPU visible */
    var bin = binary();
    if (!out.length && bin) {
        var r = shell("env -u CUDA_VISIBLE_DEVICES " + quote(bin) + " --list-devices 2>&1");
        r.stdout.split("\n").forEach(function (l) {
            var m = /^\s*(\S+):\s+(.*?)\s+\((\d+) MiB, (\d+) MiB free\)/.exec(l);
            if (m && +m[3] > 0) out.push({ id: m[1], name: m[2], total: +m[3], free: +m[4] });
        });
        /* an empty answer is not "no GPU": listing needs the GPU runtime to start, which can fail
           while memory is short.  Then the last list (also kept on disk, for a reload) */
        if (!out.length) {
            if (!devCache) try { devCache = JSON.parse(readFile(DIR + "/devices.json", true)); } catch (e) {}
            if (devCache && devCache.length) { devAt = Date.now() - 10000; return devCache; }
            devAt = Date.now() - 10000;
            return out;
        }
    }
    devCache = out; devAt = Date.now();
    try { mkdir(DIR); writeFile(DIR + "/devices.json", JSON.stringify(out)); } catch (e) {}
    return out;
}

/* the machine's memory, for the Models page's estimate (it computes what fits):
   {kind: "unified" (the GPU uses the system's memory: Apple silicon, NVIDIA GB10/Grace, Jetson) |
          "discrete" (a graphics card's own memory) | "cpu" (no GPU), gpu: [{id, name, total}],
    ram: {total, available}, reserve (left for the system: unified Linux), engine: {gpu, ram}
    (Studio's image engine, which stays loaded), llm: {gpu, ram} (the chat model running now,
    whose memory a new one takes over)}, all in bytes */
var MiB = 1048576;

/* Windows (Git Bash): the GPU memory nvidia-smi cannot give per process there (WDDM: "[N/A]") and
   the memory Git Bash's ps does not show, from Windows' own counters, for Git Bash's process
   numbers pids: {pid: {gpu, ram}} (bytes) */
function windowsMem(pids) {
    var win = {}, out = {};
    pids.forEach(function (p) {
        if (!p) return;
        var r = shell("ps -p " + p + " 2>/dev/null").stdout.split("\n")[1] || "";
        var f = r.trim().split(/\s+/);
        if (f.length > 3 && /^\d+$/.test(f[3])) win[f[3]] = p;            /* PID PPID PGID WINPID ... */
        out[p] = { gpu: 0, ram: 0 };
    });
    var ids = Object.keys(win);
    if (!ids.length) return out;
    var ps = "$ErrorActionPreference='SilentlyContinue';" +
             "foreach ($s in (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples) {" +
             " if ($s.InstanceName -match 'pid_(\\d+)_') { 'g ' + $matches[1] + ' ' + [int64]$s.CookedValue } };" +
             "Get-Process -Id " + ids.join(",") + " | ForEach-Object { 'r ' + $_.Id + ' ' + $_.WorkingSet64 }";
    shell("powershell.exe -NoProfile -NonInteractive -Command " + quote(ps)).stdout.split("\n").forEach(function (l) {
        var m = /^([gr]) (\d+) (\d+)/.exec(l.trim()), p = m && win[m[2]];
        if (!p) return;
        if (m[1] === "g") out[p].gpu += +m[3]; else out[p].ram = +m[3];
    });
    return out;
}

function procMem(pid, gpuByPid, mac) {
    if (!pid) return { gpu: 0, ram: 0 };
    if (gpuByPid && gpuByPid.windows) return gpuByPid.windows[pid] || { gpu: 0, ram: 0 };
    var r = shell("ps -o rss= -p " + pid + " 2>/dev/null"), rss = (parseInt(r.stdout, 10) || 0) * 1024;
    /* Linux: the share of it that is file pages (a model file mapped in), which the file cache also counts */
    var file = 0;
    if (!mac) {
        var stx = shell("cat /proc/" + pid + "/status 2>/dev/null").stdout;
        ["RssFile", "RssShmem"].forEach(function (k) {
            var m0 = new RegExp(k + ":\\s+(\\d+)").exec(stx);
            if (m0) file += +m0[1] * 1024;
        });
    }
    if (mac) {
        /* resident memory misses Metal buffers (MLX's weights), and the physical footprint misses
           memory-mapped files (llama-server's weights, used by Metal in place): the larger of the two */
        var f = shell("footprint -p " + pid + " 2>/dev/null").stdout;
        var m = /phys_footprint:\s*([\d.]+)\s*(B|KB|MB|GB|TB)/.exec(f);
        var fp = m ? +m[1] * { B: 1, KB: 1024, MB: 1048576, GB: 1073741824, TB: 1099511627776 }[m[2]] : 0;
        return { gpu: 0, ram: Math.max(rss, fp), footprint: fp };
    }
    return { gpu: gpuByPid[pid] || 0, ram: rss, file: Math.min(file, rss) };
}
/* the bytes of a llama-server's model files (every part of a split model, its projector and draft):
   on a Mac it maps them and Metal wires them for the GPU, memory that neither ps nor footprint
   counts for the process (a 29 GB model showed as 4 GB), so the Models page adds them */
function modelFilesBytes(c) {
    if (!c || !c.model) return 0;
    var files = [c.model], sm = /-00001-of-(\d{5})\.gguf$/i.exec(c.model), n = 0;
    if (sm) for (var i = 2; i <= +sm[1]; i++) files.push(c.model.replace(/-00001-of-(\d{5})\.gguf$/i, "-" + ("0000" + i).slice(-5) + "-of-$1.gguf"));
    if (c.mmproj) files.push(c.mmproj);
    if (c.draft && c.draft.file) files.push(c.draft.file);
    files.forEach(function (f) { var s0 = stat(f); if (s0) n += s0.size; });
    return n;
}

/* swap in use: memory overcommitted, which slows everything -> {total, used} bytes */
function swapUse(mac) {
    if (mac) {
        var m = /total = ([\d.]+)M\s+used = ([\d.]+)M/.exec(shell("sysctl -n vm.swapusage 2>/dev/null").stdout);
        return m ? { total: +m[1] * MiB, used: +m[2] * MiB } : { total: 0, used: 0 };
    }
    var mi = shell("cat /proc/meminfo").stdout, kb = function (k) { return (parseInt((new RegExp(k + ":\\s+(\\d+)").exec(mi) || [])[1], 10) || 0) * 1024; };
    return { total: kb("SwapTotal"), used: Math.max(0, kb("SwapTotal") - kb("SwapFree")) };
}

function memory() {
    var mac = /darwin/i.test(shell("uname -s").stdout), out = { kind: "cpu", gpu: [], ram: { total: 0, available: 0 }, reserve: 0 };
    var devs = devices(), gpuByPid = {};
    if (mac) {
        out.ram.total = parseInt(shell("sysctl -n hw.memsize").stdout, 10) || 0;
        var vm = shell("vm_stat").stdout, page = parseInt((/page size of (\d+)/.exec(vm) || [])[1], 10) || 16384;
        var free = 0;
        ["Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"].forEach(function (k) {
            var m = new RegExp(k + ":\\s+(\\d+)").exec(vm); if (m) free += +m[1] * page; });
        out.ram.available = free;
        out.gpu = devs.filter(function (d) { return /^MTL/.test(d.id); }).map(function (d) { return { id: d.id, name: d.name, total: d.total * MiB }; });
        if (out.gpu.length) out.kind = "unified";
    } else {
        var mi = shell("cat /proc/meminfo").stdout;          /* (/proc files have no size: readFile reads none) */
        out.ram.total = (parseInt((/MemTotal:\s+(\d+)/.exec(mi) || [])[1], 10) || 0) * 1024;
        out.ram.available = (parseInt((/MemAvailable:\s+(\d+)/.exec(mi) || [])[1], 10) || 0) * 1024;
        /* for the RAM bar: memory nobody uses, and the file cache (model files read or mapped in: the
           system keeps them while there is room and gives the memory back when it is needed) */
        var kb = function (k) { return (parseInt((new RegExp(k + ":\\s+(\\d+)").exec(mi) || [])[1], 10) || 0) * 1024; };
        out.ram.free = kb("MemFree");
        out.ram.cached = Math.max(0, kb("Cached") + kb("Buffers") + kb("SReclaimable") - kb("Shmem"));
        out.gpu = devs.filter(function (d) { return /^(CUDA|ROCm|Vulkan|SYCL)/.test(d.id); })
                      .map(function (d) { return { id: d.id, name: d.name, total: d.total * MiB }; });
        if (out.gpu.length) {
            /* unified when the GPU reports no memory of its own (GB10), or as much as the system has */
            var smi = shell("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null").stdout;
            var na = /N\/A/.test(smi);
            out.kind = na || out.gpu[0].total >= 0.9 * out.ram.total ? "unified" : "discrete";
            shell("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null").stdout
                .split("\n").forEach(function (l) {
                    var m = /^\s*(\d+),\s*(\d+)/.exec(l);
                    if (m) gpuByPid[m[1]] = (gpuByPid[m[1]] || 0) + +m[2] * MiB;
                });
        }
        if (out.kind !== "discrete") out.reserve = Math.max(8 * 1073741824, out.ram.total * 0.1);
    }
    var enginePid = 0;
    try { enginePid = parseInt(readFile(process.scriptPath + "/../engine/engine.pid", true), 10) || 0; } catch (e) {}
    if (WINDOWS) gpuByPid = { windows: windowsMem([enginePid, chat.pid(), pup.pid()]) };
    out.engine = procMem(enginePid, gpuByPid, mac);
    out.llm = { gpu: 0, ram: 0, file: 0 };
    chat.memPids().forEach(function (p) { var x = procMem(p, gpuByPid, mac); out.llm.gpu += x.gpu; out.llm.ram += x.ram; out.llm.file += x.file || 0; });
    if (mac) {
        /* llama-server on a Mac: its footprint plus the model files Metal wired (see modelFilesBytes) */
        var cc = chat.config();
        if (cc && cc.engine !== "momoe" && chat.pid()) {
            var fx = procMem(chat.pid(), gpuByPid, mac);
            out.llm.ram = Math.max(out.llm.ram, (fx.footprint || 0) + modelFilesBytes(cc));
        }
    }
    out.pup = procMem(pup.pid(), gpuByPid, mac);
    if (mac && pup.pid()) out.pup.ram = Math.max(out.pup.ram, (out.pup.footprint || 0) + modelFilesBytes(pup.config()));
    out.swap = swapUse(mac);
    /* NVIDIA cards of their own: what each part uses on each GPU, and the rest (the desktop, other
       programs), for one memory bar per GPU */
    if (out.kind === "discrete") {
        var who = {}, bus = {};
        who[enginePid] = "image"; who[pup.pid()] = "pup";
        chat.memPids().forEach(function (p) { who[p] = "chat"; });
        shell("nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv,noheader,nounits 2>/dev/null").stdout
            .split("\n").forEach(function (l) {
                var m = /^\s*(\d+),\s*(\S+),\s*(\d+)/.exec(l);
                if (m) bus[m[2]] = { index: +m[1], used: +m[3] * MiB, parts: { chat: 0, pup: 0, image: 0 } };
            });
        shell("nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv,noheader,nounits 2>/dev/null").stdout
            .split("\n").forEach(function (l) {
                var m = /^\s*(\d+),\s*(\S+),\s*(\d+)/.exec(l);
                if (m && bus[m[2]] && who[m[1]] && m[1] !== "0") bus[m[2]].parts[who[m[1]]] += +m[3] * MiB;
            });
        if (WINDOWS) {
            /* no per-process GPU in nvidia-smi: each part's total, on the GPU it was given (or GPU 0) */
            var g = gpus(), first = function (x) { return String(x || "0").split(",")[0]; };
            for (var b0 in bus) {
                var u0 = bus[b0], idx = String(u0.index);
                if (first(g.image) === idx) u0.parts.image = out.engine.gpu;
                if (first(g.chat) === idx) u0.parts.chat = out.llm.gpu;
                if (first(g.pup) === idx) u0.parts.pup = out.pup.gpu;
            }
        }
        var byIndex = {};
        for (var b in bus) byIndex[bus[b].index] = bus[b];
        out.gpu.forEach(function (g) {
            var n = /^CUDA(\d+)$/.exec(g.id), u = n && byIndex[n[1]];
            g.index = n ? +n[1] : null;
            if (!u) return;
            g.parts = u.parts;
            g.other = Math.max(0, u.used - u.parts.chat - u.parts.pup - u.parts.image);
        });
    }
    return out;
}

/* the GPU(s) each part runs on, as nvidia-smi numbers them ("" = every GPU the process sees):
   {chat, pup, image, web} (image: studio.conf ENGINE_GPU; web: ENHANCER_GPU, where the chat model
   and pup go unless set otherwise) */
function gpus() {
    var web = String(process.env.RIS_ENHANCER_GPU || ""), cc = chat.config() || {}, pc = pup.config() || {};
    return { web: web, image: String(confValue("ENGINE_GPU") || ""), chat: String(cc.gpu || web), pup: String(pc.gpu || web) };
}

/* a setting from studio.conf (read each time: the Models page changes some) */
var CONF = process.scriptPath + "/../studio.conf";
function confValue(key) {
    try {
        var m = new RegExp("^" + key + "=([^ #\\n]*)", "m").exec(readFile(CONF, true));
        return m ? m[1].replace(/"/g, "") : null;
    } catch (e) { return null; }
}

/* set KEY=VALUE in studio.conf, keeping its comment, or add it (as setup.sh's conf_set) */
function confSet(key, value, comment) {
    var t = "";
    try { t = readFile(CONF, true); } catch (e) {}
    var re = new RegExp("^" + key + "=[^ #\\n]*", "m");
    if (re.test(t)) t = t.replace(re, key + "=" + value);
    else t += (t && !/\n$/.test(t) ? "\n" : "") + key + "=" + value + (comment ? "   # " + comment : "") + "\n";
    writeFile(CONF + ".tmp", t);
    shell("cat " + quote(CONF + ".tmp") + " > " + quote(CONF) + " && rm -f " + quote(CONF + ".tmp"));   /* keeps its mode */
}

/* the chat's model entry for it while it is set to run, else null */
function chatEntry(sysPrompt) {
    var c = config();
    if (!c || !c.running || !available()) return null;
    var w = where();
    return { label: c.name || "Local model", engine: "llamaCpp", server: w.host, port: w.port,
             apiKey: w.key || undefined, model: "", sysPrompt: sysPrompt, thinking: true, efforts: ["low", "medium", "xhigh"],
             params: { temperature: 0.6, max_tokens: 32768 }, studio: true };
}

module.exports = { memory: memory, launch: launch, available: available, binary: binary, config: config, start: start, stop: stop,
                   park: chat.park, setParked: chat.setParked,
                   autostart: autostart, status: status, devices: devices, chatEntry: chatEntry, where: where, pid: pid,
                   logTail: logTail, PORT: PORT, PUP_PORT: PUP_PORT, CTX_DEFAULT: CTX_DEFAULT, DIR: DIR,
                   pup: pup, gpus: gpus, confValue: confValue, confSet: confSet };
