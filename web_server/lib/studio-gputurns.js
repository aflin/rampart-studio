/* Rampart Studio: the chat model and the image engine taking turns on one GPU ("memory serving"), for a
   single GPU or a Mac without room for both.  An image is made by parking the chat model (it stops, still
   set to run: lib/studio-llamaserver.js park()) and letting the engine load its model; the chat model comes
   back only when it is needed (a chat message, a caption), after the engine has finished what it was
   given and unloaded.  Prompts are then enhanced by the chat model itself, never pup (a third model).

   studio.conf (the Models page sets them):
     GPU_TURNS=auto|on|off        auto: when the chat model and the engine share one GPU of at most
                                  GPU_TURNS_NVIDIA_GB GiB (default 24), or a machine whose memory is
                                  unified (a Mac) of at most GPU_TURNS_MAC_GB GiB (default 32)
   Only a chat model Rampart Studio runs (the Models page) takes turns; outside servers use no GPU here.

   Who uses what, across the web server's threads and the background jobs: data/turns/chat/<key> while
   a chat answer (or a caption) is being written with the chat model, data/turns/image/<job> while an
   image waits for its turn (image-turn.js).  Each holds when it was written; old ones (a crash) count
   for nothing, so a long answer writes its own again as it goes (chatAlive()).

   Neither takes the GPU from the other in the moment between looking and acting: the image marks the chat model
   parked and then looks for answers being written (toImage()), an answer marks itself and then looks whether the
   chat model is parked (chatTurn() in wsapps/llmchat.js, caption-job.js). */

rampart.globalize(rampart.utils);

var lib = process.scriptPath + "/lib/";
var llama = require(lib + "studio-llamaserver.js");

var CHAT_STALE = 15 * 60000, IMAGE_STALE = 60 * 60000, START_LOCK_STALE = 120000;
var DIR = serverConf.dataRoot + "/turns";
var GB = 1073741824;     /* GiB: as nvidia-smi and free count, and the Models page shows */

function images() { return require(lib + "studio-images.js"); }

function settings() {
    var m = String(llama.confValue("GPU_TURNS") || "auto");
    return { mode: /^(auto|on|off)$/.test(m) ? m : "auto",
             nvidiaGB: +llama.confValue("GPU_TURNS_NVIDIA_GB") || 24, macGB: +llama.confValue("GPU_TURNS_MAC_GB") || 32 };
}

/* the machine's memory: {kind: "discrete"|"unified"|"cpu", gpus: {index: bytes}, ram} (read once: it does not change) */
var machine = null;
function hardware() {
    if (machine) return machine;
    var m = llama.memory(), gpus = {};
    m.gpu.forEach(function (g, i) {
        var n = (/(\d+)$/.exec(String(g.id)) || [])[1];
        gpus[n !== undefined ? n : String(i)] = g.total;
    });
    return (machine = { kind: m.kind, gpus: gpus, ram: m.ram.total });
}

/* does the chat model Rampart Studio runs share a GPU with the image engine, and how big is it: {shared, gb, kind} */
function sharing() {
    var c = llama.config();
    if (!c || !c.running || !images().available()) return { shared: false, why: !c || !c.running ? "no chat model set to run" : "no image engine" };
    var hw = hardware();
    if (hw.kind === "unified") return { shared: true, gb: hw.ram / GB, kind: "unified" };
    if (hw.kind !== "discrete") return { shared: false, why: "no GPU" };
    var g = llama.gpus(), first = Object.keys(hw.gpus).sort()[0] || "0";
    var image = g.image || String(process.env.RIS_ENGINE_GPU || "") || first, chat = (g.chat || first).split(",");
    if (chat.indexOf(image) < 0) return { shared: false, why: "the chat model and the image engine have GPUs of their own" };
    return { shared: true, gb: (hw.gpus[image] || 0) / GB, kind: "discrete", gpu: image };
}

/* {mode, active, why, shared, gb, kind, limit, nvidiaGB, macGB}: for the Models page, and active() */
function info() {
    var s = settings(), sh = sharing(), out = { mode: s.mode, nvidiaGB: s.nvidiaGB, macGB: s.macGB, shared: sh.shared,
                                                gb: sh.gb ? Math.round(sh.gb * 10) / 10 : null, kind: sh.kind || null };
    out.limit = sh.kind === "unified" ? s.macGB : s.nvidiaGB;
    if (s.mode === "off") { out.active = false; out.why = "turned off"; }
    else if (!sh.shared) { out.active = false; out.why = sh.why; }
    else if (s.mode === "on") { out.active = true; out.why = "turned on"; }
    else { out.active = sh.gb <= out.limit + 0.5; out.why = out.active ? "one GPU of " + out.gb + " GiB (at most " + out.limit + ")" :
                                                                   "one GPU of " + out.gb + " GiB (more than " + out.limit + ")"; }
    return out;
}

var cache = { t: 0, v: false };
function active() {
    if (Date.now() - cache.t < 3000) return cache.v;
    cache = { t: Date.now(), v: info().active };
    return cache.v;
}

/* ---- who is using the GPU ---- */

function marks(kind) {
    var d = DIR + "/" + kind, out = [];
    try { readDir(d).forEach(function (n) {
        var t = 0;
        try { t = +readFile(d + "/" + n, true) || 0; } catch (e) {}
        out.push({ name: n, t: t, file: d + "/" + n });
    }); } catch (e) {}
    return out;
}
function mark(kind, name) {
    if (!/^[A-Za-z0-9_.:@-]{1,200}$/.test(String(name))) name = String(name).replace(/[^A-Za-z0-9_.:@-]/g, "_").slice(0, 200);
    mkdir(DIR + "/" + kind);
    writeFile(DIR + "/" + kind + "/" + name, String(Date.now()));
}
function unmark(kind, name) {
    name = String(name).replace(/[^A-Za-z0-9_.:@-]/g, "_").slice(0, 200);
    try { rmFile(DIR + "/" + kind + "/" + name); } catch (e) {}
}

/* a chat answer (or captions) being written with the chat model: key = user and turn */
function turnKey(user, id) { return "c_" + String(user) + "_" + String(id); }
var marked = {};        /* the marks this process holds: key -> when written */
function chatBegin(key) { marked[key] = Date.now(); mark("chat", key); }
function chatEnd(key) { delete marked[key]; unmark("chat", key); }
/* still being written (called with every message to the page): its mark made new, at most once a minute.  Not one let go
   of meanwhile (an answer waiting for the image it asked for: lib/studio-imagetools.js) */
function chatAlive(key) {
    var now = Date.now();
    if (!marked[key] || now - marked[key] < 60000) return;
    marked[key] = now;
    mark("chat", key);
}
function chatBusy() {
    var now = Date.now();
    return marks("chat").some(function (m) { return now - m.t < CHAT_STALE; });
}

/* an image waiting for its turn (image-turn.js) */
function imageWaiting(id) { mark("image", id); }
function imageDone(id) { unmark("image", id); }

/* is the engine busy, or an image waiting to reach it */
function imageBusy() {
    var now = Date.now();
    if (marks("image").some(function (m) { return now - m.t < IMAGE_STALE; })) return true;
    var i = images().engineInfo();
    return !i.error && (i.active + i.queued) > 0;
}

function parked() {
    var c = llama.config();
    return !!(c && c.running && c.parked);
}

/* is the chat model on the GPU (running or loading) */
function chatOnGpu() {
    var st = llama.status();
    return !!st.running || st.state === "loading" || st.state === "ready";
}

/* ---- the turns ---- */

/* the image engine's turn: park the chat model (when turns are active) -> false when an answer is being written
   with it after all (try again later), else true */
function toImage() {
    if (!active() || !chatOnGpu()) return true;
    llama.setParked(true);
    if (chatBusy()) { llama.setParked(false); return false; }
    llama.park();
    return true;
}

/* no longer taking turns (the Models page changed how, or the engine's GPU) with the chat model parked: start it again */
function unpark() {
    if (info().active || !parked()) return;
    var r = llama.start(llama.config());
    return r.error;
}

/* the chat model's turn: done(error) once it is ready; progress(text) while waiting.  It waits for the
   engine to finish what it has, has it unload, then starts the chat model with its saved settings.  Two at
   once: one starts it (a lock), the other waits for it. */
function toChat(done, progress) {
    var t0 = Date.now(), said = "", unloadAsked = 0, started = false;
    progress = progress || function () {};
    function say(t) { if (t !== said) { said = t; progress(t); } }
    function again(ms) { setTimeout(step, ms || 1000); }
    function step() {
        var st = llama.status();
        if (!parked()) {
            if (st.state === "ready") return done(null);
            if (st.state === "loading" || st.running) {
                say("Loading the chat model…");
                if (Date.now() - t0 > 15 * 60000) return done("the chat model took too long to load");
                return again(1500);
            }
            if (started && st.state === "failed") return done("the chat model did not start (see the Models page)");
            return done(st.state === "failed" ? "the chat model failed (see the Models page)" : "the chat model is not running");
        }
        /* parked, but not taking turns any more: nothing to wait for */
        var sharing = active();
        if (sharing && imageBusy()) {
            say("Waiting for images to finish (they are using the GPU)…");
            if (Date.now() - t0 > 30 * 60000) return done("images kept the GPU too long");
            return again(1500);
        }
        var i = sharing ? images().engineInfo() : { error: "not asked" };
        if (!i.error && (i.current || i.loading || i.unloading)) {
            if (!i.unloading && Date.now() - unloadAsked > 10000) {
                unloadAsked = Date.now();
                require("rampart-curl").fetch(images().ENGINE + "/unload", { postJSON: {}, maxTime: 10 });
            }
            say("Unloading the image model…");
            if (Date.now() - t0 > 30 * 60000) return done("the image model did not unload");
            return again(1000);
        }
        /* start it: one caller at a time (mkdir is atomic); the others see it loading */
        var lock = DIR + "/starting";
        try { var ls = stat(lock); if (ls && Date.now() - ls.mtime.getTime() > START_LOCK_STALE) shell("rmdir " + lock + " 2>/dev/null"); } catch (e) {}
        mkdir(DIR);
        if (shell("mkdir " + lock + " 2>/dev/null").exitStatus !== 0) { say("Loading the chat model…"); return again(1500); }
        try {
            say("Loading the chat model (images were using the GPU)…");
            var r = llama.start(llama.config());
            started = true;
            if (r.error) return done("the chat model did not start: " + r.error);
        } finally { shell("rmdir " + lock + " 2>/dev/null"); }
        again(2000);
    }
    step();
}

module.exports = { settings: settings, info: info, active: active, parked: parked, chatOnGpu: chatOnGpu, toImage: toImage, unpark: unpark,
                   toChat: toChat, turnKey: turnKey, chatBegin: chatBegin, chatEnd: chatEnd, chatAlive: chatAlive, chatBusy: chatBusy,
                   imageWaiting: imageWaiting, imageDone: imageDone, imageBusy: imageBusy, DIR: DIR };
