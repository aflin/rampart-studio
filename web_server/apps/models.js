/* Rampart Studio: the Models page's API (html/models/), administrators only.  The chat model
   Rampart Studio runs with rampart's llama-server (lib/studio-llamaserver.js: one at a time),
   the models on disk, rampart's model catalog, Hugging Face search, and downloads
   (lib/studio-modelstore.js).

     GET  state.json                 the server, the devices, installed models, downloads
     GET  catalog.json               the catalog's chat models
     GET  search.json?q=             GGUF repositories on Hugging Face
     GET  repo.json?repo=org/name    one repository's quants, projectors and drafts
     GET  log.txt                    the end of llama-server's log
     POST download.json  {source, name, quant, mmproj, draft: {kind, quant}}
     POST cancel.json    {id}        POST clear.json {id}
     POST delete.json    {file}
     POST addfile.json   {path, name, mmproj, draft: {file, kind}}
     POST scan.json      {path}      add the usable models in a folder (and below) to the list
     POST forgetdir.json {path}      stop offering a scanned folder for rescanning
     POST start.json     {file, name, mmproj, draft: {file, kind}, ctx, parallel, extra, gpu}, or with
                                     engine: "momoe" {file, name, mmproj, draft, gpu, momoe: {flag: value}}
     GET  momoe.json?file=&gpu=&mmproj=&draft=   MoMoE on this model: whether it runs it (inspect, with
                                     the companions checked) and its options on that GPU
     GET  momoerun.json              which installed models MoMoE runs ({file: {runs, why_not, family}})
     GET  momoecatalog.json          MoMoE's own models for this machine (momoe models)
     POST momoeinstall.json {action: install|update|use}   install MoMoE into ./momoe, or update it, in the
                                     background; use: the one already on this machine
     GET  momoeinstall.txt           the install's or update's log
     POST forgetsettings.json {file} forget a model's saved start settings (the dialog's Reset to defaults)

   Each model's settings from its last successful start are kept in data/llm/settings.json
   ({file: {engine, name, ctx, parallel, mmproj, draft, ngl, cpuMoe, kv, extra, gpu, momoe, saved}}),
   given with state.json, so its Start dialog opens with them.
     POST stop.json
     POST enhancer.json  {mode: pup|chat|none, gpu}  who writes the Images page's captions
                                     (studio.conf PROMPT_ENHANCER): pup is loaded (on gpu), else unloaded
     GET  puplog.txt                 the end of pup's llama-server log
     POST pupdownload.json           download pup's model into weights/ (setup.sh fetches it only for pup)
     POST enginegpu.json {gpu}       the image engine's GPU (studio.conf ENGINE_GPU); it restarts
     POST loadimage.json {model}     the image engine loads (or switches to) that model
     GET  imagelog.txt               the end of the image engine's log
     POST unloadimage.json           the image engine unloads its model (to make room for a chat
                                     model); the next image loads it again                   */

rampart.globalize(rampart.utils);

var lib = process.scriptPath + "/lib/";
var llama = require(lib + "studio-llamaserver.js");
var store = require(lib + "studio-modelstore.js");
var images = require(lib + "studio-images.js");
var captions = require(lib + "studio-captions.js");
var turns = require(lib + "studio-gputurns.js");     /* GPU sharing: the chat model and the image model taking turns */
var momoe = require(lib + "studio-momoe.js");

function isAdmin(req) {
    return !!req.userAuth && req.userAuth.authLevel === 0;
}

function body(req) {
    var c = req.postData && req.postData.content;
    return c && typeof c === "object" ? c : {};
}

function fail(msg, status) {
    return { status: status || 400, json: { error: String(msg) } };
}

/* every endpoint: administrators only, POST for changes */
function admin(fn, post) {
    return function (req) {
        if (!isAdmin(req)) return fail("Administrators only.", 403);
        if (post && req.method !== "POST") return fail("POST only.", 405);
        try { return fn(req); } catch (e) { return fail(e.message || e); }
    };
}

/* ---- each model's settings from its last start ---- */
var SETTINGS = serverConf.dataRoot + "/llm/settings.json";
function savedSettings() {
    try { return JSON.parse(readFile(SETTINGS, true)); } catch (e) { return {}; }
}
function writeSettings(all) {
    mkdir(serverConf.dataRoot + "/llm");
    writeFile(SETTINGS + ".tmp", JSON.stringify(all, null, 1));
    rename(SETTINGS + ".tmp", SETTINGS);
}
/* after a start that worked: what it was started with (the running config, less its state) */
function rememberSettings() {
    var c = llama.config();
    if (!c || !c.model) return;
    var keep = {}, k;
    ["engine", "name", "ctx", "parallel", "mmproj", "draft", "ngl", "cpuMoe", "kv", "extra", "gpu", "momoe"].forEach(function (f) {
        if (c[f] !== undefined) keep[f] = c[f];
    });
    keep.saved = Date.now();
    var all = savedSettings();
    all[c.model] = keep;
    writeSettings(all);
}
function forgetSettings(file) {
    var all = savedSettings();
    if (all[file]) { delete all[file]; writeSettings(all); }
}

function state(req) {
    var st = llama.status(), inst = store.installed();
    return { json: { llm: st, devices: llama.devices(), memory: llama.memory(), installed: inst, downloads: store.jobs(),
                     modelsDir: store.genDir(), scanDirs: store.scanDirs(), image: imageEngine(), gpus: llama.gpus(),
                     enhancer: { mode: captions.mode(), status: captions.status(), pup: llama.pup.status(),
                                 pupInstalled: !!stat(captions.pupModel()) },
                     saved: savedSettings(), turns: turns.info(),
                     momoe: { available: momoe.available(), version: momoe.version(), installed: momoe.installed(),
                              why: momoe.installed() ? momoe.why() : null, shared: momoe.shared(), dir: momoe.dir(),
                              found: momoe.installed() ? null : momoe.found(), install: momoe.installState() } } };
}

/* the image engine: {loaded: label or null, loading, unloading} or null when there is none */
function imageEngine() {
    if (!images.available()) return null;
    var i = images.engineInfo();
    if (i.error) return { error: i.error };
    var cur = (i.models || []).filter(function (m) { return m.loaded; })[0];
    var lab = function (n) { var m = (i.models || []).filter(function (x) { return x.name === n; })[0]; return m ? m.label : n; };
    return { loaded: cur ? cur.label : null, current: cur ? cur.name : null, loading: i.loading ? lab(i.loading) : null,
             unloading: !!i.unloading, busy: i.active + i.queued,
             loadingFor: i.loading_for || null,                          /* seconds so far */
             usually: i.loading && i.load_seconds ? i.load_seconds[i.loading] || null : null,
             models: (i.models || []).map(function (m) { return { name: m.name, label: m.label }; }) };
}

function num(v, lo, hi, dflt) {
    v = parseInt(v, 10);
    return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : dflt;
}

function start(req) {
    var p = body(req), file = String(p.file || "");
    var inst = store.installed(), it = null;
    inst.models.forEach(function (m) { if (m.file === file) it = m; });
    if (!it) return fail("no such model");
    if (!it.complete) return fail("that model's download is not complete");
    /* only files the store lists may be passed to llama-server */
    var known = {};
    inst.mmproj.forEach(function (f) { known[f] = 1; });
    inst.draft.forEach(function (d) { known[d.file] = 1; });
    inst.models.forEach(function (m) { if (m.mmproj) known[m.mmproj] = 1; if (m.draft) known[m.draft.file] = 1; });
    var mmproj = p.mmproj ? String(p.mmproj) : null;
    if (mmproj && !known[mmproj]) return fail("no such projector");
    var draft = p.draft && p.draft.file ? { file: String(p.draft.file), kind: String(p.draft.kind || "") } : null;
    if (draft && !known[draft.file]) return fail("no such draft");
    if (draft && !draft.kind) draft.kind = store.draftKind(draft.file) || "mtp";
    var ngl = p.ngl === "auto" || p.ngl === "all" ? p.ngl : num(p.ngl, 0, 999, null);
    if (ngl === null) ngl = "all";
    var cpuMoe = p.cpuMoe === "all" || p.cpuMoe === "none" || !p.cpuMoe ? (p.cpuMoe || "none") : num(p.cpuMoe, 1, 999, "none");
    var kv = ["f16", "q8_0", "q4_0"].indexOf(p.kv) >= 0 ? p.kv : "f16";
    var extra = String(p.extra || "").trim();
    var gpu = validGpu(p.gpu);
    if (gpu === null) return fail("gpu: GPU numbers, like 0 or 0,1");
    if (p.engine === "momoe") return startMomoe(p, it, file, mmproj, draft, gpu);
    if (extra && !/^[A-Za-z0-9_.,:=+\/ -]*$/.test(extra)) return fail("extra options: letters, digits and -_.,:=+/ only");
    var r = llama.start({ name: String(p.name || it.name).slice(0, 80), model: file, mmproj: mmproj, draft: draft,
                          /* 0: the model's own (llama-server -c 0, its training context) */
                          ctx: +p.ctx === 0 ? 0 : num(p.ctx, 512, 4194304, llama.CTX_DEFAULT), parallel: num(p.parallel, 1, 64, 1),
                          ngl: ngl, cpuMoe: cpuMoe, kv: kv, extra: extra, gpu: gpu });
    if (r.error) return fail(r.error);
    rememberSettings();
    pupAside();
    r.imageUnloaded = makeRoom(gpu || llama.gpus().web);
    return { json: r };
}

/* a model MoMoE always drafts with a draft layer of its own (its --draft option does not apply: "Strata's engine
   always drafts a listed model", e.g. Swift's MTP layer made at setup), when no draft file was chosen: the
   draft's kind ("mtp"), shown with the running model; else null */
function alwaysDrafts(o, draft) {
    if (draft || !o || o.applies !== false || !/always drafts/i.test(o.why || "")) return null;
    var k = String(o.draft_kind || "mtp");
    return /^[a-z0-9-]{1,20}$/.test(k) ? k : "mtp";
}

/* the MoMoE flags Studio sets itself, never taken from the page */
var MOMOE_OWN = { "--gguf": 1, "--gpu": 1, "--gpus": 1, "--port": 1, "--host": 1, "--api-key": 1, "--mmproj": 1, "--config-name": 1,
                  "--yes": 1, "--no-start": 1, "--json": 1, "--progress-file": 1, "--leave-model-folder": 1, "--data-dir": 1,
                  "--models-dir": 1, "--gguf-dir": 1, "--cuda": 1, "--save": 1, "--config": 1, "--detach": 1, "--setup": 1 };

/* the model on MoMoE: only the options MoMoE lists for it on that GPU, with allowed values */
function startMomoe(p, it, file, mmproj, draft, gpu) {
    if (!momoe.available()) return fail(momoe.why());
    var ins = momoe.inspect(file, mmproj, draft && draft.file);
    if (!ins.ok) return fail(ins.error || "MoMoE could not read this model");
    if (!ins.runs) return fail("MoMoE does not run this model: " + ins.why_not);
    if (mmproj && ins.images && ins.images.mmproj && ins.images.mmproj.ok === false) return fail("projector: " + ins.images.mmproj.why);
    if (draft && ins.drafting && ins.drafting.draft && ins.drafting.draft.ok === false) return fail("draft: " + ins.drafting.draft.why);
    var oo = momoe.options(file, gpu || llama.gpus().web);
    if (!oo.ok) return fail(oo.error || "MoMoE gave no options for this model");
    var byFlag = {}, want = p.momoe && typeof p.momoe === "object" ? p.momoe : {}, got = {};
    oo.options.forEach(function (o) { byFlag[o.flag] = o; });
    for (var f in want) {
        var o = byFlag[f], v = want[f];
        if (!o || MOMOE_OWN[f]) return fail("MoMoE option " + f + ": not one Studio passes for this model");
        if (o.applies === false) return fail(f + ": " + (o.why || "does not apply to this model"));
        if (v === null || v === undefined || v === "") continue;
        if (o.type === "bool") { if (v === true || v === "true") got[f] = true; continue; }
        if (o.type === "choice") {
            var ok = (o.choices || []).some(function (ch) { return String(ch.value) === String(v); });
            if (!ok) return fail(f + ": not one of its choices");
            got[f] = String(v);
            continue;
        }
        if (o.type === "int" || o.type === "float") {
            var n = o.type === "int" ? parseInt(v, 10) : parseFloat(v);
            if (!isFinite(n) || (o.min !== undefined && o.min !== null && n < o.min) || (o.max !== undefined && o.max !== null && o.max > 0 && n > o.max))
                return fail(f + ": a number" + (o.min !== undefined ? " from " + o.min : "") + (o.max ? " to " + o.max : ""));
            got[f] = n;
            continue;
        }
        if (!/^[A-Za-z0-9_.,:=+\/-]*$/.test(String(v))) return fail(f + ": letters, digits and -_.,:=+/ only");
        got[f] = String(v);
    }
    var ctx = got["--context"] ? +got["--context"] : null;
    var r = llama.start({ engine: "momoe", name: String(p.name || it.name).slice(0, 80), model: file, mmproj: mmproj, draft: draft,
                          gpu: gpu, momoe: got, ctx: ctx, drafting: alwaysDrafts(byFlag["--draft"], draft) });
    if (r.error) return fail(r.error);
    rememberSettings();
    pupAside();
    r.imageUnloaded = makeRoom(gpu || llama.gpus().web);
    return { json: r };
}

/* MoMoE on one model: inspect (with the chosen companions) and its options on that GPU */
function momoeInfo(req) {
    var q = req.params, file = String(q.file || "");
    if (!momoe.available()) return { json: { available: false } };
    var inst = store.installed(), it = null;
    inst.models.forEach(function (m) { if (m.file === file) it = m; });
    if (!it) return fail("no such model");
    var gpu = validGpu(q.gpu);
    if (gpu === null) return fail("gpu: GPU numbers, like 0 or 0,1");
    var ins = momoe.inspect(file, q.mmproj ? String(q.mmproj) : null, q.draft ? String(q.draft) : null);
    var out = { available: true, version: momoe.version(), inspect: ins };
    if (ins.ok && ins.runs) out.options = momoe.options(file, gpu || llama.gpus().web);
    return { json: out };
}

/* which installed models MoMoE runs (inspect is cached on disk, so this is quick after the first time) */
function momoeRuns() {
    if (!momoe.available()) return { json: { available: false } };
    var out = {};
    store.installed().models.forEach(function (m) {
        if (!m.complete) return;
        var r = momoe.inspect(m.file);
        out[m.file] = { runs: !!r.runs, why_not: r.why_not || r.error || null, family: r.family || null,
                        listed: r.listed || null, engine: r.engine || null, prepared_gb: r.prepared_gb || null };
    });
    return { json: { available: true, models: out } };
}

/* "" (the web server's GPU(s)), or GPU numbers like "1" or "0,1"; null if not that */
function validGpu(g) {
    g = g === undefined || g === null ? "" : String(g).replace(/\s+/g, "");
    return g === "" || /^\d+(,\d+)*$/.test(g) ? g : null;
}

/* the GPU now shared by the chat model and the image model (lib/studio-gputurns.js): pup is not used; it
   stops as if with Rampart Studio, so that it starts again with it once the GPU is no longer shared */
function pupAside() {
    if (turns.info().active && llama.pup.status().running) llama.pup.stop({ keep: true });
}

/* GPU sharing (lib/studio-gputurns.js): {mode: auto|on|off, nvidiaGB, macGB}, saved in studio.conf.  Taking turns,
   pup is not used (the chat model writes the captions): unloaded if it was loaded on the shared GPU */
function setTurns(req) {
    var p = body(req), mode = String(p.mode || "");
    if (!/^(auto|on|off)$/.test(mode)) return fail("mode: auto, on or off");
    var nv = num(p.nvidiaGB, 4, 1024, 24), mac = num(p.macGB, 4, 1024, 32);
    llama.confSet("GPU_TURNS", mode, "the chat model and the image model taking turns on one GPU: auto, on or off (the Models page)");
    llama.confSet("GPU_TURNS_NVIDIA_GB", nv, "GPU_TURNS=auto: take turns on one NVIDIA GPU of at most this many GiB");
    llama.confSet("GPU_TURNS_MAC_GB", mac, "GPU_TURNS=auto: take turns on a Mac (unified memory) of at most this many GiB");
    pupAside();
    var err = turns.unpark();              /* keeping both now: the chat model back, if an image had parked it */
    return err ? fail("Saved, but the chat model did not start again: " + err) : { json: { ok: true, turns: turns.info() } };
}

/* who writes the captions: pup loaded (on gpu), or the chat model or nobody (pup unloaded) */
function enhancer(req) {
    var p = body(req), mode = String(p.mode || "");
    if (!/^(pup|chat|none)$/.test(mode)) return fail("mode: pup, chat or none");
    var gpu = validGpu(p.gpu);
    if (gpu === null) return fail("gpu: GPU numbers, like 0 or 0,1");
    llama.confSet("PROMPT_ENHANCER", mode, "who writes the Images page's enhanced captions: pup, chat or none (the Models page)");
    var out = { ok: true, mode: mode };
    if (mode === "pup" && turns.info().active) out.note = "saved; pup is not loaded while the chat model and the image model share the GPU";
    else if (mode === "pup") {
        if (!stat(captions.pupModel())) return fail("pup's model is not downloaded yet: Download pup first");
        var r = llama.pup.start(captions.pupConfig(gpu));
        if (r.error) return fail(r.error);
        out.imageUnloaded = makeRoom(gpu || llama.gpus().web);
    } else if (llama.pup.status().running || (llama.pup.config() || {}).running) llama.pup.stop();
    return { json: out };
}

/* the image engine on another GPU: saved in studio.conf, then studio.sh restarts the engine (in the
   background: it takes a few seconds, and the image model loads again with the next image) */
function engineGpu(req) {
    var gpu = validGpu(body(req).gpu);
    if (gpu === null || gpu.indexOf(",") >= 0) return fail("gpu: one GPU number");
    llama.confSet("ENGINE_GPU", gpu, "the image engine's GPU (the Models page)");
    var root = process.scriptPath + "/..";
    var pid = llama.launch(root, ["./studio.sh", "engine-restart"], root + "/engine/restart.log");
    turns.unpark();                        /* on a GPU of its own now: the chat model back, if an image had parked it */
    return pid ? { json: { ok: true, gpu: gpu } } : fail("could not restart the image engine");
}

/* A model started (the chat model or pup, on GPU(s) gpu) while the image engine has a model loaded on
   the same GPU, under 32 GB: the engine sized itself to the memory free before it, and the new
   model now takes part of the room it keeps for working memory, so the next image would run out of
   it.  Unload the image model: the next image loads it again around the new one (a few seconds;
   Studio's start loads these models first for the same reason).  -> the image model's label if
   unloaded, else null */
function makeRoom(gpu) {
    var ie = imageEngine();
    if (!ie || !ie.loaded) return null;
    var eg = llama.gpus().image, wg = String(gpu || "");
    if (eg && wg && ("," + wg + ",").indexOf("," + eg + ",") < 0) return null;     /* a GPU of its own */
    var m = llama.memory(), total = 0;
    m.gpu.forEach(function (g) { total += g.total; });
    if (m.kind !== "discrete") total -= m.reserve || 0;                             /* unified: the share for models */
    if (!total || total >= 32e9) return null;
    var res = require("rampart-curl").fetch(images.ENGINE + "/unload", { postJSON: {}, maxTime: 10 });
    return res.status === 200 ? ie.loaded : null;
}

module.exports = {
    "/state.json":    admin(state),
    "/turns.json":    admin(setTurns, true),
    "/catalog.json":  admin(function () { return { json: store.catalog() }; }),
    "/search.json":   admin(function (req) { return { json: { results: store.search(req.params.q) } }; }),
    "/repo.json":     admin(function (req) { return { json: store.repo(req.params.repo) }; }),
    "/log.txt":       admin(function () { return { txt: llama.logTail(200) }; }),
    "/download.json": admin(function (req) { return { json: { id: store.download(body(req)) } }; }, true),
    "/cancel.json":   admin(function (req) { store.cancel(body(req).id); return { json: { ok: true } }; }, true),
    "/clear.json":    admin(function (req) { store.clear(body(req).id); return { json: { ok: true } }; }, true),
    "/delete.json":   admin(function (req) {
        var c = llama.config(), file = String(body(req).file || "");
        store.remove(file, c && llama.status().running ? c.model : null);
        if (!stat(file)) momoe.remove(file);          /* what MoMoE prepared for it (never the model's files) */
        if (!store.installed().models.some(function (m) { return m.file === file; })) forgetSettings(file);   /* off the list */
        return { json: { ok: true } };
    }, true),
    "/momoe.json":    admin(momoeInfo),
    "/forgetsettings.json": admin(function (req) { forgetSettings(String(body(req).file || "")); return { json: { ok: true } }; }, true),
    "/momoerun.json": admin(momoeRuns),
    "/momoecatalog.json": admin(function () { return { json: momoe.available() ? store.momoeCatalog() : { available: false } }; }),
    "/momoeinstall.json": admin(function (req) {
        var act = String(body(req).action || "");
        if (act === "use") {                    /* the one already on this machine (momoe.found()), as setup.sh offers */
            var have = momoe.found();
            if (!have) return fail("no MoMoE that Rampart Studio can use was found");
            llama.confSet("MOMOE_DIR", have.dir, "the MoMoE Rampart Studio uses (empty: ./momoe)");
            llama.confSet("MOMOE_SHARED", "yes", "MOMOE_DIR is not Studio's own: Studio does not update it");
            return { json: { ok: true } };
        }
        var r = momoe.install(act, llama.launch);
        return r.error ? fail(r.error) : { json: r };
    }, true),
    "/momoeinstall.txt": admin(function () { return { txt: momoe.installLog(300) }; }),
    "/addfile.json":  admin(function (req) {
        var p = body(req);
        store.addFile(p.path, p.name, p.mmproj, p.draft);
        return { json: { ok: true } };
    }, true),
    "/scan.json":     admin(function (req) { return { json: store.scan(body(req).path) }; }, true),
    "/forgetdir.json": admin(function (req) { store.forgetDir(String(body(req).path || "")); return { json: { ok: true } }; }, true),
    "/header.json":   admin(function (req) {
        return { json: store.remoteMeta(req.params.repo, req.params.file, req.params.rev) };
    }),
    "/start.json":    admin(start, true),
    "/stop.json":     admin(function () { return { json: llama.stop() }; }, true),
    "/enhancer.json": admin(enhancer, true),
    "/enginegpu.json": admin(engineGpu, true),
    "/puplog.txt":    admin(function () { return { txt: llama.pup.logTail(200) }; }),
    "/pupdownload.json": admin(function () {
        if (stat(captions.pupModel())) return { json: { ok: true, already: true } };
        return { json: { id: store.downloadWeights("flux-3-image-klein-pup/flux-3-image-klein-pup-Q4_K_M.gguf",
                                                   "pup: FLUX 3 Image Klein's prompt upsampler") } };
    }, true),
    "/loadimage.json": admin(function (req) {         /* load, or switch to, an image model */
        if (!images.available()) return fail("there is no image engine here");
        var name = String(body(req).model || "");
        var res = require("rampart-curl").fetch(images.ENGINE + "/load", { postJSON: { model: name }, maxTime: 10 });
        return res.status === 200 ? { json: { ok: true } } : fail(images.engineError(res, "the image engine is not answering"));
    }, true),
    "/imagelog.txt":  admin(function () {               /* the end of the image engine's log */
        var t = "";
        try { t = readFile(process.scriptPath + "/../engine/engine.log", true); } catch (e) {}
        return { txt: t.split("\n").slice(-200).join("\n") };
    }),
    "/unloadimage.json": admin(function () {
        if (!images.available()) return fail("there is no image engine here");
        var res = require("rampart-curl").fetch(images.ENGINE + "/unload", { postJSON: {}, maxTime: 10 });
        return res.status === 200 ? { json: { ok: true } } : fail(images.engineError(res, "the image engine is not answering"));
    }, true)
};
