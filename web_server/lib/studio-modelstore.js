/* Rampart Studio's chat models on disk, for the Models page (apps/models.js; administrators
   only): rampart's model catalog and store (rampart-models.js, ~/.rampart/models), Hugging Face
   search for GGUF models outside the catalog, and downloads in the background.

   Downloads run as their own rampart process (lib/studio-model-download.js), so they outlive the
   request and resume after an interruption (rampart-models keeps a .part file).  Each is a job
   file in data/llm/downloads/<id>.json, which that process updates as it goes.

   data/llm/models.json, the manifest: what Studio knows of each model file it downloaded or an
   administrator added, {<model file>: {name, repo, quant, mmproj, draft: {file, kind}}}, so the
   Models page offers a model with its own projector and draft.  Model files in the store that
   are not in it (fetched by other rampart programs) are listed too, by their file names. */

rampart.globalize(rampart.utils);
var curl = require("rampart-curl");
var models = require("rampart-models");

var lib = process.scriptPath + "/lib/";
var DIR = serverConf.dataRoot + "/llm";
var JOBS = DIR + "/downloads";
var HF = getenv("HF_ENDPOINT") || "https://huggingface.co";

/* where the chat models are kept: rampart's store, shared with other rampart programs, or a folder of Studio's own (studio.conf
   MODEL_STORE, relative to Studio's folder; setup.sh asks on a first install) */
var ownCache, ownAt = 0;
function ownStore() {
    if (Date.now() - ownAt < 3000) return ownCache;
    var d = null, root = process.scriptPath + "/..";
    try {
        var m = /^MODEL_STORE=([^ #\r\n]*)/m.exec(readFile(root + "/studio.conf", true));
        d = m && m[1].replace(/"/g, "").replace(/^\.\//, "").replace(/\/+$/, "") || null;
        if (d && d.charAt(0) !== "/" && !/^[A-Za-z]:/.test(d)) d = realPath(root) + "/" + d;
    } catch (e) {}
    ownAt = Date.now();
    return (ownCache = d);
}
function genDir() {
    return (ownStore() || models.modelsDir) + "/gen";
}

function quote(s) {
    return "'" + String(s).replace(/'/g, "'\\''") + "'";
}

/* a speculative-decoding draft, by its path: rampart-models.js's rule (the name's start, or its folder), and the kind inside
   the name: Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf, X-MTP-draft.gguf, and <model>-mtp-X.gguf as rampart-models.js saves them.
   (X-Q4_K_M-MTP.gguf and X-MTP-Q4_K_M.gguf are models with the MTP layer in them.) */
function draftKind(p) {
    var b = String(p).split("/").pop(), m = /^(mtp|dflash2?|dspark|eagle\d*|lilicorr)[-_]/i.exec(b);
    if (m) return m[1].toLowerCase();
    m = /(?:^|\/)(mtp|dflash2?|dspark|eagle\d*|lilicorr)\//i.exec(p) || /[-_.](dflash2?|dspark|eagle\d*|lilicorr)[-_.]/i.exec(b) ||
        /[-_.](mtp)[-_.]draft[-_.]/i.exec(b) || /^[a-z0-9._-]+-(mtp)-(?!\d{5}-of-|(?:UD-|ud-)?[Ii]?[Qq]\d|[Bb]?[Ff]16|[Ff]32|[Mm][Xx][Ff][Pp])(?=.*[A-Z])/.exec(b);
    return m ? m[1].toLowerCase() : null;
}

var QUANT_RE = /(?:^|[-_.])((?:ud-)?(?:i?q[0-9][a-z0-9_]*|mxfp[0-9][a-z0-9_]*|f16|f32|bf16|fp16|fp32))(?:-\d{5}-of-\d{5})?\.gguf$/i;

function quantOf(file) {
    var m = QUANT_RE.exec(String(file).split("/").pop());
    return m ? m[1].toUpperCase() : "";
}

/* ---- the manifest ---- */

function manifest() {
    try { return JSON.parse(readFile(DIR + "/models.json", true)); } catch (e) { return {}; }
}

function saveManifest(m) {
    mkdir(DIR);
    writeFile(DIR + "/models.json.tmp", JSON.stringify(m, null, 2));
    rename(DIR + "/models.json.tmp", DIR + "/models.json");
}

/* ---- the catalog's chat models ---- */

function isInstalled(file) {
    var s = stat(genDir() + "/" + String(file).split("/").pop());
    return !!(s && s.isFile);
}

/* a catalog or repo entry as the page shows it */
function describe(name, e) {
    var g = e.gguf || {}, quants = [], q;
    for (q in g.quants || {}) {
        var qi = g.quants[q], fl = qi.parts || [qi];
        quants.push({ quant: q, bytes: qi.size, files: fl.length,
                      installed: fl.every(function (f) { return isInstalled(f.file); }) });
    }
    quants.sort(function (a, b) { return a.bytes - b.bytes; });
    var side = function (set) {
        var out = [];
        for (var k in set || {}) out.push({ quant: k, bytes: set[k].size });
        return out.sort(function (a, b) { return a.bytes - b.bytes; });
    };
    var draft = {};
    for (var kind in g.draft || {}) draft[kind] = side(g.draft[kind]);
    var first = null;
    for (q in g.quants || {}) { var f0 = (g.quants[q].parts || [g.quants[q]])[0].file; if (!first || g.quants[q].size < first.size) first = { file: f0, size: g.quants[q].size }; }
    return { name: name, repo: g.repo || null, revision: g.revision || null, license: g.license || e.license || null,
             downloads: g.downloads || 0, gated: !!g.gated, quants: quants,
             mmproj: side(g.mmproj), draft: draft, headerFile: first && first.file,
             meta: g.repo ? cachedMeta()[g.repo] || null : null };
}

var catCache = null, catAt = 0;
function catalog() {
    if (catCache && Date.now() - catAt < 600000) return catCache;
    var out = [];
    for (var k in models.catalog) {
        var e = models.catalog[k];
        if (e.category === "gen" && e.gguf && e.gguf.quants) out.push(describe(k, e));
    }
    out.sort(function (a, b) { return (b.downloads || 0) - (a.downloads || 0); });
    catCache = { models: out, info: models.catalogInfo() };
    catAt = Date.now();
    return catCache;
}

/* ---- Hugging Face, for models outside the catalog ---- */

function hfGet(path) {
    var h = getenv("HF_TOKEN") ? { headers: ["Authorization: Bearer " + getenv("HF_TOKEN")] } : {};
    h["max-time"] = 20;
    var r = curl.fetch(HF + path, h);
    if (r.status !== 200) throw new Error("Hugging Face answered " + (r.status || r.errMsg || "nothing"));
    return JSON.parse(r.text);
}

/* GGUF repositories matching q, most downloaded first */
function search(q) {
    q = String(q || "").trim();
    if (!q || q.length > 200) return [];
    var j = hfGet("/api/models?search=" + encodeURIComponent(q) + "&filter=gguf&sort=downloads&direction=-1&limit=40");
    return (Array.isArray(j) ? j : []).map(function (m) {
        return { repo: m.id, downloads: m.downloads || 0, likes: m.likes || 0, updated: m.lastModified || null,
                 gated: !!m.gated };
    });
}

/* one repository: its quants, projectors and drafts (as a catalog entry) */
function repo(id) {
    id = String(id || "").trim().replace(/^https?:\/\/huggingface\.co\//, "").replace(/\/+$/, "");
    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(id)) throw new Error("give a repository as org/name");
    var e = models.resolve(id, { category: "gen" });
    if (!e.gguf) throw new Error(id + " has no GGUF files");
    return describe(id, e);
}

/* ---- what is on disk ---- */

/* A GGUF header's model description, for the memory estimate (the Models page computes it):
   {ok, arch, ctx (what it was made for), layers, embd, heads, kvHeads (a number, or one per
   layer), keyLen, valLen, interval (attention on every Nth layer only: hybrid models), swa:
   {window, pattern (per layer: true = sliding window), keyLen, valLen}, mla (compressed KV: one
   keyLen-wide entry per layer), experts, ffExp, ffShared, ff, dense (leading dense layers)}.
   The model's own keys come before the long tokenizer arrays, in the first few KB. */
function parseHeader(b) {
    var meta = { ok: false }, pos = 0, kv = {};
    if (!b || b.length < 24 || bufferToString(b.slice(0, 4)) !== "GGUF") return meta;
    var u32 = function () { var v = b[pos] + b[pos + 1] * 256 + b[pos + 2] * 65536 + b[pos + 3] * 16777216; pos += 4; return v; };
    var i32 = function () { var v = u32(); return v >= 2147483648 ? v - 4294967296 : v; };
    var u64 = function () { var lo = u32(), hi = u32(); return lo + hi * 4294967296; };
    var f32 = function () {                     /* IEEE 754 single, little-endian */
        var bits = u32(), sign = bits >= 2147483648 ? -1 : 1, e = Math.floor(bits / 8388608) % 256, m = bits % 8388608;
        if (e === 255) return m ? NaN : sign * Infinity;
        return sign * (e ? (1 + m / 8388608) * Math.pow(2, e - 127) : m / 8388608 * Math.pow(2, -126));
    };
    var str = function () { var n = u64(); if (pos + n > b.length) throw new Error("short"); var t = bufferToString(b.slice(pos, pos + n)); pos += n; return t; };
    var SIZE = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
    function scalar(t) {
        if (t === 4) return u32();
        if (t === 5) return i32();
        if (t === 6) return f32();
        if (t === 7 || t === 0) return b[pos++];
        if (t === 1) { var x = b[pos++]; return x > 127 ? x - 256 : x; }
        if (t === 10 || t === 11) return u64();
        pos += SIZE[t] || 1;
        return null;
    }
    try {
        pos = 8; u64();
        var nkv = u64(), arch = null;
        for (var i = 0; i < nkv && pos < b.length - 12; i++) {
            var k = str();
            if (arch && /^tokenizer\./.test(k)) break;         /* past the model's own keys */
            var t = u32(), v = null;
            if (t === 8) v = str();
            else if (t === 9) {
                var at = u32(), n = u64();
                if (at === 8) { for (var j = 0; j < n; j++) str(); }
                else if (n <= 4096 && arch && k.indexOf(arch + ".") === 0) { v = []; for (j = 0; j < n; j++) v.push(scalar(at)); }
                else pos += (SIZE[at] || 1) * n;
            } else v = scalar(t);
            if (k === "general.architecture") arch = v;
            else if (arch && k.indexOf(arch + ".") === 0) kv[k.slice(arch.length + 1)] = v;
        }
        meta.arch = arch;
        meta.ok = !!arch;
    } catch (e) { meta.ok = !!meta.arch; }
    var g = function (k) { return kv[k] === undefined ? null : kv[k]; };
    meta.ctx = g("context_length") || 0;
    meta.layers = g("block_count") || 0;
    meta.embd = g("embedding_length") || 0;
    meta.heads = Array.isArray(g("attention.head_count")) ? Math.max.apply(null, g("attention.head_count")) : g("attention.head_count") || 0;
    meta.kvHeads = g("attention.head_count_kv") !== null ? g("attention.head_count_kv") : meta.heads;
    meta.keyLen = g("attention.key_length") || (meta.heads ? meta.embd / meta.heads : 0);
    meta.valLen = g("attention.value_length") || meta.keyLen;
    meta.interval = g("full_attention_interval") || 0;
    if (g("attention.sliding_window"))
        meta.swa = { window: g("attention.sliding_window"), pattern: Array.isArray(g("attention.sliding_window_pattern")) ? g("attention.sliding_window_pattern") : null,
                     keyLen: g("attention.key_length_swa") || 0, valLen: g("attention.value_length_swa") || 0 };
    meta.mla = !!(g("attention.key_length_mla") || g("attention.kv_lora_rank"));
    meta.experts = g("expert_count") || 0;
    meta.ffExp = g("expert_feed_forward_length") || 0;
    meta.ffShared = g("expert_shared_feed_forward_length") || (g("expert_shared_count") ? meta.ffExp * g("expert_shared_count") : 0);
    meta.ff = Array.isArray(g("feed_forward_length")) ? Math.max.apply(null, g("feed_forward_length")) : g("feed_forward_length") || 0;
    meta.dense = g("leading_dense_block_count") || 0;
    return meta;
}

/* a local GGUF's description (first part, first MB); cached per file and modification time */
var metaCache = {};
function ggufInfo(file) {
    var s = stat(file);
    if (!s) return { ok: false, ctx: 0 };
    var key = file + ":" + (+new Date(s.mtime)) + ":" + s.size;
    if (!metaCache[key]) {
        var m;
        try { m = parseHeader(readFile(file, 0, Math.min(s.size, 1048576))); } catch (e) { m = { ok: false }; }
        m.ctx = m.ctx || 0;
        metaCache[key] = m;
    }
    return metaCache[key];
}

function ctxMax(file) {
    return ggufInfo(file).ctx;
}

/* the description of a model not downloaded yet: the first 256 KB of its file on Hugging Face
   (one quant's: every quant of a model has the same), cached in data/llm/headers.json */
function headersFile() { return DIR + "/headers.json"; }
function remoteMeta(repo, file, rev) {
    repo = String(repo || ""); file = String(file || "");
    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo) || !/^[A-Za-z0-9_.\/-]+\.gguf$/.test(file) || /\.\./.test(file))
        throw new Error("bad repository or file");
    var cache = {};
    try { cache = JSON.parse(readFile(headersFile(), true)); } catch (e) {}
    if (cache[repo]) return cache[repo];
    var h = ["Range: bytes=0-262143"];
    if (getenv("HF_TOKEN")) h.push("Authorization: Bearer " + getenv("HF_TOKEN"));
    var r = curl.fetch(HF + "/" + repo + "/resolve/" + encodeURIComponent(rev || "main") + "/" + file.split("/").map(encodeURIComponent).join("/"),
                       { headers: h, location: true, "max-time": 30 });
    if (r.status !== 206 && r.status !== 200) throw new Error("Hugging Face answered " + (r.status || r.errMsg));
    var m = parseHeader(r.body);
    if (!m.ok) throw new Error("could not read the model's header");
    try { cache = JSON.parse(readFile(headersFile(), true)); } catch (e) { cache = {}; }
    cache[repo] = m;
    mkdir(DIR);
    writeFile(headersFile() + ".tmp", JSON.stringify(cache));
    rename(headersFile() + ".tmp", headersFile());
    return m;
}

function cachedMeta() {
    try { return JSON.parse(readFile(headersFile(), true)); } catch (e) { return {}; }
}

/* a table a model reads beside its own files (DeepSeek-V4.1-Flash's Engram): not a model */
function isTable(n) { return /-Engram-[^\/]*\.gguf$/i.test(n); }
/* could table n belong to model file `model', by their names?  (DeepSeek-V4.1-Flash-Engram-... to -1017's files, and
   DeepSeek-V4.1-Flash-1214-Engram-... to -1214's only) */
function tableOf(n, model) {
    return isTable(n) && model.split("/").pop().indexOf(n.split("/").pop().replace(/-Engram-.*$/i, "-")) === 0;
}

/* are these all the parts of a split model of `total'?  Its last part can be the table, under a name of its own and
   shared by the model's sizes (DeepSeek-V4.1-Flash: 5 files "of 6"): beside them, one folder up, or in MoMoE's
   folder for shared files */
function whole(parts, total) {
    if (parts.length === total) return true;
    var last = "-" + ("0000" + total).slice(-5) + "-of-", dir = parts[0].replace(/\/[^\/]*$/, ""), up = dir.replace(/\/[^\/]*$/, "");
    if (parts.length !== total - 1 || parts.some(function (p) { return p.indexOf(last) >= 0; })) return false;
    function has(d) { try { return readDir(d).some(function (n) { return tableOf(n, parts[0]); }); } catch (e) { return false; } }
    if (has(dir) || has(up)) return true;
    try { return readDir(up).some(function (n) { return /-shared$/.test(n) && has(up + "/" + n); }); } catch (e) { return false; }
}

/* the chat models in the store and the manifest: [{file, name, quant, bytes, parts, repo,
   mmproj, draft, known}], and the projectors and drafts there: {mmproj: [file], draft: [{file, kind}]} */
function installed() {
    var man = manifest(), out = [], seen = {}, extras = { mmproj: [], draft: [] };
    var dir = genDir(), names = [];
    try { names = readDir(dir).sort(); } catch (e) {}
    var groups = {};
    names.forEach(function (n) {
        if (!/\.gguf$/i.test(n)) return;
        var p = dir + "/" + n;
        if (isTable(n)) return;
        if (/mmproj/i.test(n)) return extras.mmproj.push(p);
        var k = draftKind(n);
        if (k) return extras.draft.push({ file: p, kind: k });
        var sm = /-(\d{5})-of-(\d{5})\.gguf$/i.exec(n), s = stat(p);
        if (!s) return;
        if (sm) {
            var key = n.replace(/-\d{5}-of-\d{5}\.gguf$/i, "");
            if (groups[key] && groups[key].total !== +sm[2]) key += " (of " + (+sm[2]) + ")";     /* two splits of one model */
            var g = groups[key] = groups[key] || { parts: [], total: +sm[2], bytes: 0 };
            g.parts.push(p); g.bytes += s.size;
        } else groups[n] = { parts: [p], total: 1, bytes: s.size };
    });
    Object.keys(groups).forEach(function (k) {
        var g = groups[k];
        g.parts.sort();
        var file = g.parts[0], m = man[file] || {};
        seen[file] = 1;
        out.push({ file: file, name: m.name || k.replace(/\.gguf$/i, ""), quant: m.quant || quantOf(file),
                   bytes: g.bytes, parts: g.parts.length, complete: whole(g.parts, g.total), ctxMax: ctxMax(file),
                   meta: ggufInfo(file), sideBytes: sideBytes(m),
                   repo: m.repo || null, mmproj: m.mmproj || null, draft: m.draft || null, known: !!man[file],
                   momoe: m.momoe || null });
    });
    /* files an administrator added from elsewhere on disk */
    Object.keys(man).forEach(function (file) {
        if (seen[file]) return;
        var s = stat(file), m = man[file];
        if (!s) return;
        /* a split model: all its parts */
        var bytes = s.size, nparts = 1, sm = /-00001-of-(\d{5})\.gguf$/i.exec(file);
        if (sm) {
            nparts = +sm[1];
            for (var i = 2; i <= nparts; i++) {
                var ps = stat(file.replace(/-00001-of-(\d{5})\.gguf$/i, "-" + ("0000" + i).slice(-5) + "-of-$1.gguf"));
                if (ps) bytes += ps.size;
            }
        }
        out.push({ file: file, name: m.name, quant: m.quant || quantOf(file), bytes: bytes, parts: nparts, complete: true,
                   ctxMax: ctxMax(file), meta: ggufInfo(file), sideBytes: sideBytes(m),
                   repo: m.repo || null, mmproj: m.mmproj || null, draft: m.draft || null, known: true, added: true,
                   momoe: m.momoe || null });
    });
    return { models: out, mmproj: extras.mmproj, draft: extras.draft };
}

/* the projector's and draft's sizes, for the estimate */
function sideBytes(m) {
    var n = 0;
    [m.mmproj, m.draft && m.draft.file].forEach(function (f) { var s = f && stat(f); if (s) n += s.size; });
    return n;
}

/* record a model file (a download finished, or an administrator added one) */
function remember(file, info) {
    var m = manifest();
    m[file] = info;
    saveManifest(m);
}

/* add a GGUF already on this machine */
function addFile(path, name, mmproj, draft) {
    path = String(path || "").trim();
    path = path.replace(/\\/g, "/");                       /* Windows: C:\models\x.gguf as C:/models/x.gguf */
    if (!/^([A-Za-z]:)?\//.test(path) || !/\.gguf$/i.test(path)) throw new Error("give the full path of a .gguf file");
    var s = stat(path);
    if (!s || !s.isFile) throw new Error("no such file: " + path);
    if (mmproj && !stat(mmproj)) throw new Error("no such projector file: " + mmproj);
    if (draft && draft.file && !stat(draft.file)) throw new Error("no such draft file: " + draft.file);
    /* not given: a projector and a draft beside it (one each; F16/BF16 and MTP preferred) */
    if (!mmproj || !draft) {
        var dir = path.replace(/\/[^\/]*$/, ""), names = [];
        try { names = readDir(dir).sort(); } catch (e) {}
        var mms = names.filter(function (n) { return /mmproj/i.test(n) && /\.gguf$/i.test(n); });
        if (!mmproj && mms.length)
            mmproj = dir + "/" + (mms.filter(function (n) { return /f16/i.test(n); })[0] || mms[0]);
        var drs = names.filter(function (n) { return /\.gguf$/i.test(n) && !/mmproj/i.test(n) && draftKind(n); });
        if (!draft && drs.length) {
            var d = drs.filter(function (n) { return draftKind(n) === "mtp"; })[0] || drs[0];
            draft = { file: dir + "/" + d, kind: draftKind(d) };
        }
    }
    remember(path, { name: String(name || path.split("/").pop().replace(/\.gguf$/i, "")).slice(0, 100),
                     quant: quantOf(path), mmproj: mmproj || null,
                     draft: draft && draft.file ? { file: draft.file, kind: draft.kind || draftKind(draft.file) || "mtp" } : null,
                     added: true });
}

/* ---- models elsewhere on this machine ---- */

var SCAN_DEPTH = 6, SCAN_MAX = 50000;

function scanDirs() {
    try { return JSON.parse(readFile(DIR + "/scandirs.json", true)); } catch (e) { return []; }
}

/* look through dir and its subfolders for chat models outside the store, and add each one
   that is complete (every part of a split model) and usable (its header reads as a GGUF model
   with an architecture) to the list, with a projector and a draft from beside it.  The folder is
   remembered (rescan).  -> {dir, added: [file], known, skipped: [{file, why}]} */
function scan(dir) {
    dir = String(dir || "").trim();
    dir = String(dir).replace(/\\/g, "/");
    if (!/^([A-Za-z]:)?\//.test(dir)) throw new Error("give the full path of a folder");
    var real;
    try { real = realPath(dir); } catch (e) { throw new Error("no such folder: " + dir); }
    var st = stat(real);
    if (!st || !st.isDirectory) throw new Error(dir + " is not a folder");
    var store = null;
    try { store = realPath(genDir()); } catch (e) {}
    var man = manifest(), out = { dir: real, added: [], known: 0, skipped: [] }, seen = 0;
    (function walk(d, depth) {
        if (depth > SCAN_DEPTH || seen > SCAN_MAX) return;
        if (store && (d === store || d.indexOf(store + "/") === 0)) return;     /* the store: tab 1 */
        var names;
        try { names = readDir(d).sort(); } catch (e) { return; }
        seen += names.length;
        var mm = [], dr = [], groups = {}, subdirs = [];
        names.forEach(function (n) {
            if (n.charAt(0) === ".") return;
            var p = d + "/" + n, s = stat(p);
            if (!s) return;
            if (s.isDirectory) return subdirs.push(p);
            if (!s.isFile || !/\.gguf$/i.test(n)) return;
            if (isTable(n)) return;
            if (/mmproj/i.test(n)) return mm.push(p);
            var k = draftKind(n);
            if (k) return dr.push({ file: p, kind: k });
            var sm = /-(\d{5})-of-(\d{5})\.gguf$/i.exec(n);
            var key = sm ? n.replace(/-\d{5}-of-\d{5}\.gguf$/i, "") : n;
            if (sm && groups[key] && groups[key].total !== +sm[2]) key += " (of " + (+sm[2]) + ")";
            var g = groups[key] = groups[key] || { parts: [], total: sm ? +sm[2] : 1 };
            g.parts.push(p);
        });
        var pickMm = mm.filter(function (f) { return /f16/i.test(f); })[0] || mm[0] || null;
        var pickDr = dr.filter(function (x) { return x.kind === "mtp"; })[0] || dr[0] || null;
        Object.keys(groups).forEach(function (k) {
            var g = groups[k];
            g.parts.sort();
            var file = g.parts[0];
            if (!whole(g.parts, g.total)) return out.skipped.push({ file: file, why: "only " + g.parts.length + " of " + g.total + " parts" });
            if (man[file]) return out.known++;
            var info = ggufInfo(file);
            if (!info.ok) return out.skipped.push({ file: file, why: "not a usable GGUF model" });
            man[file] = { name: k.replace(/\.gguf$/i, ""), quant: quantOf(file), mmproj: pickMm,
                          draft: pickDr, added: true, scanned: real };
            out.added.push(file);
        });
        subdirs.forEach(function (sd) { walk(sd, depth + 1); });
    })(real, 0);
    saveManifest(man);
    var dirs = scanDirs();
    if (dirs.indexOf(real) < 0) { dirs.push(real); mkdir(DIR); writeFile(DIR + "/scandirs.json", JSON.stringify(dirs)); }
    return out;
}

function forgetDir(dir) {
    var dirs = scanDirs().filter(function (d) { return d !== dir; });
    mkdir(DIR);
    writeFile(DIR + "/scandirs.json", JSON.stringify(dirs));
}

/* delete a model in the store (its parts, and its projector, draft and table unless another model uses
   them), or forget one added from elsewhere (its files are not touched) */
function remove(file, running) {
    var list = installed().models, it = null;
    list.forEach(function (x) { if (x.file === file) it = x; });
    if (!it) throw new Error("no such model");
    if (running && running === file) throw new Error("that model is running: stop it first");
    var man = manifest();
    if (!it.added) {
        var dir = realPath(genDir());
        var base = file.replace(/-\d{5}-of-\d{5}\.gguf$/i, ""), of = (/-of-\d{5}\.gguf$/i.exec(file) || [""])[0].toLowerCase();
        readDir(dir).forEach(function (n) {
            var p = dir + "/" + n;
            if (p === file || (p.indexOf(base + "-") === 0 && /-\d{5}-of-\d{5}\.gguf(\.part)?$/i.test(n) && n.toLowerCase().indexOf(of) > 0) ||
                p === file + ".part") rmFile(p);
        });
        var used = function (f) {
            /* a table: also by a model of its family downloaded before tables were recorded */
            if (isTable(f) && readDir(dir).some(function (n) {
                return /\.gguf$/i.test(n) && !isTable(n) && tableOf(f, n) &&
                       !(man[dir + "/" + n.replace(/-\d{5}-of-/, "-00001-of-")] || {}).table;
            })) return true;
            return Object.keys(man).some(function (k) {
                return k !== file && (man[k].mmproj === f || (man[k].draft && man[k].draft.file === f) || man[k].table === f);
            });
        };
        [it.mmproj, it.draft && it.draft.file, (man[file] || {}).table].forEach(function (f) {
            if (f && f.indexOf(dir + "/") === 0 && !used(f) && stat(f)) rmFile(f);
        });
    }
    delete man[file];
    saveManifest(man);
}

/* ---- downloads ---- */

function jobPath(id) {
    return JOBS + "/" + id + ".json";
}

function readJob(id) {
    try { return JSON.parse(readFile(jobPath(id), true)); } catch (e) { return null; }
}

function alive(pid) {
    return pid > 1 && shell("kill -0 " + pid + " 2>/dev/null").exitStatus === 0;
}

var UNLISTED_DRAFTERS = {
    "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf": { repo: "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        revision: "f924b94f19c1fea02c06a65c8475b0a45e2b88b1", bytes: 7976914240,
        sha256: "6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a" }
};

/* the files of a model of MoMoE's list to download: not a large drafter that MoMoE does not use on this machine
   (DeepSeek's, 8 GB, on a PC or a Mac).  A small one is fetched: llama-server may use it */
function wanted(x) {
    return x.role !== "draft" || x.used_here !== false || !(x.bytes > 4e9);
}

/* is the file here under this name an earlier version that MoMoE replaces (Qwen4's draft layer of 2026-12-04)?  It can be of
   the same size: told by its SHA-256, computed once */
function outdated(x) {
    var here = genDir() + "/" + String(x.path || x.name).split("/").pop(), s = null, old;
    old = (x.previous || []).filter(function (p) { return p.kept === false; });
    /* used_with: it is only for other machines.  (used_here false alone: not by default, as Qwen4's on a Mac) */
    if (!old.length || (x.used_here === false && x.used_with) || !(s = stat(here))) return false;
    old = old.filter(function (p) { return p.bytes === s.size; });
    return old.length > 0 && old.some(function (p) { return p.sha256 === require(lib + "studio-momoe.js").sha256(here); });
}

/* MoMoE's list for the Models page: which files of it are here in such an earlier version, and what a download fetches */
function momoeCatalog() {
    var cat = require(lib + "studio-momoe.js").catalog();
    ((cat && cat.families) || []).forEach(function (f) { (f.sizes || []).forEach(function (z) {
        (z.files || []).forEach(function (x) {
            if (!wanted(x)) x.skipped = true;
            if (outdated(x)) x.outdated = true;
        });
    }); });
    return cat;
}

/* a model from MoMoE's own list ({family, size}): its exact files (repository, revision, path, size,
   SHA-256, from `momoe models`, never from the page), each into the store under its own name; a
   projector whose name another file there already has (Unsloth's are all mmproj-BF16.gguf) gets the
   model's name in front -> job fields {source, name, files: [{url, dest, sha256, bytes, role, kind}]} */
function momoeFiles(fam, size) {
    var cat = require(lib + "studio-momoe.js").catalog();
    if (!cat || cat.ok === false || !cat.families) throw new Error("MoMoE's list is not available: " + ((cat && cat.error) || "is MoMoE installed?"));
    var f = cat.families.filter(function (x) { return x.id === fam; })[0];
    var z = f && (f.sizes || []).filter(function (x) { return x.id === size; })[0];
    if (!z) throw new Error("no such model in MoMoE's list: " + fam + " " + size);
    var gen = genDir(), files = [], stem = null, list = (z.files || []).slice(), d = f.drafting || {};
    /* a drafter MoMoE uses here by default, but names without saying where it is (0.1.8) */
    if (d.default_here === "on" && UNLISTED_DRAFTERS[d.file] && !list.some(function (x) { return x.role === "draft"; }))
        list.push(Object.assign({ role: "draft", kind: d.kind, name: d.file, path: d.file }, UNLISTED_DRAFTERS[d.file]));
    list = list.filter(wanted);
    list.forEach(function (x) {
        if (!x.repo || !x.path || !/^[\w.\/-]+$/.test(x.repo + "/" + x.path)) throw new Error("MoMoE's list has a file Studio cannot fetch: " + x.name);
        var base = x.path.split("/").pop(), dest = gen + "/" + base, have = stat(dest);
        if (x.role === "model" && !stem) stem = base.replace(/-\d{5}-of-\d{5}\.gguf$/i, "").replace(/\.gguf$/i, "");
        if (x.role === "mmproj" && have && x.bytes && have.size !== x.bytes) dest = gen + "/" + stem + "-" + base;
        files.push({ url: HF + "/" + x.repo + "/resolve/" + (x.revision || "main") + "/" + x.path.split("/").map(encodeURIComponent).join("/"),
                     dest: dest, sha256: x.sha256 || null, bytes: x.bytes || null, role: x.role, kind: x.kind || null,
                     /* a file here that is kept: one of an earlier list that MoMoE still takes; or replaced: one it does not */
                     keep: !!have && (x.previous || []).some(function (p) { return p.kept && p.bytes === have.size; }),
                     replace: outdated(x) });
    });
    if (!files.some(function (x) { return x.role === "model"; })) throw new Error("MoMoE's list gives no model file for " + fam + " " + size);
    return { source: "momoe:" + fam + ":" + size, name: f.title + " " + z.id, files: files,
             /* one memory for CPU and GPU: MoMoE's own engine, which before 0.1.9 did not read every DeepSeek table
                (see tableFor() in studio-model-download.js) */
             unified: /^0\.1\.[0-8](\D|$)/.test(cat.momoe || "") && !!(cat.pc && (cat.pc.unified_memory || cat.pc.os === "macos" || cat.pc.backend === "metal")) };
}

/* one of Rampart Studio's own weights files (weights.manifest: group sha256 size dest sources...), into
   weights/ like setup.sh would, as a download of its own (not a chat model: not in the manifest of
   models).  The Models page uses it for pup's model, which setup.sh fetches only when pup writes the
   captions.  -> its id */
function downloadWeights(rel, name) {
    var root = process.scriptPath + "/..", hit = null;
    readFile(root + "/weights.manifest", true).split("\n").forEach(function (l) {
        var f = l.trim().split(/\s+/);
        if (!hit && f.length >= 5 && f[0].charAt(0) !== "#" && f[0] !== "accept" && f[3] === rel) hit = f;
    });
    if (!hit) throw new Error("no such file in weights.manifest: " + rel);
    var src = hit[4].split("::"), dest = root + "/weights/" + rel;
    if (!/^[\w.-]+\/[\w.-]+$/.test(src[0]) || !/^[\w.\/-]+$/.test(src[1])) throw new Error("weights.manifest: a source Studio cannot fetch");
    mkdir(dest.replace(/\/[^\/]*$/, ""));
    return startJob({ source: "weights:" + rel, name: name || rel, kind: "weights",
                      files: [{ url: HF + "/" + src[0] + "/resolve/main/" + src[1].split("/").map(encodeURIComponent).join("/"),
                                dest: dest, sha256: hit[1], bytes: +hit[2], role: "weights" }] });
}

/* start one: {source: catalog name | org/repo | https URL, name, quant, mmproj: quant|null,
   draft: {kind, quant}|null}, or {momoe: {family, size}} -> its id */
function download(o) {
    if (o.momoe && typeof o.momoe === "object") {
        var mf = momoeFiles(String(o.momoe.family || ""), String(o.momoe.size || ""));
        return startJob({ source: mf.source, name: mf.name, files: mf.files, unified: mf.unified });
    }
    var src = String(o.source || "").trim();
    if (!src || src.length > 500 || /[\s'"`$]/.test(src)) throw new Error("give a model name, org/repo or URL");
    return startJob({ source: src, name: String(o.name || src).slice(0, 100), quant: o.quant || null,
                      mmproj: o.mmproj || null, draft: o.draft && o.draft.kind ? { kind: String(o.draft.kind), quant: o.draft.quant || null } : null });
}

function startJob(job) {
    var running = jobs().filter(function (j) { return j.state === "running" || j.state === "queued"; });
    if (running.some(function (j) { return j.source === job.source && j.quant === (job.quant || null); }))
        throw new Error("that download is already running");
    mkdir(JOBS);
    var id = Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
    job.id = id; job.state = "queued"; job.created = Date.now(); job.manifest = DIR + "/models.json";
    if (job.quant === undefined) job.quant = null;
    if (ownStore()) { job.dir = genDir(); mkdir(job.dir); }      /* (else rampart-models.js's own store, with its records) */
    writeFile(jobPath(id), JSON.stringify(job));
    var pid = require(lib + "studio-llamaserver.js").launch(JOBS,
        [process.installPath + "/bin/rampart", lib + "studio-model-download.js", jobPath(id)], id + ".log");
    job = readJob(id) || job;
    job.pid = pid;
    writeFile(jobPath(id), JSON.stringify(job));
    return id;
}

/* the downloads, newest first; finished ones are kept for a day */
function jobs() {
    var out = [];
    try { readDir(JOBS); } catch (e) { return out; }
    readDir(JOBS).forEach(function (n) {
        if (!/\.json$/.test(n)) return;
        var j = readJob(n.replace(/\.json$/, ""));
        if (!j) return;
        if ((j.state === "running" || j.state === "queued") && j.pid && !alive(j.pid) && Date.now() - j.created > 5000) {
            j.state = "error";
            j.error = j.error || "the download stopped (see " + j.id + ".log)";
        }
        if (j.state !== "running" && j.state !== "queued" && Date.now() - (j.finished || j.created) > 86400000) {
            try { rmFile(jobPath(j.id)); rmFile(JOBS + "/" + j.id + ".log"); } catch (e) {}
            return;
        }
        out.push(j);
    });
    return out.sort(function (a, b) { return b.created - a.created; });
}

function cancel(id) {
    var j = readJob(String(id || ""));
    if (!j) throw new Error("no such download");
    if (j.pid && alive(j.pid)) shell("kill " + j.pid + " 2>/dev/null");
    j.state = "cancelled";
    j.finished = Date.now();
    writeFile(jobPath(j.id), JSON.stringify(j));
}

function clear(id) {
    var j = readJob(String(id || ""));
    if (j && j.state !== "running" && j.state !== "queued") {
        try { rmFile(jobPath(j.id)); rmFile(JOBS + "/" + j.id + ".log"); } catch (e) {}
    }
}

module.exports = { catalog: catalog, momoeCatalog: momoeCatalog, search: search, repo: repo, installed: installed, addFile: addFile,
                   remove: remove, download: download, downloadWeights: downloadWeights, jobs: jobs, cancel: cancel, clear: clear,
                   remember: remember, draftKind: draftKind, genDir: genDir, ctxMax: ctxMax,
                   scan: scan, scanDirs: scanDirs, forgetDir: forgetDir, remoteMeta: remoteMeta, ggufInfo: ggufInfo };
