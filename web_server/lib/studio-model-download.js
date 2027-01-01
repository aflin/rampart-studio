/* Rampart Studio: one model download, run as its own process by studio-modelstore.js
   (rampart studio-model-download.js <job file>), so it outlives the request that started it.

   The job file ({source, name, quant, mmproj, draft: {kind, quant}, manifest}) is updated as it
   goes: state queued -> running -> done | error, the file being fetched and its progress, and
   when done the files it fetched; the model is then recorded in the manifest (data/llm/models.json)
   with its projector and draft.  rampart-models.js keeps a .part file, so a download stopped
   part way resumes when started again. */

rampart.globalize(rampart.utils);
var models = require("rampart-models");

var jobFile = process.argv[2];
var job = JSON.parse(readFile(jobFile, true));

function save() {
    writeFile(jobFile + ".tmp", JSON.stringify(job));
    rename(jobFile + ".tmp", jobFile);
}

var last = 0;
function progress(i) {
    job.file = String(i.file || "").split("/").pop();
    job.got = i.got;
    job.total = i.total;
    job.mbps = i.mbps;
    var now = Date.now();
    if (now - last > 1000) { last = now; save(); }
}

function quantOf(file) {
    var m = /(?:^|[-_.])((?:ud-)?(?:i?q[0-9][a-z0-9_]*|mxfp[0-9][a-z0-9_]*|f16|f32|bf16|fp16|fp32))(?:-\d{5}-of-\d{5})?\.gguf$/i
            .exec(String(file).split("/").pop());
    return m ? m[1].toUpperCase() : null;
}

/* what Hugging Face says of a file, without fetching it -> {status, sha256, bytes} (of a large file: small ones have no
   SHA-256 there); status 0: no answer */
function ask(url) {
    var r = require("rampart-curl").fetch(url, { nobody: true, "max-time": 30, "connect-timeout": 10 }), h = {};
    for (var k in r.headers || {}) h[k.toLowerCase()] = String(r.headers[k]);
    var sha = (/^"?([0-9a-f]{64})"?$/i.exec(h["x-linked-etag"] || "") || [])[1];
    return { status: r.status || 0, sha256: sha ? sha.toLowerCase() : null, bytes: +h["x-linked-size"] || null };
}

/* one file of a list ({url, dest, sha256, bytes}) -> where it is.  A list can name a revision of the repository that does not
   have the file (added later, or the revision is gone): then the repository's current one, if it is the listed file or the
   list has no SHA-256 to say so.  Asked first: rampart-models.js writes a refusal's text into the .part file, and would
   go on from it. */
function listed(f, replace) {
    var url = f.url, sha = f.sha256, bytes = f.bytes, name = f.url.split("/").pop(), hf = /^(https:\/\/huggingface\.co\/.+?\/resolve\/)[0-9a-f]{40}(\/.+)$/;
    if (/^https:\/\/huggingface\.co\//.test(url)) {
        var a = ask(url), m = hf.exec(url);
        if (a.status === 404 && m) {
            url = m[1] + "main" + m[2];
            a = ask(url);
            if (a.status === 404) throw new Error(name + " is not in its Hugging Face repository any more (a newer MoMoE may have a corrected list)");
            if (sha && a.sha256 && a.sha256 !== sha.toLowerCase())
                throw new Error(name + " has changed on Hugging Face since it was listed (a newer MoMoE may have a corrected list)");
        }
        sha = sha || a.sha256;
        bytes = bytes || a.bytes;
    }
    var part = stat(f.dest + ".part");
    if (part && part.size < 4096 && !(bytes && bytes < 4096)) rmFile(f.dest + ".part");      /* such a text, from before */
    return models.url(url, { category: "gen", dest: f.dest, sha256: sha || undefined, size: bytes || undefined, progress: progress, force: replace });
}

/* a table beside the model's files (DeepSeek-V4.1-Flash's Engram, 111 GB): the file here under its name may be the older
   one, of the same size but laid out for the older model files (4 parts, before 2026-12-27).  MoMoE's engine for a PC reads
   either; its engine for a Mac or a DGX Spark only the one that belongs to the model's files.  The start of the two
   differs (their lists of tensors), which tells them apart without reading it all. */
function tableFor(f, models_) {
    var here = stat(f.dest), n = 65536;
    if (!here || (f.bytes && here.size !== f.bytes) || !job.unified) return listed(f);
    var r = require("rampart-curl").fetch(f.url, { location: true, headers: ["Range: bytes=0-" + (n - 1)], "max-time": 60 });
    if (r.status !== 206) throw new Error("could not check " + f.dest.split("/").pop() + " against Hugging Face's (" + (r.status || r.errMsg) + ")");
    if (hexify(r.body) === hexify(readFile(f.dest, 0, n))) return f.dest;
    var dir = f.dest.replace(/\/[^\/]*$/, ""), of = (/-of-\d{5}\.gguf$/i.exec(models_[0]) || [""])[0];
    var older = readDir(dir).filter(function (x) { return /^DeepSeek-V4\.1-Flash-(?!1214-).*-00001-of-\d{5}\.gguf$/i.test(x) && x.slice(-of.length) !== of; });
    if (older.length) throw new Error("the older DeepSeek files here (" + older[0].replace(/-\d{5}-of-.*$/, "") + ", " + (+/-of-(\d{5})/.exec(older[0])[1]) +
        " parts) use the older table " + f.dest.split("/").pop() + ", which these files cannot use: delete that model first, then download this one again");
    return listed(f, true);         /* the old one stays until the new one is here */
}

try {
    job.state = "running";
    job.started = Date.now();
    save();
    var src = job.source, o = { category: "gen", progress: progress };
    if (job.dir) o.dest = job.dir;              /* Studio's own folder for models (an existing one: files keep their names) */
    var files = {};
    job.step = "model";
    if (job.files) {
        /* MoMoE's list, or Studio's own weights: each file from its pinned revision, its size and SHA-256 checked */
        var parts = job.files.filter(function (f) { return f.role === "model"; }).map(function (f) { return f.dest; });
        /* the table first: when it cannot be used, that is known before the model is fetched */
        job.files.filter(function (f) { return f.role === "table"; }).concat(job.files.filter(function (f) { return f.role !== "table"; })).forEach(function (f) {
            job.step = f.role === "model" ? "model" : f.role === "mmproj" ? "projector" : f.role;
            var got = f.keep ? f.dest : f.role === "table" ? tableFor(f, parts) : listed(f, f.replace);
            if (f.role === "model") { if (!files.model) files.model = got; }
            else if (f.role === "table") files.table = got;
            else if (f.role === "mmproj") files.mmproj = got;
            else if (f.role === "draft") files.draft = { file: got, kind: f.kind || "mtp" };
        });
        job.quant = quantOf(files.model);
    } else if (/^https?:\/\//i.test(src)) {
        files.model = models.url(src, job.dir ? Object.assign({}, o, { dest: job.dir + "/" + src.replace(/[?#].*$/, "").split("/").pop() }) : o);
    } else {
        var mo = Object.assign({}, o, { format: "gguf" });
        if (job.quant) mo.quant = job.quant;
        files.model = models.get(src, mo);
    }
    if (job.mmproj && !job.files && !/^https?:/i.test(src)) {
        job.step = "projector";
        files.mmproj = models.mmprojGet(src, Object.assign({}, o, { quant: job.mmproj === true ? undefined : job.mmproj }));
    }
    if (job.draft && !job.files && !/^https?:/i.test(src)) {
        job.step = "draft";
        var dopts = Object.assign({}, o, { kind: job.draft.kind });
        if (job.draft.quant) dopts.quant = job.draft.quant;
        files.draft = { file: models.draftGet(src, dopts), kind: job.draft.kind };
    }
    job.files = files;
    if (job.kind === "weights") {               /* one of Studio's own weights files: not a chat model */
        job.state = "done";
        job.finished = Date.now();
        save();
        process.exit(0);
    }
    job.state = "done";
    /* the manifest: this model, with its projector and draft */
    var man = {};
    try { man = JSON.parse(readFile(job.manifest, true)); } catch (e) {}
    man[files.model] = { name: job.name, repo: job.files ? null : /\//.test(src) && !/^https?:/i.test(src) ? src : null,
                         catalog: job.files ? null : /\//.test(src) ? null : src, momoe: job.files ? src.replace(/^momoe:/, "") : undefined,
                         quant: job.quant || quantOf(files.model),
                         mmproj: files.mmproj || null, draft: files.draft || null, table: files.table || undefined, downloaded: Date.now() };
    writeFile(job.manifest + ".tmp", JSON.stringify(man, null, 2));
    rename(job.manifest + ".tmp", job.manifest);
} catch (e) {
    job.state = "error";
    job.error = String(e && e.message || e);
}
job.finished = Date.now();
save();
