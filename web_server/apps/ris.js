/* Rampart Studio's Images API.  Prompts are expanded ("enhanced") by FLUX 3 Image Klein's
   prompt upsampler (pup) or the chat model, each in a llama-server Rampart Studio runs, or not at
   all (studio.conf PROMPT_ENHANCER, set on the Models page; lib/studio-captions.js); the caption
   is then rendered by
   RIS Engine (../../engine, python3r server.py) with the model chosen in Studio (FLUX 3 Image
   Klein or Ming-Image), which steps several users' images together.  Job records, the engine
   and who may see what: lib/studio-images.js.

   The path is protected (auth-conf.js), so req.userAuth is always set; POSTs need the
   X-CSRF-Token header.  Users see and use their own images; administrators everyone's.

   URLs (relative to /apps/ris/):
     me.json        who is signed in, the CSRF token, whether they may switch the model, and
                    enhance: {mode: pup|chat|none, ready, why} (whether Enhance prompt works now)
     settings.json  administrators: GET -> {imageModelSwitch, maxMp, allSizes, cardFree, fits}; POST {imageModelSwitch, maxMp}
     generate.json  POST {prompt, mode: preview|full, aspect, size, upsample, variety, seed, model?} -> {id, seed}
                    preview: 4 images at ~256x256, from one caption or (variety) one caption each
     upscale.json   POST {id, index, size, prompt?, change?, model?} -> {id}; re-renders image
                    `index` of job `id` larger (prompt: a description, for images without a
                    caption, e.g. uploads).  change: how much it may change, the noise level the
                    image starts from (0.2-0.97; default by kind), or "reference": drawn afresh
                    from the image as a reference (models that can edit)
     edit.json      POST {id, index, prompt, size, seed?, box?, model?} -> {id}; image `index` of
                    job `id` changed as the prompt says, at `size` MP in its shape; with box
                    [x, y, w, h] (image pixels) only that part changes, edited at `size` MP, and
                    the result is the whole image at its own size (margin?, pin?: see engine/server.py)
     upload.json    POST the image file itself (Content-Type image/*) ?name= -> the new
                    "upload" job, whose image can then be upscaled or edited
     status.json    ?id=  -> {state: enhancing|queued|running|done|error, ...}
     gallery.json   ?limit=&all=  -> {images: [...]}, newest first; all=1 (administrators): everyone's
     image.png      ?f=&j=  -> image f of job j
     delete.json    POST {id}
     cancel.json    POST {id}; stops a job that is not done yet and deletes it
     models.json    the models installed, which is loaded, which is being loaded
     load.json      POST {model}: switch to it (administrators, or everyone if allowed)

   `model` is honoured only for those who may switch models: a job naming another model than the
   loaded one makes the engine switch to it, for everyone.
*/

rampart.globalize(rampart.utils);
var curl = require("rampart-curl");

var lib = process.scriptPath + "/lib/";
var images = require(lib + "studio-images.js");
var store = require(lib + "studio-store.js");

var ENGINE = images.ENGINE, ASPECTS = images.ASPECTS;
var dims = images.dims, jobRatio = images.jobRatio, uuid4 = images.uuid4;
var loadJob = images.loadJob, saveJob = images.saveJob, jobFiles = images.jobFiles;
var submit = images.submit, fail = images.fail;

var captions = require(lib + "studio-captions.js");

/* ---- the signed-in user ---- */

function user(req) {
    return req.userAuth;
}

function isAdmin(req) {
    return images.isAdmin(req.userAuth);
}

/* may this user switch the image model (for everyone)? */
function maySwitch(req) {
    return isAdmin(req) || !!store.settings().imageModelSwitch;
}

/* the model a request may name: its own if the user may switch, else none (the loaded one) */
function requestModel(req, p) {
    return maySwitch(req) ? images.modelName(p.model) : null;
}

/* job `id` if this user may use it, else null */
function usableJob(req, id) {
    var job = loadJob(id || "");
    return images.mayAccess(user(req), job) ? job : null;
}

function body(req) {
    var c = req.postData && req.postData.content;
    return c && typeof c === "object" ? c : {};
}

function me(req) {
    var u = user(req);
    return {json: {user: u.username, admin: isAdmin(req), csrf: u.csrfToken, maySwitch: maySwitch(req),
                   enhance: captions.status(), sizes: images.sizes(),
                   /* the Memory page's link: memory offered here and on for this user */
                   memory: store.settings().memory !== false && store.userRec(u.username).memory.on}};
}

function llama() { return require(process.scriptPath + "/lib/studio-llamaserver.js"); }

/* the largest size offered.  Above 4 MP an engine on a card with memory of its own keeps more of it free (--max-mp,
   studio.sh), so there it starts again when that changes; where the GPU shares the system's memory it need not.
   -> an error or undefined */
function setMaxMp(size) {
    var old = images.maxMp(), mp = images.SIZES[size];
    if (!mp) return "sizes: " + Object.keys(images.SIZES).join(", ");
    if (mp === old) return;
    var again = llama().memory().kind === "discrete" && Math.max(4, mp) !== Math.max(4, old);
    if (again) {
        var info = images.engineInfo();
        if (!info.error && (info.active || info.queued)) return "Images are being made: try again when they are done (the image engine has to start again).";
    }
    llama().confSet("IMAGE_MAX_MP", String(mp), "the largest images offered, in megapixels (the Images page's Settings)");
    if (again) {
        var root = process.scriptPath + "/..";
        if (!llama().launch(root, ["./studio.sh", "engine-restart"], root + "/engine/restart.log")) return "Saved, but the image engine could not be restarted.";
    }
}

function settings(req) {
    if (!isAdmin(req)) return {status: 400, json: {error: "Administrators only."}};
    var s = store.settings();
    if (req.method === "POST") {
        var p = body(req);
        if (p.imageModelSwitch !== undefined) s.imageModelSwitch = !!p.imageModelSwitch;
        store.saveSettings(s);
        if (p.maxMp !== undefined) {
            var err = setMaxMp(String(p.maxMp));
            if (err) return {status: 409, json: {error: err}};
        }
    }
    var info = images.engineInfo();
    return {json: {imageModelSwitch: !!s.imageModelSwitch, maxMp: images.maxMp(), allSizes: Object.keys(images.SIZES),
                   ownMemory: llama().memory().kind === "discrete",
                   /* on a card with memory of its own: GB free for the image model, and {model: {size: ok|no}} */
                   cardFree: info.card_free || null, fits: info.fits || null}};
}

/* ---- making images ---- */

var PREVIEW_MP = images.PREVIEW_MP, PREVIEW_COUNT = images.PREVIEW_COUNT;

function generate(req) {
    var p = body(req);
    var prompt = String(p.prompt || "").trim();
    if (!prompt) return {status: 400, json: {error: "Enter a prompt."}};

    var aspect = ASPECTS[p.aspect] ? p.aspect : "1:1";
    var kind = p.mode === "full" ? "full" : "preview";
    var mp = kind === "preview" ? PREVIEW_MP : images.sizeMp(p.size);
    var wh = dims(aspect, mp);
    var seed = parseInt(p.seed, 10);
    if (isNaN(seed) || seed < 0) seed = images.randomSeed();

    var job = {id: uuid4(), kind: kind, owner: user(req).username, prompt: prompt, aspect: aspect, size: mp,
               width: wh[0], height: wh[1], seed: seed, upsample: !!p.upsample, model: requestModel(req, p),
               created: Date.now(), state: "queued"};
    var reply = {json: {id: job.id, seed: seed, width: wh[0], height: wh[1]}};

    if (!job.upsample) {
        var err = submit(job, [prompt]);
        if (err) return {status: 502, json: {error: err}};
        saveJob(job);
        return reply;
    }

    // Variety: one sampled caption per preview.  Otherwise one greedy caption, as in BFL's workflow.
    // pup batches these with other users' requests; the chat model queues them (lib/studio-captions.js).
    var en = captions.status();
    if (!en.ready) return {status: 409, json: {error: en.why + " Turn Enhance prompt off to use the prompt as written."}};
    job.variety = kind === "preview" && p.variety !== false;
    var n = job.variety ? PREVIEW_COUNT : 1;
    job.state = "enhancing";
    saveJob(job);
    /* written in the background by pup or the chat model, then sent to the engine (caption-job.js) */
    var serr0 = captions.spawn(job);
    if (serr0) fail(job, serr0);
    return reply;
}

/* re-render one image of a finished job at a larger size, starting from it: the image is
   scaled up, noised and denoised from there.  Tested against using it as a reference image,
   which copied the small preview's garbled small objects into the result.  A preview goes to
   1 MP at PREVIEW_INIT_T (0.941 kept the layout and cleaned up small objects; 0.964 and up
   start to change the layout), and on through 1 MP to bigger sizes: straight from 256 px to
   2 MP and up came out blurred.  A 1 MP or bigger image needs less noise: UPSCALE_INIT_T.  An
   uploaded photo less again, UPLOAD_INIT_T, to stay close to it (faces held up to about 0.85;
   going through 1 MP did not help there), with the user's description as the caption.  The
   page's Change slider overrides these. */
var PREVIEW_INIT_T = 0.941, UPSCALE_INIT_T = 0.85, UPLOAD_INIT_T = 0.8;
var MIN_CHANGE = 0.2, MAX_CHANGE = 0.97;
/* Ming-Image redraws far more than Klein from the same noise level (a face comes out a different
   person), so its upscales of uploads and full-size images also show it the image as a reference,
   as an edit does, with this instruction; it keeps the person and the scene. */
var KEEP_INSTRUCTION = "Upscale this image: the same image with sharper, finer detail. Keep every person's " +
    "face, hair, expression, clothes and pose, and everything else in the image, exactly as it is.";
var GENERIC_CAPTION = "A high-quality, detailed photograph.";

/* the caption an image was made from, or "" when there is none (uploads, edits) */
function captionOf(job, index) {
    if (job.captions) return job.captions[index];
    if (job.upsampled) return job.upsampled;
    return job.kind === "preview" || job.kind === "full" ? job.prompt : "";
}

function upscale(req) {
    var p = body(req);
    var parent = usableJob(req, p.id);
    if (!parent || parent.state !== "done") return {status: 404, json: {error: "Unknown image"}};
    var files = jobFiles(parent);
    var src = files[parseInt(p.index, 10) || 0];
    if (!src) return {status: 404, json: {error: "Unknown image"}};

    var mp = images.sizeMp(p.size);
    var ratio = jobRatio(parent);
    var wh = dims(parent.aspect, mp, ratio);
    var index = files.indexOf(src);
    var description = String(p.prompt || "").trim();
    var fromPreview = parent.kind === "preview";
    var model = requestModel(req, p);
    var fromRef = p.change === "reference";
    var initT = +p.change;
    if (fromRef || p.change == null || p.change === "" || !isFinite(initT))
        initT = fromPreview ? PREVIEW_INIT_T : parent.kind === "upload" ? UPLOAD_INIT_T : UPSCALE_INIT_T;
    initT = Math.min(MAX_CHANGE, Math.max(MIN_CHANGE, initT));
    var useRef = fromRef || ((model || images.activeModel()) === "ming" && !fromPreview);
    var caption = useRef ? KEEP_INSTRUCTION + (description ? " The image: " + description : "")
                         : description || captionOf(parent, index) || GENERIC_CAPTION;
    var job = {id: uuid4(), kind: "upscale", owner: user(req).username, parent: parent.id,
               prompt: description || parent.prompt || "", upsampled: caption, upsample: parent.upsample,
               aspect: parent.aspect, ratio: parent.ratio, size: mp, width: wh[0], height: wh[1],
               seed: (parent.seed || 0) + index, model: model, created: Date.now(), state: "queued"};
    if (!fromRef) {
        job.init = src;
        job.initT = initT;
    }
    if (useRef) job.ref = src;
    job.change = fromRef ? "reference" : initT;
    job.fromPreview = fromPreview;   // for the page's time estimates
    job.withRef = useRef;
    if (fromPreview && mp > 1 && !fromRef) {
        job.via = [dims(parent.aspect, 1, ratio)];
        job.viaT = UPSCALE_INIT_T;
    }
    var err = submit(job, [caption]);
    if (err) return {status: 502, json: {error: err}};
    saveJob(job);
    return {json: {id: job.id, seed: job.seed, width: wh[0], height: wh[1]}};
}

/* change image `index` of job `id` as the prompt says.  The prompt goes to the model as
   written: the prompt enhancer cannot see images here (rampart-llamacpp has no vision for
   generation), and BFL's edit prompts are short instructions anyway. */
function edit(req) {
    var p = body(req);
    var parent = usableJob(req, p.id);
    if (!parent || parent.state !== "done") return {status: 404, json: {error: "Unknown image"}};
    var job = images.createEdit({owner: user(req).username, parent: parent, index: p.index, prompt: p.prompt,
                                 size: p.size, seed: p.seed, model: requestModel(req, p),
                                 box: p.box, margin: p.margin, pin: p.pin});
    if (job.error) return {status: /^Unknown|^Describe/.test(job.error) ? 400 : 502, json: {error: job.error}};
    return {json: {id: job.id, seed: job.seed, width: job.width, height: job.height}};
}

var MAX_UPLOAD = 40 * 1024 * 1024;

/* an uploaded image: written to the image dir as upload_<uuid>; the engine checks it, applies its
   EXIF rotation, scales it to at most 4 MP (or the largest size offered) and stores it as an img_NNNNN_.png */
function upload(req) {
    var data = req.body;
    if (!data || !data.length) return {status: 400, json: {error: "No image received."}};
    if (data.length > MAX_UPLOAD) return {status: 413, json: {error: "The image is too large (at most 40 MB)."}};
    if (!/^image\//.test(req.postData["Content-Type"] || "")) return {status: 415, json: {error: "That is not an image file."}};
    var job = images.importImage(user(req).username, data, req.query.name);
    if (job.error) return {status: job.status || 502, json: {error: job.error}};
    return {json: job};
}

/* ---- looking at them ---- */

function status(req) {
    var job = usableJob(req, req.query.id);
    if (!job) return {status: 404, json: {error: "Unknown job"}};
    var r = images.refresh(job);
    return r.error && !r.state ? {status: 502, json: {error: r.error}} : {json: r};     /* (a failed job has both) */
}

/* the user's images, or (administrators, all=1) everyone's, each with its owner */
function gallery(req) {
    var limit = parseInt(req.query.limit, 10) || 60;
    var everyone = isAdmin(req) && req.query.all === "1";
    var legacy = images.legacyOwner(), me = user(req).username, out = [];
    images.allJobs().forEach(function (j) {
        j.owner = images.ownerOf(j, legacy);
        if (everyone || j.owner === me) out.push(j);
    });
    return {json: {images: out.slice(0, limit), all: everyone}};
}

function image(req) {
    var f = req.query.f || "", job = usableJob(req, req.query.j);
    if (!job || !images.isImageName(f) || jobFiles(job).indexOf(f) < 0 || !stat(images.imageDir + "/" + f))
        return {status: 404, txt: "Not found"};
    return {png: "@" + images.imageDir + "/" + f, headers: {"Cache-Control": "private, max-age=31536000, immutable"}};
}

function del(req) {
    var job = usableJob(req, body(req).id);
    if (!job) return {status: 404, json: {error: "Unknown job"}};
    images.removeImages(jobFiles(job));
    images.removeJob(job);
    return {json: {ok: true}};
}

/* stop a job that is not done: in the engine, or before it gets there (an enhancement still
   running sees the job gone and does not submit it); the job and any images it already finished
   (a preview set can be part done) are deleted */
function cancel(req) {
    var job = usableJob(req, body(req).id);
    if (!job) return {status: 404, json: {error: "Unknown job"}};
    if (job.state === "done") return {status: 409, json: {error: "Already done"}};
    images.cancelJob(job);
    return {json: {ok: true}};
}

/* ---- the model ---- */

/* Studio's model choice: the engine loads it as soon as it is free, and new jobs then use it */
function loadModel(req) {
    if (!maySwitch(req)) return {status: 400, json: {error: "Only administrators can switch the image model."}};
    var name = images.modelName(body(req).model);
    if (!name) return {status: 400, json: {error: "No model given."}};
    var res = curl.fetch(ENGINE + "/load", {postJSON: {model: name}, maxTime: 10});
    var r = {};
    try { r = JSON.parse(res.text); } catch (e) {}
    if (res.status !== 200) return {status: res.status ? 400 : 502, json: {error: r.error || images.engineError(res, "The image engine is not answering.")}};
    return {json: {ok: true}};
}

/* the models the engine has installed, which is loaded, and which is being loaded */
function models(req) {
    var info = images.engineInfo();
    if (info.error) return {status: 502, json: {error: info.error}};
    return {json: {models: info.models || [], current: info.current || null, wanted: info.wanted || null,
                   loading: info.loading || null, maySwitch: maySwitch(req)}};
}

function page(req) {
    return {html: "@" + serverConf.htmlRoot + "/studio/index.html"};
}

module.exports = {
    "/":              page,
    "/index.html":    page,
    "/me.json":       me,
    "/settings.json": settings,
    "/generate.json": generate,
    "/upscale.json":  upscale,
    "/edit.json":     edit,
    "/upload.json":   upload,
    "/status.json":   status,
    "/gallery.json":  gallery,
    "/image.png":     image,
    "/delete.json":   del,
    "/cancel.json":   cancel,
    "/models.json":   models,
    "/load.json":     loadModel
};
