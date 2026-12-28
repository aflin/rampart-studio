/* Rampart Studio: who writes the Images page's enhanced captions (studio.conf PROMPT_ENHANCER, which
   the Models page also sets; read each time).

     pup    FLUX 3 Image Klein's prompt upsampler, in a llama-server of its own that Rampart Studio
            runs (lib/studio-llamaserver.js .pup; loaded and unloaded on the Models page, on the GPU
            chosen there): the best captions, about 6-7 GB of GPU memory while it is loaded
     chat   the chat model Rampart Studio runs writes them, with pup's system prompt, a checklist and
            three of pup's captions as examples (studio-caption-examples.json): no memory of its
            own; only while that model runs
     none   no enhancement: prompts go to the image model as written

   status(): {mode, ready, why}, whether "Enhance prompt" can be used now.
   spawn(job): writes the job's captions in the background (../caption-job.js: a request waits
   for its own callbacks and has a time limit, and captions take seconds), which then hands the
   job to the image engine or fails it.  writeAll(): what that script calls.  */

rampart.globalize(rampart.utils);
var curl = require("rampart-curl");

var lib = process.scriptPath + "/lib/";
var llama = require(lib + "studio-llamaserver.js");

var MAX_TOKENS = 1200;
var PUP_MODEL = "flux-3-image-klein-pup/flux-3-image-klein-pup-Q4_K_M.gguf";

function mode() {
    var m = llama.confValue("PROMPT_ENHANCER") || process.env.RIS_PROMPT_ENHANCER || "pup";
    m = /^(pup|chat|none)$/.test(m) ? m : "pup";
    /* the chat model and the engine taking turns on one GPU (studio-gputurns.js): no third model, the chat
       model writes them */
    if (m === "pup" && require(lib + "studio-gputurns.js").active()) m = "chat";
    return m;
}

/* pup's model file (installed with the weights) */
function pupModel() {
    return weightsDir + "/" + PUP_MODEL;
}

var t2i = null, chatSystem = null, shots = null;
function prompts() {
    if (t2i) return;
    t2i = JSON.parse(readFile(weightsDir + "/flux-3-image-klein-pup/system_prompts.json", true)).t2i;
    var ex = JSON.parse(readFile(lib + "studio-caption-examples.json", true));
    chatSystem = t2i + "\n\n" + ex.checklist;
    shots = [];
    ex.examples.forEach(function (e) {
        shots.push({ role: "user", content: e.prompt }, { role: "assistant", content: e.caption });
    });
}

/* the server that writes captions in this mode: the llama-server instance, or null */
function server(m) {
    return m === "pup" ? llama.pup : m === "chat" ? llama : null;
}

/* {mode, ready, why}: whether "Enhance prompt" can be used now, and if not, why */
function status() {
    var m = mode();
    if (m === "none") return { mode: m, ready: false, why: "Prompt enhancement is turned off here (the Models page, or studio.conf PROMPT_ENHANCER)." };
    var st = server(m).status();
    if (st.state === "ready") return { mode: m, ready: true, why: "" };
    /* parked for images: it comes back to write them (caption-job.js) */
    if (m === "chat" && st.parked) return { mode: m, ready: true, why: "" };
    var who = m === "pup" ? "the prompt enhancer (FLUX's prompt upsampler)" : "the chat model Rampart Studio runs";
    return { mode: m, ready: false, why: st.state === "loading" ? "Prompt enhancement is loading (" + who + "); try again shortly." :
             "Prompt enhancement uses " + who + ", which is not running (an administrator starts it on the Models page)." };
}

/* a caption as the model wrote it, without any thinking and stray quotes */
function cleanCaption(t) {
    t = String(t || "").replace(/<think>[\s\S]*?<\/think>/g, "").trim();
    if (/^"[\s\S]*"$/.test(t) && t.indexOf('"', 1) === t.length - 1) t = t.slice(1, -1).trim();
    return t;
}

/* n captions for prompt, all asked at once (pup, with several slots, writes them together; the chat
   model, usually with one, in turn); done({captions} | {error} | {canceled}).  Run in caption-job.js
   (a script of its own: its threads' callbacks run once its top level has finished).
   alive() is asked as each arrives (false: the job was canceled). */
function writeAll(prompt, n, variety, seed, alive, done) {
    prompts();
    var m = mode(), st = status();
    if (!st.ready) return done({ error: st.why });
    var w = server(m).where();
    var headers = ["Content-Type: application/json"];
    if (w.key) headers.push("Authorization: Bearer " + w.key);
    var url = "http://" + w.host + ":" + w.port + "/v1/chat/completions";
    /* one greedy caption, as in BFL's workflow; or sampled ones, one per preview (Variety) */
    var sampling = variety ? { temperature: 0.8, top_k: 40, top_p: 0.9, min_p: 0.05 } : { temperature: 1.0, top_k: 1, top_p: 0.95, min_p: 0 };
    var messages = m === "pup" ? [{ role: "system", content: t2i }, { role: "user", content: prompt }]
                               : [{ role: "system", content: chatSystem }].concat(shots, [{ role: "user", content: prompt }]);
    var out = [], pending = n, finished = false;
    function one(i, res) {
        if (finished) return;
        if (!alive()) { finished = true; return done({ canceled: true }); }
        if (res.status !== 200) {
            var why = res.status ? "the model answered " + res.status : res.errMsg || "the model did not answer";
            try { why = JSON.parse(res.text).error.message || why; } catch (e) {}
            finished = true;
            return done({ error: "Prompt enhancement failed: " + why });
        }
        var text = null;
        try { text = cleanCaption(JSON.parse(res.text).choices[0].message.content); } catch (e) {}
        if (!text) { finished = true; return done({ error: "Prompt enhancement failed: the model returned no caption" }); }
        out[i] = text;
        if (--pending === 0) { finished = true; done({ captions: out }); }
    }
    /* each in a thread of its own, at the same time: curl's callbacks in one script fetch one after
       another, and a list of URLs shares one request body (each caption has its own seed) */
    for (var i = 0; i < n; i++) (function (i) {
        var body = { messages: messages, max_tokens: MAX_TOKENS, repeat_penalty: 1.0, seed: (seed + i) % 4294967296,
                     chat_template_kwargs: { enable_thinking: false } };
        for (var k in sampling) body[k] = sampling[k];
        new rampart.thread().exec(function (a) {
            var r = require("rampart-curl").fetch(a.opts, a.url);
            return { status: r.status, text: r.text, errMsg: r.errMsg };
        }, { opts: { postJSON: body, headers: headers, "max-time": 600, "connect-timeout": 5 }, url: url }, function (res, err) {
            one(i, res || { status: 0, errMsg: String(err || "no answer") });
        });
    })(i);
}

/* write job's captions in the background (../caption-job.js); -> null, or an error message */
function spawn(job) {
    var st = status();
    if (!st.ready) return st.why;
    var root = process.scriptPath;
    var pid = llama.launch(root, ["env", "RIS_DATA_ROOT=" + serverConf.dataRoot, process.installPath + "/bin/rampart",
                                  root + "/caption-job.js", job.id], "/dev/null");
    return pid ? null : "could not start the caption writer";
}

/* pup's settings for a start on the Models page (or setup's default): its model, 4 captions at once,
   all layers on the GPU, gpu "" = the web server's (studio.conf ENHANCER_GPU) */
function pupConfig(gpu) {
    var old = llama.pup.config() || {};
    return { name: "pup", model: pupModel(), ctx: 4096, parallel: parseInt(process.env.RIS_ENHANCER_SEQS, 10) || old.parallel || 4,
             ngl: "all", cpuMoe: "none", kv: "f16", gpu: gpu === undefined ? (old.gpu || "") : String(gpu), extra: "" };
}

module.exports = { mode: mode, status: status, spawn: spawn, writeAll: writeAll, pupModel: pupModel, pupConfig: pupConfig };
