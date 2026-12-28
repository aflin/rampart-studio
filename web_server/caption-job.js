/* Rampart Studio: the captions of one Images job, written by pup or the chat model Rampart Studio
   runs (studio.conf PROMPT_ENHANCER), started in the background by lib/studio-captions.js spawn():

     rampart caption-job.js JOB_ID          (RIS_DATA_ROOT: the web server's data folder)

   It writes the job's caption(s), then hands the job to the image engine; or marks it failed.  A
   job deleted meanwhile (canceled) is left alone.  */

rampart.globalize(rampart.utils);
var root = process.scriptPath;
global.serverConf = { serverRoot: root, dataRoot: process.env.RIS_DATA_ROOT || root + "/data" };
global.weightsDir = realPath(root + "/../weights");
var curl = require("rampart-curl");
var images = require(root + "/lib/studio-images.js");
var captions = require(root + "/lib/studio-captions.js");

var turns = require(root + "/lib/studio-gputurns.js");

var job = images.loadJob(String(process.argv[2] || ""));
if (job && job.state === "enhancing") {
    var alive = function () { return images.jobExists(job); };
    var n = job.variety ? images.PREVIEW_COUNT : 1;
    /* the chat model writing them while it takes turns with the engine (lib/studio-gputurns.js): it is
       brought back first if images parked it, and counts as busy meanwhile, so no image parks it mid-caption */
    var key = (turns.active() || turns.parked()) && captions.mode() === "chat" ? "cap_" + job.id : null;
    var write = function () {
        captions.writeAll(job.prompt, n, !!job.variety, job.seed, alive, function (r) {
            if (key) turns.chatEnd(key);
            if (r.error) { if (alive()) images.fail(job, r.error); return; }
            if (r.canceled || !alive()) return;
            if (job.variety) job.captions = r.captions;
            else job.upsampled = r.captions[0];
            job.enhanced = Date.now();
            var err = images.submit(job, r.captions);
            if (err) images.fail(job, err);
            else if (!alive()) curl.fetch(images.ENGINE + "/cancel", { postJSON: { id: job.id }, maxTime: 10 });
            else if (job.state !== "waiting") { job.state = "queued"; images.saveJob(job); }   /* waiting: image-turn.js sends it */
        });
    };
    if (!key) write();
    else (function claim() {
        /* busy only once the chat model is back (marked while waiting, a waiting image and this would wait for
           each other); parked again in the moment between, it goes round once more */
        turns.toChat(function (err) {
            if (err) { if (alive()) images.fail(job, "Prompt enhancement could not run: " + err + "."); return; }
            turns.chatBegin(key);
            if (turns.parked()) { turns.chatEnd(key); return claim(); }
            write();
        });
    })();
}
