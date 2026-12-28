/* Rampart Studio: one image's turn on a GPU it shares with the chat model (lib/studio-gputurns.js),
   started by lib/studio-images.js submit() for a job left "waiting":

     rampart image-turn.js JOB_ID          (RIS_DATA_ROOT: the web server's data folder)

   It waits until no chat answer (or caption) is being written with the chat model, parks the chat model,
   and sends the job to the image engine; or fails it.  A job deleted meanwhile (canceled) is left alone. */

rampart.globalize(rampart.utils);
var root = process.scriptPath;
global.serverConf = { serverRoot: root, dataRoot: process.env.RIS_DATA_ROOT || root + "/data" };
global.weightsDir = realPath(root + "/../weights");
var images = require(root + "/lib/studio-images.js");
var turns = require(root + "/lib/studio-gputurns.js");

var WAIT_MAX = 30 * 60000;
var id = String(process.argv[2] || ""), t0 = Date.now();

function finish() { turns.imageDone(id); }

function step() {
    var job = images.loadJob(id);
    if (!job || job.state !== "waiting") return finish();          /* canceled, or sent already */
    if (turns.chatBusy() || !turns.toImage()) {
        if (Date.now() - t0 > WAIT_MAX) { images.fail(job, "The chat model kept the GPU too long; please try again."); return finish(); }
        return setTimeout(step, 1000);
    }
    var err = images.submitNow(job, job.pending || [job.prompt]);
    if (err) images.fail(job, err);
    else { job.state = "queued"; delete job.pending; images.saveJob(job); }
    finish();
}

/* a moment first: the caller of submit() saves the job (as "waiting") just after starting this */
if (id) setTimeout(step, 1000);
