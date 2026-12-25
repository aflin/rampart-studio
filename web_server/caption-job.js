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

var job = images.loadJob(String(process.argv[2] || ""));
if (job && job.state === "enhancing") {
    var alive = function () { return images.jobExists(job); };
    var n = job.variety ? images.PREVIEW_COUNT : 1;
    captions.writeAll(job.prompt, n, !!job.variety, job.seed, alive, function (r) {
        if (r.error) { if (alive()) images.fail(job, r.error); return; }
        if (r.canceled || !alive()) return;
        if (job.variety) job.captions = r.captions;
        else job.upsampled = r.captions[0];
        job.enhanced = Date.now();
        var err = images.submit(job, r.captions);
        if (err) images.fail(job, err);
        else if (!alive()) curl.fetch(images.ENGINE + "/cancel", { postJSON: { id: job.id }, maxTime: 10 });
        else { job.state = "queued"; images.saveJob(job); }
    });
}
