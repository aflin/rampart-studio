/* Rampart Studio's memory, in the background (RIS_DATA_ROOT: the web server's data folder):

     rampart memory-job.js index USER
        index a user's conversations kept on the server, when they turn on "Search my past conversations"
        (wsapps/llmchat.js memory_set).  Progress in data/memory/jobs/<user's key>.json: {state:
        running|done|error, done, total, started, finished, error}.  Chats saved meanwhile are indexed by
        lib/studio-store.js as usual; indexing one twice only rewrites its last exchange.

     rampart memory-job.js learn
        read chats once they have been idle a while (RIS_MEMORY_IDLE seconds, default 300), for what is
        worth remembering and a summary (lib/studio-memorylearn.js).  lib/studio-store.js puts a chat in
        data/memory/queue/ when it is saved and starts this if it is not running; it ends when there has
        been nothing to read for a few minutes.  One line per chat read in data/memory/learn.log. */

rampart.globalize(rampart.utils);
var root = process.scriptPath;
global.serverConf = { serverRoot: root, dataRoot: process.env.RIS_DATA_ROOT || root + "/data" };
var store = require(root + "/lib/studio-store.js");
var mem = require(root + "/lib/studio-memory.js");

var what = process.argv[2], user = String(process.argv[3] || "");
if (what === "learn") learner();
else if (what !== "index" || !user) { fprintf(stderr, "usage: rampart memory-job.js index USER | learn\n"); process.exit(1); }
else index();

function learner() {
    var IDLE = (+process.env.RIS_MEMORY_IDLE || 300) * 1000;
    var QUIET = Math.min(60000, IDLE / 2);       /* and the user has saved no chat for this long */
    var TICK = Math.max(2000, Math.min(20000, IDLE / 4)), EMPTY_TICKS = Math.ceil(180000 / TICK);
    var pidFile = mem.DIR + "/learn.pid", logFile = mem.DIR + "/learn.log";
    var learn = require(root + "/lib/studio-memorylearn.js").learn;
    var other = mem.learnerPid();
    if (other && other !== process.getpid()) process.exit(0);
    mkdir(mem.DIR);
    writeFile(pidFile, String(process.getpid()));
    sleep(0.5);                                   /* two started at once: the last one to write stays */
    if (mem.learnerPid() !== process.getpid()) process.exit(0);

    var failures = {}, empty = 0, busy = false;
    function log(e, msg) {
        try { fprintf(logFile, true, "%s %s %s: %s\n", new Date().toISOString(), e.user, e.conv, msg); } catch (x) {}
    }
    function quit() {
        try { if (parseInt(readFile(pidFile, true), 10) === process.getpid()) rmFile(pidFile); } catch (x) {}
        process.exit(0);
    }
    function settingsFor(e) {
        var s = store.settings(), m = store.userRec(e.user).memory;
        if (s.memory === false || !s.memoryReader || !m.on || !m.readChats) return null;
        return { memories: true, summary: !!m.searchConvs && s.storage === "server" };
    }
    function next(list) {
        var now = Date.now(), last = {};
        list.forEach(function (e) { last[e.user] = Math.max(last[e.user] || 0, e.touched); });
        for (var i = 0; i < list.length; i++) {
            var e = list[i], f = failures[e.file];
            if (now - e.touched < IDLE || now - last[e.user] < QUIET) continue;
            if (f && f.touched === e.touched && now < f.retryAt) continue;
            return e;
        }
        return null;
    }
    /* still the reader?  Another one named in the pid file (started after this one lost it, e.g. the data folder was
       cleared): it reads, this one ends.  No pid file: this one's again. */
    function stillMe() {
        var now = mem.learnerPid();
        if (now === process.getpid()) return true;
        if (now) return false;
        try { mkdir(mem.DIR); writeFile(pidFile, String(process.getpid())); } catch (x) {}
        return true;
    }
    function tick() {
        if (busy) return setTimeout(tick, TICK);
        if (!stillMe()) process.exit(0);
        var list = mem.queued();
        if (!list.length) { if (++empty >= EMPTY_TICKS) return quit(); return setTimeout(tick, TICK); }
        empty = 0;
        var e = next(list);
        if (!e) return setTimeout(tick, TICK);
        /* the chat model parked for images (lib/studio-gputurns.js): not brought back for this; later */
        if (require(root + "/lib/studio-gputurns.js").parked()) return setTimeout(tick, TICK);
        var o = settingsFor(e), conv = o && store.load(e.user, e.conv);
        if (!o || !conv || conv.incognito || conv.memory === false) { mem.dequeue(e); return setTimeout(tick, 1); }
        busy = true;
        try {
            /* asked again before anything is written, for the model takes a while: the chat may be deleted by then, Memory
               turned off (for it, or altogether), or everything forgotten; each takes its queue entry away or turns o off */
            o.still = function () {
                var c = stat(e.file) && store.load(e.user, e.conv);
                return c && c.memory !== false && !c.incognito ? settingsFor(e) : null;
            };
            learn(e.user, e.admin, conv, o, function (err, r) {
                busy = false;
                if (err) {
                    var f = failures[e.file] = failures[e.file] && failures[e.file].touched === e.touched ?
                        failures[e.file] : { touched: e.touched, n: 0 };
                    f.n++; f.retryAt = Date.now() + 600000;
                    log(e, "not read (" + f.n + "): " + err);
                    if (!r || !r.retry || f.n >= 3) { mem.dequeue(e); delete failures[e.file]; }
                } else {
                    delete failures[e.file];
                    log(e, r.skipped ? "skipped: " + r.skipped : r.saved.length + " saved, " + r.updated.length + " updated" +
                        (r.left ? ", " + r.left + " private left out" : "") + (r.summary ? ", summary" : ""));
                    mem.dequeue(e);
                }
                setTimeout(tick, 1);
            });
        } catch (x) {
            busy = false;
            log(e, "failed: " + x.message);
            mem.dequeue(e);
            setTimeout(tick, 1);
        }
    }
    tick();
}

function index() {
    var dir = serverConf.dataRoot + "/memory/jobs", file = dir + "/" + mem.tables(user).m.slice(2) + ".json";
    mkdir(dir);
    var job = { user: user, state: "running", done: 0, total: 0, started: Date.now() };
    function save() { writeFile(file + ".tmp", JSON.stringify(job)); rename(file + ".tmp", file); }
    try {
        var list = store.list(user);
        job.total = list.length;
        save();
        list.forEach(function (m, i) {
            if (!store.indexes(user, null)) throw new Error("turned off meanwhile");   /* stop if the user turned it off */
            var c = store.load(user, m.id);
            if (c && store.indexes(user, c)) mem.indexConversation(user, c);           /* not one with Memory off */
            job.done = i + 1;
            if (i % 10 === 9) save();
        });
        job.state = "done";
    } catch (e) {
        job.state = "error";
        job.error = String(e && e.message || e);
    }
    job.finished = Date.now();
    save();
}
