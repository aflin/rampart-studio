/* Rampart for other systems, for single-file bundles (the chat's bundle_app tool, lib/studio-sandboxtools.js): the
   published builds' executables and modules, from rampart.dev, kept in data/rampart-builds/<release>/<platform>/
   {bin,modules}.  Only what a bundle needs is fetched, each file checked against the SHA-256 in the platform's manifest.
   A sandbox sees that folder read-only.

   get() runs it as a process of its own, so a download does not hold the server up:
     rampart studio-rampart-builds.js CACHE PLATFORM[,PLATFORM...] MODULE[,MODULE...]
   -> one line of JSON: {release, platforms: {platform: {dir, exe, files: [paths under dir, for the bundle's root]}}}
      or {error} */

rampart.globalize(rampart.utils);

var SITE = "https://rampart.dev/downloads/";
/* the names the tool offers -> the published builds.  Linux: the ones for the oldest C library, which run on newer too */
var PLATFORMS = { "macos-arm64": "macos_big_sur-arm64", "macos-x86_64": "macos_big_sur-x86_64",
                  "linux-x86_64": "linux-2_17-x86_64", "linux-arm64": "linux-2_17-arm64", "linux-armv7l": "linux-2_28-armv7l",
                  "windows-x86_64": "windows-x86_64", "freebsd-x86_64": "FreeBSD-14" };
/* modules that are more than files beside the program (a Python installation, GPU libraries, a compiler) */
var NOT_BUNDLED = /^rampart-(python|cmodule|langtools|faiss|llamacpp|clip|onnx|ocr|sentencepiece)/;
/* what a module loads when it runs, where neither the manifest nor its own source says so */
var ALSO = { "rampart-webserver": ["rampart-server", "rampart-curl"], "rampart-totext": ["rampart-cmark", "rampart-html"] };

function q(s) { return "'" + String(s).replace(/'/g, "'\\''") + "'"; }

function download(url, file, sha, size) {
    var tmp = file + "." + process.getpid();
    var r = shell("curl -fsSL --proto =https --connect-timeout 15 --max-time 600 -o " + q(tmp) + " " + q(url), { timeout: 610000 });
    if (r.exitStatus !== 0) { shell("rm -f " + q(tmp)); throw new Error("could not download " + url + ": " + r.stderr.trim().slice(0, 200)); }
    if (sha && (stat(tmp).size !== size || require("rampart-crypto").sha256(readFile(tmp)) !== sha)) {
        rmFile(tmp);
        throw new Error(url + " is not the file its manifest lists (checksum)");
    }
    rename(tmp, file);
}

function manifest(cache, build) {
    var f = cache + "/" + build + ".json";
    try { download(SITE + "latest/" + build + "/manifest.json", f); }
    catch (e) { if (!stat(f)) throw e; }                    /* offline: the last one */
    var m = JSON.parse(readFile(f, true));
    if (!/^[0-9.]+$/.test(m.release) || String(m.base).indexOf(SITE) !== 0) throw new Error("unexpected manifest for " + build);
    return m;
}

function platform(cache, name, wanted) {
    var build = PLATFORMS[name];
    if (!build) throw new Error("no Rampart build for " + name);
    var m = manifest(cache, build), dir = cache + "/" + m.release + "/" + build, comps = m.components, owner = {}, k;
    for (k in comps) ((comps[k].entry || {}).files || []).forEach(function (f) {
        var n = /^modules\/([^\/]+)\.(so|js)$/.exec(f);
        if (n && !owner[n[1]]) owner[n[1]] = k;
    });
    mkdir(dir + "/got");
    function fetch(c, only) {
        var x = comps[c], mark, url;
        if (!x || !/^[A-Za-z0-9._-]+$/.test(x.file)) throw new Error("no " + c + " for " + name);
        mark = dir + "/got/" + x.file;
        if (stat(mark)) return;
        url = m.base + "/files/" + x.file;
        if (/\.tar\.gz$/.test(x.file)) {
            var tgz = dir + "/" + process.getpid() + ".tar.gz";
            download(url, tgz, x.sha256, x.size);
            var r = shell("tar xzf " + q(tgz) + " -C " + q(dir) + (only ? " " + q(only) : ""));
            rmFile(tgz);
            if (r.exitStatus !== 0) throw new Error("could not unpack " + x.file + ": " + r.stderr.slice(0, 200));
        } else {                                            /* one module, as it is */
            mkdir(dir + "/modules");
            download(url, dir + "/" + x.entry.files[0], x.sha256, x.size);
        }
        writeFile(mark, "");
    }
    var exe = "bin/rampart" + (/^windows/.test(name) ? ".exe" : ""), files = [], done = {}, queue = wanted.slice();
    fetch("rampart");
    while (queue.length) {
        var mod = queue.shift(), c = owner[mod];
        if (done[mod]) continue;
        done[mod] = true;
        if (!c || NOT_BUNDLED.test(mod)) throw new Error(mod + (c ? " cannot go in a single-file bundle" : ": no such module for " + name));
        fetch(c);
        queue = queue.concat(comps[c].entry.deps || [], ALSO[mod] || []);
        comps[c].entry.files.forEach(function (f) {
            if (!/^modules\/[^\/]+$/.test(f) || files.indexOf(f) >= 0 || !stat(dir + "/" + f)) return;
            files.push(f);
            if (/\.js$/.test(f)) {
                /* (not comments; the web server's own on-demand ones are in ALSO) */
                if (mod !== "rampart-webserver")
                    readFile(dir + "/" + f, true).replace(/\/\*[\s\S]*?\*\//g, "")
                        .replace(/require\s*\(\s*["'](rampart-[A-Za-z0-9_-]+)(?:\.js|\.so)?["']\s*\)/g, function (x, n) {
                            if (owner[n] && !NOT_BUNDLED.test(n)) queue.push(n); });
            } else if (shell("grep -qa 'rampart-crypto\\.so' " + q(dir + "/" + f)).exitStatus === 0) queue.push("rampart-crypto");
        });
        if (mod === "rampart-sql") {                        /* and its lock server */
            var lock = "bin/texislockd" + (/^windows/.test(name) ? ".exe" : "");
            fetch("texis-tools", lock);
            files.push(lock);
        }
    }
    return { release: m.release, dir: m.release + "/" + build, exe: exe, files: files };
}

/* -> done({release, platforms} or {error}) */
function get(cache, names, modules, done) {
    var out = "", p, over = false;
    function end(r) { if (!over) { over = true; done(r); } }
    try {
        mkdir(cache);
        p = forkpipe(process.installPath + "/bin/rampart", { args: [process.scriptPath + "/lib/studio-rampart-builds.js", cache,
                     names.join(","), modules.join(",") || "-"], stderr: "pipe" });
    } catch (e) { return end({ error: e.message }); }
    p.on("data", function () { var l; while ((l = this.readLine()) !== undefined) out += l; });
    p.on("close", function () {
        var r;
        try { r = JSON.parse(out); } catch (e) { r = { error: "Rampart's files could not be fetched" }; }
        end(r);
    });
}

if (module && module.exports)
    module.exports = { get: get, PLATFORMS: PLATFORMS, NOT_BUNDLED: NOT_BUNDLED };
else {
    var res = { platforms: {} };
    try {
        process.argv[3].split(",").forEach(function (n) {
            res.platforms[n] = platform(process.argv[2], n, process.argv[4].split(",").filter(function (x) { return /^rampart-|^babel/.test(x); }));
            res.release = res.platforms[n].release;
        });
    } catch (e) { res = { error: e.message }; }
    printf("%J\n", res);
}
