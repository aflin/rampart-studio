/* The chat's code tools, run in this chat's sandbox (lib/studio-sandbox.js), in the manner of a
   coding agent's:

     run_command  a bash command in the sandbox's home; asks the user first (unless the
                  administrator turned that off, or the user chose "Always in this chat")
     read_file    a text file with line numbers, or a range of its lines
     write_file   a file, written whole
     edit_file    an exact piece of text in a file replaced (it must occur once, or replace_all)
     list_files   the files matching a glob pattern
     search       the lines matching a regular expression, with their files and line numbers
     request_internet  hosts the sandbox may reach (through its proxy, lib/studio-netproxy.py), for
                  this chat: always asks the user (these hosts, all hosts, or no); offered when the
                  administrator set Internet access to "ask"

     bundle_app   a Rampart app in the sandbox made into one executable file, for this and other systems:
                  studio-rampart-builds.js fetches Rampart for them (outside, from rampart.dev),
                  studio-bundle.py puts it together (inside)

   Only run_command asks: the others run nothing of the model's.  Their paths, patterns and text
   never pass through a shell: read, edit and list are done by lib/studio-sandbox-fs.js, run by
   rampart inside the sandbox; search hands grep its pattern in a file.

   Offered when the administrator has turned the sandbox on for this user, bubblewrap works here,
   and the user has Code switched on.  Files a command creates or changes go back to the page as
   `files' ({path, size, url, image}): images are shown, the rest offered as downloads, all through
   /apps/chat/sandbox-file, for this user only.
*/

rampart.globalize(rampart.utils);

var lib = process.scriptPath + "/lib/";
var sandbox = require(lib + "studio-sandbox.js");
var builds = require(lib + "studio-rampart-builds.js");

var MODEL_HEAD = 12000, MODEL_TAIL = 6000;     /* characters of output the model gets */
var SEARCH_MAX = 200;                          /* matching lines search returns */
var PICTURE_MAX = 3 * 1024 * 1024;             /* bytes of an image read_file shows the model */
var IMAGE = /\.(png|jpe?g|gif|webp)$/i;
var FS_HELPER = readFile(lib + "studio-sandbox-fs.js", true);

/* what the model is told of the browser in the sandbox, to try its web pages with */
function browserText() {
    var l = sandbox.browsers().map(function (b) { return b.name; }), ff = l.filter(function (n) { return /^firefox/.test(n); });
    var chrome = l.filter(function (n) { return !/^firefox/.test(n); })[0];
    var look = " Then look at the picture with read_file, if you can see images. A page that is only fetched with curl is not tested. ";
    if (chrome && stat(process.modulesPath + "/rampart-chromeview.js"))
        return "Try the web pages you make in the browser that is here, " + chrome + ", with the rampart-chromeview module (Puppeteer's " +
               "methods, but synchronous: read its documentation): var b = require('rampart-chromeview').launch({headless: true}), " +
               "p = b.newPage(); p.goto(url); type and click as a user would, check the result, and rampart.utils.fprintf(file, '%s', " +
               "p.screenshot()) in the home; b.close()." + look;
    if (ff.length) return "The browser here, " + ff[0] + ", can take a picture of a web page you made: " + ff[0] +
                          " --headless --screenshot FILE URL (FILE a full path in the home)." + look;
    return "There is no web browser here. ";
}

function definitions(user, conv) {
    var s = sandbox.settings(), home = sandbox.homeInside(user.username, conv || "x"), mac = sandbox.platform() === "macos";
    var where = (mac ?
        "This chat's sandbox runs on macOS (a Seatbelt sandbox on the server, not a machine of its own), home " + home +
        " (kept between commands, for this chat only), with bash 3.2 and macOS's (BSD) command-line tools (e.g. sed -i '' " +
        "...), Xcode's clang/clang++, make, git and python3, and rampart (rampart file.js, with its modules, and python3r). " +
        "Not available here: rampart-lmdb" + (sandbox.macLockSocket(user.username, conv || "x") ? "" : " and rampart-sql") + ", and ps. " +
        "Programs may not open ports: a server must use one " +
        "of the listening sockets passed in on 127.0.0.1, open file descriptors 3 and up ($LISTEN_FDS of them; " +
        "their ports, in order, are in $LISTEN_PORTS): with rampart-server, server.start({bind: \"fd:3\", ...}) " +
        "serves on the first port ($LISTEN_PORTS's first word; fd:4 the second); with rampart's standard web_server " +
        "layout, set bindFd: 3, port: false and daemon: false in web_server_conf.js and run it with start_process " +
        "(rampart web_server_conf.js); in Python socket.socket(fileno=3). " +
        "Commands can reach those ports only, e.g. curl http://127.0.0.1:${LISTEN_PORTS%% *}/. A unix socket in " +
        "the home also works (bind: \"unix:" + home + "/app.sock\"; curl --unix-socket). " :
        "This chat's sandbox is a Linux machine of its own, home " + home + " (kept between commands, " +
        "for this chat only), with bash and the usual command-line tools, gcc/g++, make, python3 and rampart " +
        "(rampart file.js, with its modules, and python3r), plus whatever else is installed on the server. ") +
        (s.net === "ask" ?
         "It has no direct network. Internet access goes through a proxy, to the hosts the user allows for this " +
         "chat only: ask with request_internet before using a host (APIs, pip, npm, git, downloads), or when a " +
         "request is refused (HTTP 403 from the proxy, or curl's 'CONNECT tunnel failed, response 403'). " +
         "http_proxy/https_proxy are set in the environment and curl, pip, git, Python and rampart-curl use them " +
         "by themselves: never write a proxy setting or address into code or files (they would break the code " +
         "anywhere else); Node's built-in fetch ignores the proxy. Private and local network addresses are " +
         "never reachable. " :
         "It has no network: nothing can be downloaded or installed (no pip, npm or curl to the internet), and " +
         "modules that call internet services (e.g. rampart-almanac's weather, rampart-curl to outside hosts) " +
         "cannot reach them here: write such code and test it with sample data. ") +
        "Each command may run " + s.timeout + " s and use " + s.memory + " MB of memory; the sandbox holds " +
        s.disk + " MB. Files saved there are shown to the user (images inline, others as downloads). " +
        browserText() + "The user cannot open a server that runs in the sandbox: its localhost is not theirs, so never give them its " +
        "address as the place to open an app. To hand an app over, offer its folder with show_files (and for a Rampart " +
        "app, ask or offer to make a single file with bundle_app) and say how to start it and what address it then has.";
    var path = { type: "string", description: "A path relative to " + home + ", or absolute within it." };
    var readPath = { type: "string", description: "A path relative to " + home + ", or absolute within it or within " +
                     (sandbox.tmpInside() ? "/tmp or " : "") + sandbox.rampartInside() + " (Rampart's own files)." };
    function tool(name, description, properties, required) {
        return { type: "function", function: { name: name, description: description,
                 parameters: { type: "object", properties: properties, required: required } } };
    }
    var net = s.net === "ask" ? [tool("request_internet", "Ask the user to let the sandbox reach internet hosts, " +
             "for the rest of this chat (through its proxy: see run_command). The user sees the hosts and your reason " +
             "and may allow these hosts, all hosts, or neither. Ask for exact host names (e.g. api.open-meteo.com, " +
             "pypi.org and files.pythonhosted.org for pip), all you will need at once, and say why.",
             { hosts: { type: "array", items: { type: "string" }, description: "Host names, e.g. [\"api.open-meteo.com\"]; " +
                        "*.example.com for all of a domain." },
               reason: { type: "string", description: "Why, in a sentence the user will read." } },
             ["hosts", "reason"])] : [];
    return net.concat([
        tool("run_command", "Run a bash command in the sandbox and get its output (stdout and stderr together) and " +
             "exit code: build, run and test code, use git, inspect the system. The user is asked first, so prefer " +
             "read_file, list_files and search for looking at files, and write_file and edit_file for changing them. It waits " +
             "for the command and all it started: run a server with start_process, not here. " +
             where,
             { command: { type: "string", description: "The bash command or script to run, in " + home + "." },
               timeout: { type: "number", description: "Seconds it may run (at most " + s.timeout + "; default all of it)." } },
             ["command"]),
        tool("read_file", "Read a text file, with line numbers (as 'number<TAB>line'), all of it or a range of lines. " +
             "Read a file before editing it. Long lines are cut at 2000 characters. An image (png, jpg, gif, webp) is shown to " +
             "you, if you can see images.",
             { path: readPath,
               offset: { type: "number", description: "The first line to show (1-based; default 1)." },
               limit: { type: "number", description: "How many lines to show (default 2000)." } },
             ["path"]),
        tool("write_file", "Write a file whole: make it, or replace all of it. Folders are made as needed. To change " +
             "part of an existing file, use edit_file.",
             { path: path, content: { type: "string", description: "The file's entire content." } },
             ["path", "content"]),
        tool("edit_file", "Change part of a text file: old_string, an exact piece of its current text (as read_file " +
             "shows it, without the line numbers, with the same spaces and indentation), is replaced by new_string. " +
             "old_string must occur exactly once (include a few lines around the change to make it unique), unless " +
             "replace_all is true. Returns the changed lines.",
             { path: path,
               old_string: { type: "string", description: "The exact text to replace." },
               new_string: { type: "string", description: "The text to put in its place." },
               replace_all: { type: "boolean", description: "Replace every occurrence (default false)." } },
             ["path", "old_string", "new_string"]),
        tool("list_files", "List the files (with sizes) whose paths match a glob pattern, relative to a folder: '**' " +
             "matches any folders, '*' and '?' within a name, e.g. '**/*.c' or 'src/*'. Hidden files only when the " +
             "pattern names them (e.g. '**/.*').",
             { pattern: { type: "string", description: "The glob pattern (default '**/*', everything)." },
               path: { type: "string", description: "The folder to look in (default " + home + "; also in " + sandbox.rampartInside() + ")." } },
             []),
        tool("show_files", "Show files or folders of the sandbox to the user, in the chat: images are shown, text and " +
             "code files in a viewer (an HTML file can also be previewed, statically), and each can be downloaded; a " +
             "folder is offered as .zip and .tar.gz downloads (made for you: do not pack it yourself). Use it when you finish a task, for what the user will want to see " +
             "or take away (the main files, or the project's folder), not for every file you touched. The user gets a download only through this tool (or bundle_app): a file name or " +
             "path you write is not a link. Call it again whenever they ask for a file or its link again.",
             { paths: { type: "array", items: { type: "string" }, description: "Files or folders, in " + home + "." } },
             ["paths"]),
        tool("bundle_app", "Make a Rampart app in the sandbox into a single executable file that holds Rampart, its " +
             "modules and the app, for the systems asked for (also ones this server is not, e.g. macOS), and offer " +
             "the files to the user as downloads. Nothing has to be installed where it runs. The app is a folder: " +
             "one in the web server's layout (web_server_conf.js, html/, apps/), or one with a script that starts it. " +
             "The inside of a bundle is read-only: a web app must keep databases and other files it writes under " +
             "serverConf.dataRoot (it is ~/.rampart/NAME/data in a bundle), and other scripts somewhere on disk, not " +
             "under process.scriptPath. Test the app first. Do not download Rampart or build a bundle by hand.",
             { path: { type: "string", description: "The app's folder, relative to " + home + "." },
               platforms: { type: "array", items: { type: "string", "enum": Object.keys(builds.PLATFORMS) },
                            description: "The systems to make it for. Macs since late 2020 are macos-arm64. Ask the user when it is not clear." },
               name: { type: "string", description: "The program's name: letters, digits, '.', '_' and '-' (default: the folder's)." },
               entry: { type: "string", description: "The script that starts the app, when it is not web_server_conf.js, entry_script.js or the only one." },
               modules: { type: "array", items: { type: "string" }, description: "Rampart modules to add that a search for require(\"rampart-...\") in the app would not find." },
               include_data: { type: "boolean", description: "Ship the files in the app's data/ as its first data (default false)." } },
             ["path", "platforms"]),
        tool("start_process", "Start a command in the background, such as a server, a watcher or a long build, and " +
             "return at once; later commands in this chat run beside it in the same sandbox (they can reach a " +
             "server it starts on localhost, to test it; the user cannot). It runs for `seconds' (default 600, at most " + s.bgMax + "), then is " +
             "stopped; at most " + s.bgCount + " at once in this chat. The user is asked first. Read its output with " +
             "process_output. Background processes also stop when the user closes or reloads the chat's page.",
             { command: { type: "string", description: "The bash command to run in the background, in " + home + "." },
               seconds: { type: "number", description: "How long it may run (at most " + s.bgMax + ")." } },
             ["command"]),
        tool("process_output", "Get a background process's output since it was last read, and whether it is still " +
             "running. With `wait', wait up to that many seconds (at most 30) for some output, e.g. while a server starts.",
             { id: { type: "string", description: "The process's id, as start_process returned it (e.g. p2)." },
               wait: { type: "number", description: "Seconds to wait for new output (default 0)." } },
             ["id"]),
        tool("list_processes", "List this chat's background processes: id, command, running or how it ended, time left.",
             {}, []),
        tool("stop_process", "Stop a background process (and everything it started).",
             { id: { type: "string", description: "The process's id." } }, ["id"]),
        tool("extend_process", "Give a running background process more time: it now runs for `seconds' from now " +
             "(at most " + s.bgMax + ").",
             { id: { type: "string", description: "The process's id." },
               seconds: { type: "number", description: "Seconds from now." } }, ["id", "seconds"]),
        tool("search", "Search files for lines matching a regular expression (extended, as grep -E), and get each " +
             "match as 'file:line:text'. Binary files and .git are skipped.",
             { pattern: { type: "string", description: "The regular expression." },
               path: { type: "string", description: "A file or folder to search (default " + home + "; also in " + sandbox.rampartInside() + ")." },
               glob: { type: "string", description: "Only files whose names match this, e.g. '*.py'." },
               ignore_case: { type: "boolean", description: "Match regardless of case." },
               max_results: { type: "number", description: "Most matching lines to return (default and at most " + SEARCH_MAX + ")." } },
             ["pattern"])
    ]);
}

/* request_internet's hosts, cleaned: names (or *.domain), from URLs too; at most 20 */
function netHosts(args) {
    var list = Array.isArray(args.hosts) ? args.hosts : args.hosts ? String(args.hosts).split(/[\s,]+/) : [], out = [];
    list.slice(0, 20).forEach(function (h) {
        h = String(h || "").trim().toLowerCase().replace(/^[a-z]+:\/\//, "").replace(/[\/?#].*$/, "")
                           .replace(/:\d+$/, "").replace(/\.$/, "");
        if (/^(\*\.)?[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$/.test(h) && out.indexOf(h) < 0) out.push(h);
    });
    return out;
}

/* request_internet needs no asking: the hosts (or all) are already allowed in this chat */
function netCovered(turn, args) {
    if (!turn.user || !turn.chatId) return false;
    var cur = sandbox.netAllowed(turn.user.username, turn.chatId), hosts = netHosts(args);
    return cur.all || (hosts.length > 0 && hosts.every(function (h) { return cur.hosts.indexOf(h) >= 0; }));
}

var VERB = { request_internet: "Asking for internet access to", run_command: "Running", read_file: "Reading", write_file: "Writing", edit_file: "Editing",
             list_files: "Listing", search: "Searching for", show_files: "Showing", bundle_app: "Bundling", start_process: "Starting in the background",
             process_output: "Reading the output of", list_processes: "Listing background processes",
             stop_process: "Stopping", extend_process: "Giving more time to" };

function describe(name, args) {
    var s = name === "run_command" || name === "start_process" ? args.command : name === "search" ? args.pattern :
            /_process|process_/.test(name) ? args.id :
            name === "request_internet" ? netHosts(args).join(", ") :
            name === "list_files" ? (args.pattern || "**/*") : args.path;
    s = String(s || "").replace(/\s+/g, " ").trim();
    if (s.length > 80) s = s.slice(0, 77) + "...";
    return (VERB[name] || name) + (s ? ": " + s : "");
}

/* the path as the sandbox sees it, or null if it would leave the home */
function insidePath(home, p, dflt) {
    p = String(p === undefined || p === null || p === "" ? (dflt || "") : p).trim();
    if (!p || p.length > 1024 || /\0/.test(p)) return null;
    if (p.charAt(0) !== "/") p = home + "/" + p;
    var parts = [];
    p.split("/").forEach(function (seg) {
        if (!seg || seg === ".") return;
        if (seg === "..") parts.pop(); else parts.push(seg);
    });
    p = "/" + parts.join("/");
    return p === home || p.indexOf(home + "/") === 0 ? p : null;
}

/* a path that may be read: in the home, in the sandbox's /tmp, or in rampart's folder (its examples and modules), which the
   sandbox sees read-only */
function readable(home, p, dflt) {
    var hit = insidePath(home, p, dflt), tmp = sandbox.tmpInside();
    if (hit || String(p || "").trim().charAt(0) !== "/") return hit;
    return (tmp && insidePath(tmp, p)) || insidePath(sandbox.rampartInside(), p);
}

function quote(s) {
    return "'" + String(s).replace(/'/g, "'\\''") + "'";
}

/* what is wrong with a file's path: a model told only that it is outside the home looks for the fault elsewhere */
function badPath(home, p) {
    return p === undefined || p === null || p === "" ? "no path was given (the call's `path` is missing)" : "the path must be a file inside " + home;
}

/* how to start a bundle on its system: {cmd, note}, shown to the user beside the download (the page) and told to the model */
var SYSTEM = { macos: "macOS", linux: "Linux", windows: "Windows", freebsd: "FreeBSD" };
function howToRun(platform, file, server) {
    var win = /^windows/.test(platform), mac = /^macos/.test(platform), me = win ? file : "./" + file;
    return { system: SYSTEM[platform.split("-")[0]],
             cmd: win ? file : "chmod +x " + file + "\n" + (mac ? "xattr -d com.apple.quarantine " + file + "\n" : "") + me,
             note: (win ? "Windows may warn about an unknown publisher. The first run unpacks into a folder beside it. " : "") +
                   (mac ? "Without the xattr line macOS blocks a downloaded program; \"No such xattr\" is fine. " : "") +
                   (server ? me + " --help lists its options, e.g. --port and --host; " + me + " stop stops it." : "") };
}

/* said to the model of a macOS bundle: the page shows the commands at the download, but an answer without them reads as if the
   file could just be opened */
function macAdvice(file) {
    return " For macOS, your answer must give these commands itself, in a code block, and say that macOS refuses to open the downloaded " +
           "file without the xattr line:\n" + howToRun("macos-", file, false).cmd;
}

/* the bundle_app tool: look (in the sandbox) at what the app needs, fetch Rampart for the systems (outside), build (inside) */
function bundle(turn, home, args, alive, done) {
    var app = insidePath(home, args.path), names = Object.keys(builds.PLATFORMS), b = sandbox.builds();
    function fail(msg) { done({ content: "Error: " + msg, summary: "Error: " + msg, status: "error" }); }
    if (!app || app === home) return fail("path must be the app's folder inside " + home);
    var want = (Array.isArray(args.platforms) ? args.platforms : String(args.platforms || "").split(/[\s,]+/))
                   .filter(function (p, i, a) { return p && a.indexOf(p) === i; });
    var odd = want.filter(function (p) { return names.indexOf(p) < 0; });
    if (!want.length || odd.length) return fail((odd.length ? "unknown platform " + odd.join(", ") : "no platforms") + "; there are: " + names.join(", "));
    var name = String(args.name || app.replace(/^.*\//, "")).replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[.-]+/, "").slice(0, 60) || "app";
    var job = { op: "scan", app: app, entry: args.entry ? String(args.entry).replace(/^\.\//, "") : null,
                modules: (Array.isArray(args.modules) ? args.modules : []).map(String).filter(function (m) { return /^rampart-[A-Za-z0-9_-]+$/.test(m); }) };
    function step(next) {
        sandbox.run({ conn: turn.conn || {}, user: turn.user, conv: turn.chatId, input: JSON.stringify(job), alive: alive,
                      files: { "bundle.py": readFile(lib + "studio-bundle.py", true) },
                      command: "$(command -v python3 || command -v python3r) \"$RUN_DIR/bundle.py\"" }, function (r) {
            var o;
            if (r.error || r.why) return fail(r.error || r.why);
            try { o = JSON.parse(r.stdout.trim().split("\n").pop()); } catch (e) { return fail("the bundle could not be made: " + r.stdout.slice(0, 500)); }
            if (o.error) return fail(o.error);
            next(o, r);
        });
    }
    step(function (scan) {
        builds.get(b.dir, want, scan.modules, function (got) {
            if (!alive()) return fail("stopped");
            if (got.error) return fail(got.error);
            job.op = "build"; job.scan = scan; job.name = name; job.data = !!args.include_data; job.builds = b.inside; job.platforms = got.platforms;
            step(function (o, r) {
                var text = "Made with Rampart " + got.release + ", and offered to the user as downloads:\n" + o.made.map(function (m) {
                    var how = howToRun(m.platform, m.path.replace(/^.*\//, ""), scan.server);
                    return "- " + m.platform + ": " + m.path.slice(home.length + 1) + " (" + (m.size / 1048576).toFixed(1) + " MB). To run it, in a terminal, " +
                           "in the folder it is in: `" + how.cmd.replace(/\n/g, "; ") + "`. " + how.note;
                }).join("\n") + "\nThe user is shown these commands beside each download. If they ask for one again later, call show_files with its path.";
                if (scan.server) text += " Tell them the address it then has. Its data and logs go in ~/.rampart/" + name + "/ on their computer.";
                o.made.filter(function (m) { return /^macos/.test(m.platform); }).slice(0, 1).forEach(function (m) { text += macAdvice(m.path.replace(/^.*\//, "")); });
                if (scan.warnings.length) text += "\nThese lines name a path under process.scriptPath, which cannot be written in " +
                    "a bundle. If the app writes there when it runs (not a test, and not where serverConf.dataRoot is used instead), " +
                    "change them and bundle again:\n" + scan.warnings.join("\n");
                if (r.bytes > r.diskLimit) text += "\nThe sandbox is over its disk limit: delete older files in bundles/.";
                done({ content: text, summary: text, status: "ok", files: o.made.map(function (m) {
                    var rel = m.path.slice(home.length + 1), conn = turn.conn || {};
                    /* also when the model shows it again (show_files) */
                    (conn.bundleRuns = conn.bundleRuns || {})[turn.chatId + "/" + rel] = howToRun(m.platform, rel.replace(/^.*\//, ""), scan.server);
                    return { path: rel, run: conn.bundleRuns[turn.chatId + "/" + rel], size: m.size, kind: "other", image: false, shown: true, url: sandbox.fileUrl(turn.chatId, rel) };
                }) });
            });
        });
    });
}

/* output for the model: its start and end when long */
function clip(text) {
    if (text.length <= MODEL_HEAD + MODEL_TAIL) return text;
    return text.slice(0, MODEL_HEAD) + "\n[... " + (text.length - MODEL_HEAD - MODEL_TAIL) + " characters left out ...]\n" +
           text.slice(-MODEL_TAIL);
}

/* run one call: done({content, summary, status, files}) */
function run(turn, name, args, alive, done) {
    var user = turn.user;
    function fail(msg) {
        done({ content: "Error: " + msg, summary: "Error: " + msg, status: "error" });
    }
    if (!user || !sandbox.mayUse(user)) return fail("the code tools are not available to this user");
    if (!turn.chatId) return fail("this chat has no sandbox");
    var home = sandbox.homeInside(user.username, turn.chatId), command, input, files, p;
    function fsOp(req) {
        input = JSON.stringify(req);
        files = { "fs.js": FS_HELPER };
        command = "rampart \"$RUN_DIR/fs.js\"";
    }

    var conn = turn.conn || {}, chat = turn.chatId;
    function procLine(pr) {
        return pr.id + "  " + (pr.running ? "running, " + pr.left + " s left" :
               "ended" + (pr.exit !== null && pr.exit >= 0 ? " (exit code " + pr.exit + ")" : "") + (pr.why ? ": " + pr.why : "")) +
               "  " + pr.command;
    }
    function ok(text) { done({ content: text, summary: text.slice(0, 4000), status: "ok" }); }
    if (name === "request_internet") {
        if (sandbox.settings().net !== "ask") return fail("internet access is turned off for the sandbox");
        var hosts = netHosts(args), answer = turn.netAnswer;
        turn.netAnswer = null;
        if (!hosts.length) return fail("no usable host names (give names such as api.example.com)");
        if (netCovered(turn, args)) return ok("Already allowed in this chat: " + hosts.join(", ") + ".");
        if (answer === "all") {
            sandbox.netAllow(user.username, chat, [], true);
            return ok("The user allowed internet access to all hosts for this chat.");
        }
        if (answer !== "allow") return done({ content: "The user did not allow internet access.", summary: "Not allowed",
                                              status: "denied" });
        sandbox.netAllow(user.username, chat, hosts, false);
        return ok("The user allowed internet access to " + hosts.join(", ") + " for this chat. Other hosts still need asking.");
    }
    if (name === "show_files") {
        var want = Array.isArray(args.paths) ? args.paths : args.paths ? [args.paths] : [];
        if (!want.length) return fail("no paths");
        var shown = [], missing = [];
        want.slice(0, 20).forEach(function (w) {
            var ip = insidePath(home, w);
            var e = ip && sandbox.entry(user.username, chat, ip === home ? "" : ip.slice(home.length + 1));
            if (!e) return missing.push(String(w));
            shown.push(e.folder ?
                { path: e.path || "(home)", size: e.size, count: e.count, folder: true, url: sandbox.zipUrl(chat, e.path) } :
                { path: e.path, size: e.size, kind: e.kind, image: e.kind === "image", url: sandbox.fileUrl(chat, e.path),
                  shown: true, run: (conn.bundleRuns || {})[chat + "/" + e.path] });
        });
        if (!shown.length) return fail("nothing to show: " + missing.join(", ") + " not found in " + home);
        return done({ content: "Shown to the user: " + shown.map(function (f) {
                          return f.path + (f.folder ? " (folder, as .zip and .tar.gz)" : ""); }).join(", ") +
                          (missing.length ? ". Not found: " + missing.join(", ") : "") +
                          shown.filter(function (f) { return f.run && f.run.system === SYSTEM.macos; }).slice(0, 1)
                               .map(function (f) { return "." + macAdvice(f.path.replace(/^.*\//, "")); }).join(""),
                      summary: "Shown: " + shown.map(function (f) { return f.path; }).join(", "),
                      status: "ok", files: shown });
    }
    if (name === "bundle_app") return bundle(turn, home, args, alive, done);
    if (name === "start_process") {
        if (!String(args.command || "").trim()) return fail("no command");
        var st = sandbox.startProcess({ conn: conn, user: user, conv: chat, command: args.command, seconds: args.seconds });
        if (st.error) return fail(st.error);
        return ok("Started background process " + st.id + "; it will be stopped in " + st.seconds + " s (extend_process " +
                  "gives it more). Read its output with process_output (id " + st.id + ").");
    }
    if (name === "process_output")
        return sandbox.processOutput(conn, chat, args.id, args.wait, function (r) {
            if (r.error) return fail(r.error);
            ok("Process " + procLine(r.proc) + "\n" + (r.skipped ? "[... " + r.skipped + " characters of older output were " +
               "not kept ...]\n" : "") + (r.output ? clip(r.output) : "(no new output)"));
        });
    if (name === "list_processes") {
        var list = sandbox.processes(conn, chat);
        return ok(list.length ? list.map(procLine).join("\n") : "No background processes in this chat.");
    }
    if (name === "stop_process") {
        var sp = sandbox.stopProcess(conn, chat, args.id);
        return sp.error ? fail(sp.error) : ok(sp.stopping ? "Stopping " + sp.proc.id + "." : "Process " + procLine(sp.proc));
    }
    if (name === "extend_process") {
        var ex = sandbox.extendProcess(conn, chat, args.id, args.seconds);
        return ex.error ? fail(ex.error) : ok("Process " + procLine(ex.proc));
    }

    if (name === "run_command") {
        command = String(args.command || "");
        if (!command.trim()) return fail("no command");
    } else if (name === "write_file") {
        p = insidePath(home, args.path);
        if (!p || p === home) return fail(badPath(home, args.path));
        input = typeof args.content === "string" ? args.content : JSON.stringify(args.content);
        command = "p=" + quote(p) + "; mkdir -p \"$(dirname \"$p\")\" && cp \"$RUN_DIR/input\" \"$p\" && " +
                  "echo \"Wrote $(wc -c < \"$p\") bytes ($(wc -l < \"$p\") lines) to $p\"";
    } else if (name === "read_file") {
        p = readable(home, args.path);
        if (!p || p === home) return fail(badPath(home, args.path) + (sandbox.tmpInside() ? " or /tmp" : ""));
        if (IMAGE.test(p) && sandbox.tmpInside() && p.indexOf("/tmp/") === 0) {
            /* only the sandbox sees its /tmp: a copy in the home, looked at and deleted */
            if (!conn.vision) return fail("this chat's model cannot see images (copy it to " + home + " and show_files shows it to the user)");
            var rel = ".cache/looked-at-" + Date.now().toString(36) + "." + p.split(".").pop(), copy = home + "/" + rel;
            return sandbox.run({ conn: conn, user: user, conv: chat, alive: alive,
                                 command: "mkdir -p " + quote(home + "/.cache") + " && cp -- " + quote(p) + " " + quote(copy) }, function (r) {
                if (r.error) return fail(r.error);
                if (r.exit !== 0) return fail("no such file: " + p);
                name = "read_file";
                run(turn, name, { path: copy }, alive, function (a) {
                    var f = sandbox.filePath(user.username, chat, rel);
                    try { if (f) rmFile(f); } catch (e) {}
                    a.content = a.content.split(copy).join(p); a.summary = a.summary.split(copy).join(p);
                    done(a);
                });
            });
        }
        if (IMAGE.test(p) && p.indexOf(home + "/") === 0) {
            var pic = sandbox.filePath(user.username, chat, p.slice(home.length + 1)), ps = pic && stat(pic);
            if (!conn.vision) return fail("this chat's model cannot see images (show_files shows them to the user)");
            if (!ps) return fail("no such file: " + p);
            if (ps.size > PICTURE_MAX) return fail("the image is over " + (PICTURE_MAX >> 20) + " MB: make a smaller one");
            return done({ content: "[image 1] is " + p, summary: "Looked at " + p, status: "ok",
                          images: ["data:image/" + p.split(".").pop().toLowerCase().replace("jpg", "jpeg") + ";base64," + sprintf("%B", readFile(pic))] });
        }
        fsOp({ op: "read", path: p, offset: args.offset, limit: args.limit });
    } else if (name === "edit_file") {
        p = insidePath(home, args.path);
        if (!p || p === home) return fail(badPath(home, args.path));
        if (typeof args.old_string !== "string" || typeof args.new_string !== "string")
            return fail("old_string and new_string must both be given, as text");
        fsOp({ op: "edit", path: p, old: args.old_string, "new": args.new_string, all: !!args.replace_all });
    } else if (name === "list_files") {
        p = readable(home, args.path, home);
        if (!p) return fail("the folder must be inside " + home + " or " + sandbox.rampartInside());
        fsOp({ op: "list", path: p, pattern: args.pattern ? String(args.pattern) : "**/*" });
    } else if (name === "search") {
        p = readable(home, args.path, home);
        if (!p) return fail("the path must be inside " + home + " or " + sandbox.rampartInside());
        if (!args.pattern) return fail("no pattern");
        var max = Math.min(SEARCH_MAX, Math.max(1, parseInt(args.max_results, 10) || SEARCH_MAX));
        input = String(args.pattern);
        /* the pattern in a file (grep -f), the path and glob quoted: nothing of the model's reaches the shell */
        command = "cd " + quote(home) + " && grep -rnIE " + (args.ignore_case ? "-i " : "") + "--exclude-dir=.git " +
                  (args.glob ? "--include=" + quote(String(args.glob)) + " " : "") + "-f \"$RUN_DIR/input\" -- " +
                  quote(p === home ? "." : p.indexOf(home + "/") === 0 ? p.slice(home.length + 1) : p) + " 2>&1 | cut -c1-500 | head -n " + (max + 1) +
                  " > \"$RUN_DIR/found\"; n=$(wc -l < \"$RUN_DIR/found\"); head -n " + max + " \"$RUN_DIR/found\" | sed 's#^\\./##';" +
                  " if [ \"$n\" -eq 0 ]; then echo '(no matches)'; elif [ \"$n\" -gt " + max + " ]; then" +
                  " echo '(more than " + max + " matching lines; narrow the search)'; fi";
    } else return fail("unknown tool " + name);

    sandbox.run({ conn: conn, user: user, conv: chat, command: command, input: input, files: files, timeout: args.timeout,
                  alive: alive },
        function (r) {
            if (r.error) return fail(r.error);
            var made = (r.files || []).map(function (f) {
                return { path: f.path, size: f.size, changed: f.changed, url: sandbox.fileUrl(turn.chatId, f.path),
                         image: IMAGE.test(f.path) };
            });
            var out = String(r.stdout || ""), stopped = r.timedOut || r.killed || r.diskFull || r.memoryKill;
            var ok = r.exit === 0 && !stopped;
            var text;
            if (name === "run_command") {
                text = (stopped ? "Stopped: " + r.why + "." : "Exit code " + r.exit + ".") +
                       (r.timedOut ? " If it was to keep running, or started something that does (a server), use start_process for that." : "") +
                       (r.truncated ? " (The output was cut at 1 MB.)" : "") + "\n" + clip(out);
                if (made.length)
                    text += "\n\nFiles created or changed (shown to the user): " +
                            made.map(function (f) { return f.path + " (" + f.size + " bytes)"; }).join(", ");
            } else {
                text = stopped ? "Stopped: " + r.why + "." : ok ? clip(out) : "Error: " + clip(out.trim());
            }
            if (r.bytes > r.diskLimit)
                text += "\n\nThe sandbox is over its disk limit (" + Math.round(r.bytes / 1048576) + " of " +
                        Math.round(r.diskLimit / 1048576) + " MB): delete files before writing more.";
            if (r.tmpFull)
                text += "\n\nThe sandbox's /tmp is nearly full (" + r.tmpFull[0] + " of " + r.tmpFull[1] + " MB): programs that use it, such as a " +
                        "browser, will fail. Delete what is not needed there (for example profiles left by stopped browsers).";
            done({ content: text, summary: text.slice(0, 4000), status: ok ? "ok" : "error", files: made });
        });
}

module.exports = { definitions: definitions, describe: describe, run: run, netCovered: netCovered };
