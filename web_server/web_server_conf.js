#!/usr/bin/env rampart

/*
the server can be started by running:
  rampart web_server_config.js
         or
  rampart web_server_config.js start

Help:
  ./web_server_conf.js help
  usage:
    rampart web_server_conf.js [start|stop|restart|letssetup|status|dump|help]
    rampart web_server_conf.js adduser NAME [--admin]   (password on stdin)
    rampart web_server_conf.js listusers
        start     -- start the http(s) server
        stop      -- stop the http(s) server
        restart   -- stop and restart the http(s) server
        letssetup -- start http only to allow letsencrypt verification
        status    -- show status of server processes
        dump      -- dump the config object used for server.start()
        help      -- show this message
*/

//set working directory to the location of this script
var working_directory = process.scriptPath;


/* ****************************************************** *
 *  UNCOMMENT AND CHANGE DEFAULTS BELOW TO CONFIG SERVER  *
 * ****************************************************** */

var serverConf = {

    //the defaults for full server

    /* ipAddr              String. The ipv4 address to bind   */
    // studio.conf HOST: the address to listen on (unset: rampart's default, 127.0.0.1)
    ipAddr:              process.env.RIS_HOST && process.env.RIS_HOST !== "0.0.0.0" ? process.env.RIS_HOST : '127.0.0.1',

    /* ipv6Addr            String. The ipv6 address to bind   */
    //ipv6Addr:            '[::1]',

    /* bindAll             Bool.   Set ipAddr and ipv6Addr to 0.0.0.0 and [::] respectively   */
    bindAll:             process.env.RIS_HOST === "0.0.0.0",   // studio.conf: HOST=0.0.0.0

    /* ipPort              Number. Set ipv4 port   */
    //ipPort:              8088,

    /* ipv6Port            Number. Set ipv6 port   */
    //ipv6Port:            8088,

    /* port                Number. Set both ipv4 and ipv6 port if > -1   */
    port:                parseInt(process.env.RIS_WEB_PORT) || 8088,   // studio.conf: WEB_PORT

    /* htmlRoot            String. Root directory from which to serve files   */
    //htmlRoot:            working_directory + '/html',

    /* appsRoot            String. Root directory from which to serve apps   */
    //appsRoot:            working_directory + '/apps',

    /* wsappsRoot          String. Root directory from which to serve websocket apps   */
    //wsappsRoot:          working_directory + '/wsapps',

    /* dataRoot            String. Setting for user scripts   */
    //dataRoot:            working_directory + '/data',

    /* logRoot             String. Log directory   */
    //logRoot:             working_directory + '/logs',

    /* irohProxy           Bool.  Whether to start the irohProxy server to proxy http to iroh-webproxy client */
    //irohProxy:           false,

    /* redirPort           Number. Launch http->https redirect server and set port if < -1  */
    //redirPort:           -1,

    /* redir               Bool.   Launch http->https redirect server and set to port 80   */
    //redir:               false,

    /* accessLog           String. Log file name or null for stdout  */
    //accessLog:           working_directory + '/logs/access.log',

    /* errorLog            String. error log file name or null for stderr*/
    //errorLog:            working_directory + '/logs/error.log',

    /* log                 Bool.   Whether to log requests and errors   */
    //log:                 true,

    /* rotateLogs          Bool.   Whether to rotate the logs   */
    //rotateLogs:          false,

    /* rotateStart         String. Time to start log rotations   */
    //rotateStart:         '00:00',

    /* rotateInterval      Number. Interval between log rotations in seconds or
                           String. One of "hourly", "daily" or "weekly"        */
    //rotateInterval:      86400,

    /* rotateCount         Number. Maximum number of old log files to keep.
                                   Oldest logs beyond this count are deleted.  */
    //rotateCount:         30,

    /* user                String. If started as root, switch to this user
                                   It is necessary to start as root if using ports < 1024   */
    //user:                'nobody',

    /* threads             Number. Limit the number of threads used by the server.
                                   Default (-1) is the number of cores on the system   */
    //threads:             -1,

    /* secure              Bool.   Whether to use https.  If true sslKeyFile and sslCertFile must be set   */
    //secure:              false,

    /* sslKeyFile          String. If https, the ssl/tls key file location   */
    //sslKeyFile:          '',

    /* sslCertFile         String. If https, the ssl/tls cert file location   */
    //sslCertFile:         '',

    /* selfSign            Bool.   Whether to generate and use a self signed certificate
                                   If set, secure must be true and sslKeyFile/sslCertFile/letsencrypt must be unset.
    //selfSign             false,

    /* developerMode       Bool.   Whether JavaScript errors result in 500 and return a stack trace.
                                   Otherwise errors return 404 Not Found                             */
    //developerMode:       true,

    /* letsencrypt         String. If using letsencrypt, the 'domain.tld' name for automatic setup of https
                                   ( sets secure true and looks for '/etc/letsencrypt/live/domain.tld/' directory
                                     to set sslKeyFile and sslCertFile ).
                                   ( also sets "port" to 443 ).                                                      */
    //letsencrypt:         "",     //empty string - don't configure using letsencrypt

    /* rootScripts         Bool.   Whether to treat *.js files in htmlRoot as apps
                                   (not secure; don't use on a public facing server)      */
    //rootScripts:         false,

    /* directoryFunc       Bool.   Whether to provide a directory listing if no index.html is found   */
    //directoryFunc:       false,

    /* daemon              Bool.   whether to detach from terminal and run as a daemon  */




    //daemon:              true,

    /* monitor':           Bool.   whether to launch monitor process to auto restart server if
                                   killed or unrecoverable error */
    //monitor:             false,

    /* scriptTimeout       Number. Max time to wait for a script module to return a reply in
                           seconds (default 20). Script callbacks normally should be crafted
                           to return in a reasonable period of time.  Timeout and reconstruction
                           of environment is expensive, so this should be a last resort fallback.   */
    //scriptTimeout:       20,

    /* connectTimeout      Number. Max time to wait for client send request in seconds (default 20)   */
    //connectTimeout:      20,

    /* quickserver         Bool.   whether to load the alternate quickserver setting which serves
                                   files from serverRoot only and no apps or wsapps unless
                                   explicity set                                                    */
    //quickserver:         false,

    /* serverRoot          String.  base path for logs, htmlRoot, appsRoot and wsappsRoot.
    //serverRoot:          rampart.utils.realPath('.'),  Note: here ere serverRoot is defined below

    /* map                 Object.  Define filesystem and script mappings, set from htmlRoot,
                           appsRoot and wsappsRoot above.                                         */
    /*map:                 {
                               "/":                working_directory + '/html',
                               "/apps/":           {modulePath: working_directory + '/apps'},
                               "ws://wsapps/":     {modulePath: working_directory + '/wsapps'}
                           }
                           // note: if this is changed, serverConf.htmlRoot defaults et al will not be used or correct.
    */

    /* appendMap           Object.  Append the default map above with more mappings
                           e.g - {"/images": working_directory + '/images'}
                           or  - {"myfunc.html" : function(req) { ...} }
                           or  - {
                                     "/images": working_directory + '/images',
                                     myfunc.html: {module: working_directory + '/myfuncmod.js'}
                                 }                                                                 */
    //appendMap:           undefined,

    /* appendProcTitle     Bool.  Whether to append ip:port to process name as seen in ps */
    //appendProcTitle:     false,

    /* beginFunc           Bool/Obj/Function.  A function to run at the beginning of each JavaScript
                           function or on file load
                           e.g. -
       beginFunc:          {module: working_directory+'/apps/beginfunc.js'}, //where beginfunc.js is "modules.exports=function(req) {...}"
       or
       beginFunc:          myglobalbeginfunc,
       or
       beginFunc:          function(req) { ... }
       or
       beginFunc:          undefined|false|null  // begin function disabled

                           The function, like all server callback function takes
                           req, which if altered will be reflected in the call
                           of the normal callback for the requested page.
                           Returning false will skip the normal callback and
                           send a 404 Not Found page.  Returning an object (ie
                           {html:myhtml}) will skip the normal callback and send
                           that content.

                           For "file" `req.fsPath` will be set to the file being
                           retrieved.  If `req.fsPath` is set to a new path and
                           the function returns true, the updated file will be
                           sent instead.

                           For websocket connections, it is run only befor the
                           first connect (when req.count == 0)                    */
    //beginFunc:           false,

    /* beginFuncOnFile     Whether to run the begin function before serving a
                           file (-i.e. files from the web_server/html/ directory)  */
    //beginFuncOnFile:     false,

    /* endFunc             Bool/Obj/Function.  A function to run after each JavaScript function

                           Value (i.e. {module: mymod}) is the same as beginFunc above.

                           It will also receive the `req` object.  In addition,
                           `req.reply` will be set to the return value of the
                           normal server callback function and req.reply can be
                           modified before it is sent.

                           For websocket connections, it is run after websockets
                           disconnects and after the req.wsOnDisconnect
                           callback, if any.  `req.reply` is an empty object,
                           modifying it has no effect and return value from
                           endFunc has not effect.

                           End function is never run on file requests.                     */
    //endfunc:             false,

    /* logFunc             Function - a function to replace normal logging, if log:true set above
                           See two examples below.
                           -e.g.
                           logFunc: myloggingfunc,                                                 */
    //logFunc:             false,

    /* maxBodySize         Number (default 52428800; 50mb) max size of body for any request  */
    //maxBodySize:         52428800,

    /* defaultRangeMBytes  Number (range 0.01 to 1000) default range size for a "range: x-"
                           open ended request in megabytes (often used to seek into and chunk videos) */
    //defaultRangeMbytes:  8,

    /* defaultCharset      String/Bool  charset appended to the Content-Type header for
                           text/* mime types.  Applies to both static files and dynamic
                           handler responses (e.g. {html:...}, {txt:...}).  Set to a
                           string such as "iso-8859-1" to use a different charset, or
                           false to disable.  Responses that supply their own
                           Content-Type header are left untouched.                       */
    //defaultCharset:      "utf-8",

    /* authMod             Bool/String/Function. Enable session-based authentication.
                           true    - loads the built-in rampart-auth module
                           String  - loads a custom auth module by name/path
                           Function - inline auth function
                           false   - disabled (default)
                           Requires authModConf to be set.

                           The auth module exports a function that receives a req object.
                           For files:       return true to serve, false to deny (403).
                           For app modules: return req to pass through, false for 403,
                                            or {redirect: "/path"} for 302.               */
    //authMod:             false,
    // To enable the built-in auth module:
    //   authMod:           true,
    //   authModConf:       working_directory + '/auth-conf.js',

    /* rateLimit            Object. Per-path rate limiting using a token bucket
                            algorithm.  Runs in C before auth or JS processing.
                            See the rampart-server documentation for details.    */
    // To enable rate limiting on auth endpoints:
    //   rateLimit: {
    //       "/apps/auth/": {rate: 20, window: 60, key: "ip"}
    //   },

    serverRoot:            working_directory,
    dataRoot:              working_directory + '/data',

    /* accounts (auth-conf.js): the APIs and the chat need a signed-in user */
    authMod:               true,
    authModConf:           working_directory + '/auth-conf.js',
    rateLimit:             { "/apps/auth/login": { rate: 20, window: 60, key: "ip" },
                             /* the memory MCP server (apps/mcp.js): token holders only, and no guessing them */
                             "/apps/mcp/": { rate: 300, window: 60, key: "ip" } },

    /* the chat sends attachments with each question; uploads are at most 40 MB */
    maxBodySize:           64 * 1024 * 1024,

    /* browsers ask whether a page file changed before reusing their copy (images set their own) */
    cacheControl:          "no-cache",

    /* https (studio.conf: HTTPS, set by setup.sh):
         letsencrypt  certificates for RIS_DOMAIN from /etc/letsencrypt/live/, with the http
                      server on port 80 redirecting to https and answering renewals; needs
                      sudo ./studio.sh start (ports below 1024), and the server then runs as RIS_USER
         files        RIS_SSL_KEY and RIS_SSL_CERT                                           */
    secure:                !!process.env.RIS_HTTPS,
    letsencrypt:           process.env.RIS_HTTPS === "letsencrypt" ? process.env.RIS_DOMAIN || "" : "",
    redir:                 process.env.RIS_HTTPS === "letsencrypt",
    sslKeyFile:            process.env.RIS_HTTPS === "files" ? process.env.RIS_SSL_KEY || "" : "",
    sslCertFile:           process.env.RIS_HTTPS === "files" ? process.env.RIS_SSL_CERT || "" : "",
    user:                  process.env.RIS_USER || "nobody",

    /* RIS_FOREGROUND=1: stay in the foreground (studio.sh on macOS, where rampart would
       daemonize through launchd, which is not available to an ssh session) */
    daemon:                process.env.RIS_FOREGROUND !== "1",

    /* the weights' folder, for apps/ris.js and lib/studio-captions.js (copied to every thread).  The
       prompt upsampler (pup) is no longer loaded here: it runs in a llama-server of its own
       (lib/studio-llamaserver.js .pup, the Models page), so the web server uses no GPU. */
    preThreadFunc: function() {
        weightsDir = rampart.utils.realPath(working_directory + "/../weights");
    },
}

/*     ******** SINGLE-FILE BUNDLES **********

   When this directory is packaged as a single-file bundle (for example with
   the Mini IDE's File > Build Bundle), the bundle runs this script as its
   entry script.  bundleSetup() below then moves the writable directories
   (data and logs) out of the read-only bundle, to ~/.rampart/<project>/ by
   default, and applies the bundle's command line options such as --port,
   --host and --tls.  Run the bundle with --help for the list.

   Inside the server, scripts should use serverConf.dataRoot for databases
   and other files they write:
     i.e. var sql = Sql.connect(serverConf.dataRoot + '/mydb', true)

   When not running from a bundle, bundleSetup() does nothing.
*/

/*  Example logging functions :
    logdata: an object of various individual logging datum
    logline: the line which would have been written but for logFunc being set

// example logging func - log output abbreviated if not 200
function myloggingfunc (logdata, logline) {
    if(logdata.code != 200)
        rampart.utils.fprintf(rampart.utils.accessLog,
            '%s %s "%s %s%s%s %d"\n',
            logdata.addr, logdata.dateStr, logdata.method,
            logdata.path, logdata.query?"?":"", logdata.query,
            logdata.code );
    else
        rampart.utils.fprintf(rampart.utils.accessLog,
            "%s\n", logline);
}

// example logging func - skip logging for connections from localhost
function myloggingfunc_alt (logdata, logline) {
    if(logdata.addr=="127.0.0.1" || logdata.addr=="::1")
        return;
    rampart.utils.fprintf(rampart.utils.accessLog,
        "%s\n", logline);
}
*/


/* accounts from the command line (studio.sh adduser, setup.sh):
     rampart web_server_conf.js adduser NAME [--admin]   the password on stdin
     rampart web_server_conf.js listusers                 "name level" per line          */
function addUser(name, admin) {
    var u = rampart.utils;
    if (!name) {
        u.fprintf(u.stderr, "usage: rampart web_server_conf.js adduser NAME [--admin]\n");
        process.exit(1);
    }
    var auth = require(process.installPath + "/web_server/apps/auth.js");
    u.fprintf(u.stderr, "Password for %s (at least 8 characters, shown as you type): ", name);
    var password = String(u.readLine(u.stdin).next() || "").replace(/[\r\n]+$/, "");
    var r = auth.createUser({ username: name, password: password, authLevel: admin ? 0 : 50 });
    if (r.error) {
        u.fprintf(u.stderr, "%s\n", r.error);
        process.exit(1);
    }
    u.printf("created %s%s\n", r.username, admin ? " (administrator)" : "");
}

function listUsers() {
    var auth = require(process.installPath + "/web_server/apps/auth.js");
    var users = auth.listUsers() || {};   /* {name: record} */
    Object.keys(users).forEach(function (name) {
        rampart.utils.printf("%s %d\n", users[name].username || name, users[name].authLevel);
    });
}

/* **************************************************** *
 *  process command line options and start/stop server  *
 * **************************************************** */

if(module && module.exports){

    // if called as a module itself, only thing we do is export a function
    // that returns the configure object.  This is useful for apps/ scripts
    // that need to know where things are when run from the command line.
    module.exports = function(){
        serverConf.dumpObj=true;
        var ret = require("rampart-webserver").web_server_conf(serverConf);
        delete ret.dumpObj;
        return ret;
    }

} else if (process.argv[2] == "adduser") {

    addUser(process.argv[3], process.argv[4] == "--admin");

} else if (process.argv[2] == "listusers") {

    listUsers();

} else if (process.argv[2] == "chaturl") {

    /* studio.sh start, once: the chat server studio.conf used to name (CHAT_URL, CHAT_KEY) becomes
       a model defined in the chat's settings like any other (for everyone; editable, deletable).
       Prints "moved" when it did, so studio.sh can take the lines out of studio.conf. */
    var cu = rampart.utils, url = process.env.RIS_CHAT_URL || "";
    if (url) {
        var cstore = require(process.scriptPath + "/lib/studio-store.js"), cllm = require(process.scriptPath + "/lib/studio-llm.js");
        var cs = cstore.settings(), host = url.replace(/^https?:\/\//i, "").replace(/\/.*$/, "");
        var c = cllm.clean({ label: "Outside server (" + host + ")", url: url, apiKey: process.env.RIS_CHAT_KEY || "",
                             reasoning: /^https?:\/\/[^\/]+\/?$/i.test(url) ? "llama" : "none", vision: "auto" }, false);
        if (c.error) { cu.fprintf(cu.stderr, "CHAT_URL %s: %s\n", url, c.error); process.exit(1); }
        var known = (cs.models || []).some(function (d) { return d.url === c.model.url; });
        if (!known) {
            c.model.id = "s_" + Date.now().toString(36) + Math.floor(Math.random() * 1296).toString(36);
            c.model.users = "all";
            cs.models = (cs.models || []).concat([c.model]);
            cstore.saveSettings(cs);
        }
        cu.printf("moved %s\n", url);
    }

} else if (process.argv[2] == "setlevel") {

    /* rampart web_server_conf.js setlevel NAME admin|user: make an account an administrator
       (level 0) or an ordinary user (50); its sessions too, so it takes effect without signing
       in again */
    var lu = rampart.utils, lname = process.argv[3], lvl = { admin: 0, user: 50 }[process.argv[4]];
    if (!lname || lvl === undefined) {
        lu.fprintf(lu.stderr, "usage: rampart web_server_conf.js setlevel NAME admin|user\n");
        process.exit(1);
    }
    var lauth = require(process.installPath + "/web_server/apps/auth.js");
    var lr = lauth.updateUser(lname, { authLevel: lvl });
    if (lr.error) { lu.fprintf(lu.stderr, "%s: %s\n", lname, lr.error); process.exit(1); }
    var ls = lauth.refreshSessions(lname);
    lu.printf("%s is now %s (%d signed-in session%s updated)\n", lr.username, lvl === 0 ? "an administrator" : "an ordinary user",
              ls.updated || 0, ls.updated === 1 ? "" : "s");

} else if (process.argv[2] == "llm") {

    /* the models Rampart Studio runs with rampart's llama-server, the chat model and the prompt
       enhancer (pup) (studio.sh):
         llm autostart   start each that was running when Rampart Studio stopped, and wait for it
                         to load (the engine starts after them and sizes itself to what is left)
         llm stop        stop them (they start again with Rampart Studio)
         llm hasgpu      "yes" when the chat model and the image model take turns on one GPU and
                         it is the chat model's: the engine then starts without its model
         llm status      a line each                                                 */
    var u = rampart.utils, llm = require(process.scriptPath + "/lib/studio-llamaserver.js");
    var what = process.argv[3], r;
    var parts = [["Chat model", llm, "llm/llama.log"], ["Prompt enhancer (pup)", llm.pup, "llm/pup/llama.log"]];
    if (what == "autostart") {
        /* PROMPT_ENHANCER=pup and pup never started (a new install, or one from before pup ran in a
           llama-server): start it, on the web server's GPU (ENHANCER_GPU) */
        if ((llm.confValue("PROMPT_ENHANCER") || process.env.RIS_PROMPT_ENHANCER || "pup") === "pup" && !llm.pup.config()) {
            weightsDir = u.realPath(process.scriptPath + "/../weights");
            var pc = require(process.scriptPath + "/lib/studio-captions.js").pupConfig("");
            if (u.stat(pc.model)) { pc.running = true; llm.pup.saveConfig(pc); }
        }
        parts.forEach(function (x) {
            /* the chat model and the image model taking turns on one GPU (lib/studio-gputurns.js): no pup */
            if (x[1] === llm.pup) {
                var shared = false;
                try { shared = require(process.scriptPath + "/lib/studio-gputurns.js").info().active; } catch (e) {}
                if (shared) return u.printf("%s: not used while the chat model and the image model share the GPU\n", x[0]);
            }
            r = x[1].autostart();
            if (r.error) return u.fprintf(u.stderr, "%s: %s\n", x[0], r.error);
            if (r.skipped) return;
            var st0 = x[1].status();
            u.printf("%s: loading %s (http://%s:%d)...\n", x[0], x[1].config().name, st0.host, st0.port);
            var t0 = Date.now(), st;
            while ((st = x[1].status()).state === "loading" && Date.now() - t0 < 300000) u.sleep(1);
            u.printf("%s: %s\n", x[0], st.state === "ready" ? "ready" : st.state === "loading" ? "still loading; going on" :
                     "did not start (" + st.state + "); see web_server/data/" + x[2]);
        });
    } else if (what == "hasgpu") {
        var turns = require(process.scriptPath + "/lib/studio-gputurns.js");
        u.printf("%s\n", turns.active() && turns.chatOnGpu() ? "yes" : "no");
    } else if (what == "stop") {
        parts.forEach(function (x) {
            if (x[1].status().running) { x[1].stop({ keep: true }); u.printf("%s stopped\n", x[0]); }
        });
    } else if (what == "status") {
        parts.forEach(function (x) {
            var st = x[1].status();
            if (st.state == "stopped") {
                if (x[1] === llm || st.paused) u.printf("%s (rampart's llama-server): not running%s\n", x[0],
                                                       st.paused ? " (" + st.config.name + " starts again with Rampart Studio)" : "");
            } else u.printf("%s (%s): %s, %s, http://%s:%d%s\n", x[0],
                            st.engine === "momoe" ? "MoMoE" + (st.momoe && st.momoe.version ? " " + st.momoe.version : "") : "rampart's llama-server",
                            st.config.name, st.state, st.host, st.port, st.config.gpu ? ", GPU " + st.config.gpu : "");
        });
    } else {
        u.fprintf(u.stderr, "usage: rampart web_server_conf.js llm autostart|stop|hasgpu|status\n");
        process.exit(1);
    }

} else {

    // normal command line use:
    var webserver = require("rampart-webserver");
    if (webserver.bundleSetup)          // not in rampart before 0.7.2
        webserver.bundleSetup(serverConf);
    webserver.web_server_conf(serverConf);

}
