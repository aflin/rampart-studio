/* Server-side storage (LMDB): admin settings, MCP server definitions and,
   when the admin turns it on, users' conversations. */

var Lmdb = require("rampart-lmdb");
var db = null;

/* userMcp, userModels: whether ordinary users may add their own; imageModelSwitch: whether
   they may switch Rampart Studio's image model (which switches it for everyone) */
var DEFAULTS = { storage: "server", webSearch: true, rampartDocs: true, defaultModel: null, userMcp: false, mcpServers: [],
                 userModels: false, models: [], imageModelSwitch: false,
                 /* the code sandbox (studio-sandbox.js): off until an administrator turns it on */
                 sandbox: false, sandboxUsers: "admins", sandboxApproval: "ask", sandboxTimeout: 120,
                 sandboxMemory: 2048, sandboxDisk: 2048, sandboxExpire: 30, sandboxBgMax: 1800, sandboxBgCount: 3,
                 sandboxRounds: 60, sandboxNet: "off",
                 /* memory (lib/studio-memory.js): offered to users, who each turn it on for themselves */
                 memory: true,
                 /* may users have their chats read afterwards for memories and summaries (memory-job.js learn)?  Off
                    until an administrator allows it: one or two more requests to the model per chat */
                 memoryReader: false };

function open() {
    if (db) return db;
    db = new Lmdb.init(serverConf.dataRoot + "/chat", true,
                       { conversion: "json", mapSize: 4096, growOnPut: true });
    db.openDb("settings", true);
    db.openDb("users", true);       /* each user's MCP choice and servers */
    db.openDb("meta", true);        /* one small record per conversation */
    db.openDb("convs", true);       /* the conversations themselves */
    db.openDb("memshown", true);    /* what each chat was told is saved in memory (shown()) */
    db.openDb("apptokens", true);   /* tokens for other apps (apps/mcp.js): "h/<sha256>" and "u/<user>/<id>" */
    return db;
}

function settings() {
    var s = open().get("settings", "app") || {};
    for (var k in DEFAULTS)
        if (s[k] === undefined) s[k] = DEFAULTS[k];
    return s;
}

function saveSettings(s) {
    open().put("settings", "app", s);
}

/* what a user has chosen and added: {selected: [server ids], servers: [own
   MCP servers], model: chosen model id, models: [own models]} */
function userRec(user) {
    var r = open().get("users", encodeURIComponent(user)) || {};
    return { selected: r.selected || [], servers: r.servers || [],
             model: r.model || "", models: r.models || [], memory: memorySettings(r.memory) };
}

/* a user's memory settings, all off until they turn them on: on (the profile, the memory tools, "remember
   X"), autoSave (the model saves what seems worth keeping as they chat), searchConvs (their chats kept here are
   indexed so the model can recall them), readChats (each chat is read once more when it is idle, for memories, and
   for a summary with searchConvs: only while the administrator allows it) */
function memorySettings(m) {
    m = m || {};
    return { on: !!m.on, autoSave: !!m.autoSave, searchConvs: !!m.searchConvs, readChats: !!m.readChats };
}

/* is user's conversation indexed for memory: allowed here, the user's Memory and "Search my past
   conversations" on, and not an incognito chat (those stay in the browser anyway) */
function indexes(user, conv) {
    if (settings().memory === false || (conv && (conv.incognito || conv.memory === false))) return false;
    var m = userRec(user).memory;
    return m.on && m.searchConvs;
}

function saveUserRec(user, r) {
    open().put("users", encodeURIComponent(user), r);
}

/* keys are "<user>/<id>"; the user part is escaped so it cannot hold a "/" */
function key(user, id) {
    return encodeURIComponent(user) + "/" + id;
}

function validId(id) {
    return typeof id == "string" && /^[A-Za-z0-9_\-]{1,64}$/.test(id);
}

function list(user) {
    var all = open().get("meta", encodeURIComponent(user) + "/", "*") || {};
    return Object.keys(all).map(function (k) { return all[k]; })
        .sort(function (a, b) { return (b.updated || 0) - (a.updated || 0); });
}

function load(user, id) {
    return validId(id) ? open().get("convs", key(user, id)) || null : null;
}

/* will memory read this chat once it is idle (memory-job.js learn): allowed here, turned on by the user, and not an
   incognito chat or one with Memory off */
function learns(user, conv) {
    var s = settings();
    if (s.memory === false || !s.memoryReader || !conv || conv.incognito || conv.memory === false) return false;
    var m = userRec(user).memory;
    return m.on && m.readChats;
}

/* admin: the user is an administrator (for the model the memory job reads the chat with) */
function save(user, conv, admin) {
    if (!conv || !validId(conv.id) || !Array.isArray(conv.messages)) return false;
    open().put("convs", key(user, conv.id), conv);
    if (indexes(user, conv)) {
        /* memory's index of it (only what is new since last time); a failure there never loses the chat */
        try { require(process.scriptPath + "/lib/studio-memory.js").indexConversation(user, conv); } catch (e) {}
    } else if (conv.memory === false) {
        /* Memory turned off for this chat: out of the index of past chats (if it was in it) */
        try { require(process.scriptPath + "/lib/studio-memory.js").unindexConversation(user, conv.id); } catch (e) {}
    }
    if (learns(user, conv)) {
        /* to be read once it is idle, by the memory job (started if it is not running) */
        try {
            var mem = require(process.scriptPath + "/lib/studio-memory.js");
            mem.enqueue(user, admin, conv.id);
            if (!mem.learnerPid())
                require(process.scriptPath + "/lib/studio-llamaserver.js").launch(process.scriptPath,
                    ["env", "RIS_DATA_ROOT=" + serverConf.dataRoot, process.installPath + "/bin/rampart",
                     process.scriptPath + "/memory-job.js", "learn"], serverConf.dataRoot + "/memory/learn.out");
        } catch (e) {}
    }
    open().put("meta", key(user, conv.id), {
        id: conv.id, title: String(conv.title || "New chat").slice(0, 200),
        pinned: !!conv.pinned, created: +conv.created || 0, updated: +conv.updated || 0
    });
    return true;
}

function remove(user, id) {
    if (!validId(id)) return false;
    open().del("convs", key(user, id));
    open().del("meta", key(user, id));
    open().del("memshown", key(user, id));
    try { require(process.scriptPath + "/lib/studio-memory.js").unindexConversation(user, id); } catch (e) {}
    return true;
}

/* what a chat was told is saved in memory (lib/studio-memorytools.js shown()): {text, live, calls, at}.  The newest
   SHOWN_MAX per user are kept: a chat kept in the browser is deleted there, and this would stay */
var SHOWN_MAX = 100;

function shown(user, id) {
    return validId(id) ? open().get("memshown", key(user, id)) || null : null;
}

function saveShown(user, id, rec) {
    if (!validId(id)) return;
    var fresh = !shown(user, id);
    rec.at = Date.now();
    open().put("memshown", key(user, id), rec);
    if (!fresh) return;
    var all = open().get("memshown", encodeURIComponent(user) + "/", "*") || {}, keys = Object.keys(all);
    if (keys.length > SHOWN_MAX)
        keys.sort(function (a, b) { return (all[a].at || 0) - (all[b].at || 0); }).slice(0, keys.length - SHOWN_MAX)
            .forEach(function (k) { open().del("memshown", k); });
}

/* something was forgotten: no copy of it stays in any chat's */
function dropShown(user) {
    Object.keys(open().get("memshown", encodeURIComponent(user) + "/", "*") || {}).forEach(function (k) { open().del("memshown", k); });
}

/* conversations whose title or text contains q */
function search(user, q) {
    q = String(q || "").toLowerCase();
    return list(user).filter(function (m) {
        if (m.title.toLowerCase().indexOf(q) >= 0) return true;
        var c = load(user, m.id);
        return !!c && c.messages.some(function (msg) {
            if (String(msg.content || "").toLowerCase().indexOf(q) >= 0) return true;
            return (msg.parts || []).some(function (p) {
                return p.type == "text" && String(p.text).toLowerCase().indexOf(q) >= 0;
            });
        });
    });
}

/* ---- tokens for other apps (the memory MCP server, apps/mcp.js) ----
   A token is shown once, when it is made; only its SHA-256 is kept: "h/<hash>" -> {user, id, name, created,
   used} to find its user, "u/<user>/<id>" -> {id, name, created, hash} to list and revoke a user's tokens. */

var TOKEN_MAX = 20;     /* per user */

function tokenHash(token) {
    return require("rampart-crypto").sha256(String(token));
}

function tokens(user) {
    var all = open().get("apptokens", "u/" + encodeURIComponent(user) + "/", "*") || {};
    return Object.keys(all).map(function (k) {
        var t = all[k], h = open().get("apptokens", "h/" + t.hash) || {};
        return { id: t.id, name: t.name, created: t.created, used: h.used || 0 };
    }).sort(function (a, b) { return b.created - a.created; });
}

/* a new token for user, called name -> {token, id, name, created} or {error} */
function addToken(user, name) {
    name = String(name || "").replace(/[\r\n\0]+/g, " ").trim().slice(0, 60) || "app";
    if (tokens(user).length >= TOKEN_MAX) return { error: "at most " + TOKEN_MAX + " tokens: revoke one first" };
    var token = "rsm_" + require("rampart-crypto").rand(24, false), hash = tokenHash(token), id = hash.slice(0, 12);
    var rec = { id: id, name: name, created: Date.now() };
    open().put("apptokens", "h/" + hash, { user: String(user), id: id, name: name, created: rec.created, used: 0 });
    open().put("apptokens", "u/" + encodeURIComponent(user) + "/" + id, { id: id, name: name, created: rec.created, hash: hash });
    return { token: token, id: id, name: name, created: rec.created };
}

function removeToken(user, id) {
    if (!/^[0-9a-f]{12}$/.test(String(id))) return false;
    var k = "u/" + encodeURIComponent(user) + "/" + id, t = open().get("apptokens", k);
    if (!t) return false;
    open().del("apptokens", "h/" + t.hash);
    open().del("apptokens", k);
    return true;
}

/* does the account a token was made for still exist?  Accounts are deleted in rampart's own pages, which know nothing of
   tokens; and one made later under the same name is another person's, which an older token never reaches */
function accountOf(h) {
    var a = require(process.installPath + "/web_server/apps/auth.js").getUser(h.user);
    return !!a && !(a.authLevel > 50) && !(+a.created > h.created / 1000 + 1);
}

/* the user a token belongs to -> {user, id, name} or null (and when it was last used, at most once a minute) */
function tokenUser(token) {
    token = String(token || "");
    if (!/^rsm_[0-9a-f]{48}$/.test(token)) return null;
    var hash = tokenHash(token), h = open().get("apptokens", "h/" + hash);
    if (!h || !h.user || !accountOf(h)) return null;
    var now = Date.now();
    if (now - (h.used || 0) > 60000) { h.used = now; open().put("apptokens", "h/" + hash, h); }
    return { user: h.user, id: h.id, name: h.name };
}

module.exports = { tokens: tokens, addToken: addToken, removeToken: removeToken, tokenUser: tokenUser,
                   settings: settings, saveSettings: saveSettings,
                   userRec: userRec, saveUserRec: saveUserRec, memorySettings: memorySettings, indexes: indexes, learns: learns, list: list,
                   load: load, save: save, remove: remove, search: search,
                   shown: shown, saveShown: saveShown, dropShown: dropShown };
