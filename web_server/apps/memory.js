/*  The Memory page's API, at /apps/memory/...: the signed-in user's own memory (lib/studio-memory.js).  The
    path is protected (auth-conf.js), so req.userAuth is always set; POSTs need the X-CSRF-Token header.

      me.json             who is signed in, the CSRF token, whether memory is offered here and on for them,
                          what is stored, and the kinds
      memories.json       ?q=&kind=&source=chat|app|settings&sort=new|best&page=&per=  -> a page of the current
                          memories: {total, page, per, items: [{id, kind, title (as written), heading (the title, or the first words), text, keywords, source, from, created,
                          updated, pinned, versions}]}  (from: where it came from, in words: a chat's title, an
                          app's name, "added here")
      versions.json       ?id=  -> {memory, versions: [the earlier versions, newest first]}
      save.json           POST {id?, title, text, kind, pinned, replaces?, force?}: a change to memory id, or a new memory
                          -> {saved}; a new one like saved ones -> {related: [them]} and nothing saved, to be sent
                          again with replaces (the id it corrects: replaced) or force (a different fact)
      forget.json         POST {id}: forget it, with its earlier versions -> {forgotten}
      conversations.json  ?q=&page=&per=  -> past conversations matching q: {total, page, per, summaries, items}
*/

rampart.globalize(rampart.utils);

var lib = process.scriptPath + "/lib/";
var store = require(lib + "studio-store.js");

function mem() { return require(lib + "studio-memory.js"); }

function body(req) {
    var c = req.postData && req.postData.content;
    return c && typeof c == "object" ? c : {};
}

function fail(status, message) {
    return { json: { error: message }, status: status };
}

function offered() { return store.settings().memory !== false; }

/* the user's chats' titles, by id (for where a memory came from) */
function titles(user) {
    var out = {};
    try { store.list(user).forEach(function (m) { out[m.id] = m.title; }); } catch (e) {}
    return out;
}

function from(src, t) {
    src = String(src || "");
    if (!src) return "";
    if (src === "settings") return "added here";
    if (/^app:/.test(src)) return "from " + src.slice(4);
    return t[src] ? "chat: " + t[src] : "a chat (since deleted, or kept in a browser)";
}

function guard(fn) {
    return function (req) {
        if (!offered()) return fail(409, "Memory is turned off on this server.");
        try { return fn(req, req.userAuth.username); }
        catch (e) { return fail(500, e.message); }
    };
}

module.exports = {
    "/me.json": function (req) {
        var user = req.userAuth.username, m = store.userRec(user).memory, stats = null;
        if (offered()) try { stats = mem().stats(user); } catch (e) {}
        return { json: { user: user, admin: req.userAuth.authLevel === 0, csrf: req.userAuth.csrfToken,
                         offered: offered(), memory: m, stats: stats, kinds: offered() ? mem().KINDS : [],
                         storage: store.settings().storage } };
    },

    "/memories.json": guard(function (req, user) {
        var p = req.params, t = titles(user);
        var r = mem().page(user, { q: String(p.q || "").slice(0, 300), kind: p.kind, source: p.source, sort: p.sort,
                                   page: parseInt(p.page, 10) || 1, per: parseInt(p.per, 10) || 20 });
        r.items.forEach(function (x) { x.from = from(x.source, t); x.heading = mem().titleOf(x); x.conv = /^(app:|settings$)/.test(x.source) || !x.source ? null : x.source; });
        return { json: r };
    }),

    "/versions.json": guard(function (req, user) {
        var m = mem().get(user, String(req.params.id || ""));
        if (!m) return fail(404, "no such memory");
        var t = titles(user);
        m.from = from(m.source, t); m.heading = mem().titleOf(m);
        var v = mem().versions(user, m.id);
        v.forEach(function (x) { x.from = from(x.source, t); x.heading = mem().titleOf(x); });
        return { json: { memory: m, versions: v } };
    }),

    "/save.json": guard(function (req, user) {
        if (req.method !== "POST") return fail(405, "POST only");
        var b = body(req), text = typeof b.text == "string" ? b.text.trim() : undefined, r;
        var title = typeof b.title == "string" ? b.title : undefined;
        if (b.id) {
            var old = mem().get(user, String(b.id));
            if (!old) return fail(404, "no such memory");
            if (old.superseded) return fail(409, "That memory has been changed meanwhile; reload the list.");
            r = mem().update(user, old.id, { title: title, text: text, kind: b.kind, pinned: b.pinned,
                                             source: text !== undefined && text !== old.text ? "settings" : undefined });
        } else if (b.replaces) {
            var was = mem().get(user, String(b.replaces));
            if (!was || was.superseded) return fail(409, "That memory has been changed meanwhile; reload the list.");
            if (!text) return fail(400, "nothing to remember");
            r = mem().update(user, was.id, { title: title, text: text, kind: b.kind, source: "settings" });
        } else {
            if (!text) return fail(400, "nothing to remember");
            r = mem().save(user, { title: title, text: text, kind: b.kind, pinned: !!b.pinned, source: "settings", force: !!b.force });
            if (r.duplicate) return fail(409, "Exactly this is saved already: " + r.duplicate.text);
            if (r.related) return { json: { related: r.related.map(function (x) { x.heading = mem().titleOf(x); return x; }) } };
        }
        return r.error ? fail(400, r.error) : { json: r };
    }),

    "/forget.json": guard(function (req, user) {
        if (req.method !== "POST") return fail(405, "POST only");
        return { json: mem().forget(user, String(body(req).id || "")) };
    }),

    "/conversations.json": guard(function (req, user) {
        var p = req.params;
        return { json: mem().convPage(user, String(p.q || "").slice(0, 300), { page: parseInt(p.page, 10) || 1, per: parseInt(p.per, 10) || 20 }) };
    })
};
