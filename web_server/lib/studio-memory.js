/* Rampart Studio: the memory store (rampart-sql / Texis), for the chat's memory tools and the Memory
   settings.  Keyword search only: Texis LIKEP, ranked, with snippets around what matched (abstract());
   measured against hybrid keyword+vector search and SQLite FTS5 on LongMemEval (memtest/RESULTS.md),
   where vectors gained nothing and abstract()'s snippets beat FTS5's.

   One database, web_server/data/memory/, with each user's own tables (named from the user: see tables()):
     m_<user>    what was saved: (id, kind, title, text, keywords, source, created, updated, superseded, pinned).
                 title: a few words naming it, written with it ('Daughter Emma', 'Metric units'), for the
                 index of memories at the start of a chat (index()) and the Memory page.
                 kind: preference | fact | project | instruction | note.  An update writes a new row and
                 marks the old one superseded by it (the history stays until forgotten).
     r_<user>    the user's conversations kept on the server, one row per exchange (a user's message and
                 the reply): (conv, rnd, at, title, body), when the user has "Search my past
                 conversations" on (lib/studio-store.js indexes them as they are saved).
     s_<user>    one summary per conversation, written after it goes idle (conv, at, title, body).
   A table per user: no user's rows crowd another's out of LIKEP's ranked candidates (likeprows), a
   user's searches keep their own pages in cache, and forgetting a user's memory is a DROP TABLE.  A
   user's tables are made on their first write; until then their searches find nothing.

   Word expressions: the default ([\uword]{2,99}) and one that keeps % $ @ : / inside words, so prices,
   percentages, times, e-mail addresses, URLs and paths match as written; queries keep those characters
   too (kwQuery).  minWordLen 5: suffixes stripped, so word forms match.  Each fulltext index is kept
   current by Texis's index monitor (scheduleUpdate); rows added since its last pass are scanned
   directly, so a search never misses them. */

rampart.globalize(rampart.utils);
var Sql = require("rampart-sql");

var DIR = serverConf.dataRoot + "/memory";
var KINDS = ["preference", "fact", "project", "instruction", "note"];
/* what each is, for the models that write them.  Preferences and instructions go into every chat (profile()), so passing
   interests must not be among them */
var KIND_HELP = "instruction: something they told the assistant to do or not do in general; preference: how answers and " +
    "suggestions to them should always be (units, language, length and style of answers, diet, tools they insist on); " +
    "fact: anything else about them, also their interests, hobbies, tastes, habits, people and what they own or like; " +
    "project: something they are working on or planning; note: the rest";
/* the fulltext index's word expressions (a table past INDEX_AT): words, then code-like tokens whole (from the
   Keep's corpus work: RIS_MEMORY_IDLE, momoe-cuda, C++, C#, $800, 20%), decimals (0.8.1, 17.61), and the languages
   C, R and D.  No ':' or '/' in a class: they glue paths to file names (lib/studio-memory.js would not be found as
   studio-memory.js).  URLs, paths, host:port, email addresses and domains are found through the query instead
   (phrased()).  Measured on this project's own history, phase 5. */
var WORDS = "('[\\uword]{2,99}', '[\\uword$%@\\-_+#]{2,99}', '[0-9]{1,18}\\.[0-9]{1,18}', '\\bound[cCrRdD]\\bound')";
/* allinear: LIKEP may read a table that has no fulltext index (a small one: see ensure()) */
var SETTINGS = { qMinWordLen: 1, minWordLen: 5, likeprows: 300, allinear: true };

/* making the database or a table: one of the server's threads and processes at a time (mkdir is atomic).  make() runs
   when done() is still false once it is this one's turn */
function once(done, make) {
    var lock = DIR + ".making";
    for (var i = 0; i < 150 && !done(); i++) {
        if (exec("mkdir", lock).exitStatus !== 0) {
            var l = stat(lock);
            if (l && Date.now() - l.mtime.getTime() > 10000) exec("rmdir", lock);       /* left by a crash */
            sleep(0.1);
            continue;
        }
        try { if (!done()) make(); } finally { exec("rmdir", lock); }
        return;
    }
}

/* the database, if there is none.  Texis makes one only in an empty folder, and this one also holds the reader's pid
   file and log, the queue and the jobs, any of which may be there first (the folder cleared while Rampart Studio runs):
   so it is made beside it and moved in, SYSTABLES last */
function makeDb() {
    var there = DIR + "/SYSTABLES.tbl", fresh = DIR + ".new";
    if (stat(there)) return;
    mkdir(DIR);
    once(function () { return !!stat(there); }, function () {
        exec("rm", "-rf", fresh);
        var c = new Sql.connection(fresh, true);
        c.close();
        readDir(fresh, true).filter(function (n) { return n !== "." && n !== ".." && n !== "SYSTABLES.tbl"; })
            .forEach(function (n) { rename(fresh + "/" + n, DIR + "/" + n); });
        rename(fresh + "/SYSTABLES.tbl", there);
        exec("rm", "-rf", fresh);
    });
}

var conn = null;
function db() {
    if (conn) return conn;
    makeDb();
    conn = new Sql.connection(DIR, true);
    conn.set(SETTINGS);
    return conn;
}

/* the user's table names.  Each user has a key of their own, kept in the registry table memusers
   (uid -> key): up to 12 of the name's letters and digits, a hash of the whole name, and a number when
   that key is another user's already, so no two users can ever share tables (user names may hold
   . @ - and other characters, and differ only in those, which table names cannot).  Every name is
   checked again where it is used (safe()), so nothing but [a-z0-9_] reaches the SQL. */
var keys = {};
function userKey(uid) {
    var s = String(uid);
    if (keys[s]) return keys[s];
    var c = db();
    /* (each table's last index is made last: a table is there for others once that is) */
    var ready = function () { return hasIndex("memusers_ukey"); };
    if (!ready()) once(ready, function () {
        if (!has("memusers")) c.exec("create table memusers (uid varchar(200), ukey varchar(40))");
        if (!hasIndex("memusers_uid")) c.exec("create unique index memusers_uid on memusers(uid)");
        c.exec("create unique index memusers_ukey on memusers(ukey)");
    });
    var r = c.one("select ukey from memusers where uid = ?", [s]);
    if (!r) {
        var h = 2166136261;
        for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = (h * 16777619) >>> 0; }
        var base = s.toLowerCase().replace(/[^a-z0-9]/g, "").slice(0, 12) + "_" + ("0000000" + h.toString(16)).slice(-8), key = base;
        for (var n = 2; c.one("select uid from memusers where ukey = ?", [key]); n++) key = base + "_" + n;
        try { c.exec("insert into memusers values (?, ?)", [s, key]); } catch (e) {}      /* another one just did */
        r = c.one("select ukey from memusers where uid = ?", [s]);
    }
    return (keys[s] = r.ukey);
}
function safe(t) {
    if (!/^[msr]_[a-z0-9_]{1,40}$/.test(t)) throw new Error("memory: not a table name: " + t);
    return t;
}
function tables(uid) {
    var key = userKey(uid);
    return { m: safe("m_" + key), r: safe("r_" + key), s: safe("s_" + key) };
}

/* is there a table t?  Asked each time (0.15 ms), never remembered: another of the server's threads or processes
   may have dropped it since ("Forget all memories"), or made it again */
function has(t) {
    return !!db().one("select NAME from SYSTABLES where NAME = ?", [t]);
}

function hasIndex(x) { return !!db().one("select NAME from SYSINDEX where NAME = ?", [x]); }

/* make a user's table on its first write.  A small table has no fulltext index: LIKEP reads it whole
   (allinear), in a few milliseconds and always up to date.  grown() adds the index when the table passes
   INDEX_AT rows (measured, phase 5: below ~2,000 rows a search without it takes at most ~0.25 s and finds
   the same answers). */
var INDEX_AT = 2000;
var FIELDS = { m: "title\\text\\keywords", r: "body", s: "title\\body" };
function ensure(t, kind) {
    safe(t);
    if (has(t)) return;
    once(function () { return has(t); }, function () { create(t, kind); });
}
function create(t, kind) {
    var c = db();
    if (kind === "m") {
        c.exec("create table " + t + " (id varchar(24), kind varchar(16), title varchar(100), text varchar(2000), keywords varchar(500), source varchar(64), " +
               "created int64, updated int64, superseded varchar(24), pinned int)");
        c.exec("create unique index " + t + "_id on " + t + "(id)");
    } else if (kind === "r") {
        c.exec("create table " + t + " (conv varchar(64), rnd int, at int64, title varchar(200), body varchar(16000))");
        c.exec("create index " + t + "_conv on " + t + "(conv)");
    } else {
        c.exec("create table " + t + " (conv varchar(64), at int64, title varchar(200), body varchar(4000))");
        c.exec("create index " + t + "_conv on " + t + "(conv)");
    }
}

/* rows were added to t: once it is big enough, its fulltext index (counted every 100 rows added) */
var added = {};
function grown(t, kind, n) {
    added[t] = (added[t] || 0) + (n || 1);
    if (added[t] < 100) return;
    added[t] = 0;
    var c = db(), ix = t + "_x";
    if (hasFulltext(t)) return;
    var rows = (c.one("select count(*) n from " + t) || {}).n || 0;
    if (rows < INDEX_AT) return;
    c.exec("create fulltext index " + ix + " on " + t + "(" + FIELDS[kind] + ") with wordexpressions " + WORDS);
    /* the index monitor merges new rows into it (hourly, when more than 100 are waiting); until then they are read whole */
    try { c.scheduleUpdate(ix, "now", "hourly", 100); } catch (e) {}
}

function drop(t) {
    safe(t);
    if (!has(t)) return 0;
    var n = db().one("select count(*) n from " + t);
    db().exec("drop table " + t);
    delete added[t];
    return n ? n.n : 0;
}

function newId() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

/* letters beyond ASCII, for the regular expressions here (this JavaScript has no \p{L}): accented Latin, Greek, Cyrillic,
   Hebrew, Arabic, Indic, CJK..., without the general and CJK punctuation between them */
var LETTERS = "\u00c0-\u1fff\u2c00-\u2dff\u3040-\ud7ff\uf900-\ufdff\ufe70-\ufefc\uff10-\uff19\uff21-\uff3a\uff41-\uff5a\uff66-\uffdc";
var NOT_QUERY = new RegExp("[^\\w" + LETTERS + "%$@:\\/.+#-]", "g"), NOT_WORDS = new RegExp("[^\\w" + LETTERS + "%$@:\\/.-]+", "g"),
    NOT_PIECE = new RegExp("[^\\w" + LETTERS + "]+"), W_ = "[\\w" + LETTERS,       /* W_: open, for more characters and the ] */
    EMAIL = new RegExp("^" + W_ + ".+\\-]+@" + W_ + "\\-]+(\\." + W_ + "\\-]+)+$"),
    DOMAIN = new RegExp("^" + W_ + "\\-]+(\\." + W_ + "\\-]+)*\\.[a-z]{2,24}$", "i"), PORT = new RegExp("^" + W_ + ".\\-]+:\\d");

/* a query for LIKEP: words, numbers and "quoted phrases".  The characters of code-like tokens (% $ @ _ - + #,
   and : / . inside words) are kept; Metamorph's operators are never passed through: a leading + - = ~ / @ % # *,
   and . : / - at a word's end, are dropped, so what the model writes is always read as plain words (C++ and C#
   keep their ending) */
function kwQuery(q) {
    q = String(q || "").replace(/[‘’]/g, "'").replace(/[“”]/g, '"');
    var parts = [], re = /"([^"]*)"|(\S+)/g, m;
    function clean(w) {
        w = w.replace(/'s$/i, "").replace(NOT_QUERY, " ");
        return w.split(/\s+/).map(function (x) {
            return x.replace(/^[-+=~\/@%#*.:]+/, "").replace(/[.:\/-]+$/, "");
        }).filter(function (x) { return x && !/^w\/\d*$/i.test(x); });
    }
    while ((m = re.exec(q))) {
        if (m[1] !== undefined) {
            var ph = clean(m[1]).join(" ");
            if (ph) parts.push(ph.indexOf(" ") > 0 ? '"' + ph + '"' : ph);
        } else clean(m[2]).forEach(function (x) { parts.push(x); });
    }
    return parts.join(" ");
}

/* an address-like query word as a phrase of its pieces, for a table with a fulltext index: a URL, path or
   host:port ("https://rampart.dev/install-studio.sh" -> "rampart dev install studio sh"), an email address
   ("jane.doe@uni-heidelberg.de" -> "jane doe uni heidelberg de"), or a domain or file name ending in letters
   ("example.com", "studio-memory.js"; not "Qwen3.6" or "0.8.1").  Through the index that finds it however it is
   written in the text (a trailing / or ., with or without the scheme, in <brackets>) and by its parts (jane.doe,
   example.com).  A table read whole (no index) finds the word as written, and the phrase would not match there.
   Measured on this project's history and on synthetic addresses, phase 5. */
function phrased(q) {
    return String(q || "").replace(/"[^"]*"|\S+/g, function (w) {
        if (w.charAt(0) === '"') return w;
        var x = w.replace(/^[(<\[]+|[)>\],;.:!?]+$/g, "");
        if (!(x.indexOf("/") >= 0 || PORT.test(x) || EMAIL.test(x) || DOMAIN.test(x))) return w;
        var pieces = x.replace(/^[a-z]{3,5}:\/\//i, "").split(NOT_PIECE).filter(Boolean);
        return pieces.length > 1 ? '"' + pieces.join(" ") + '"' : (pieces[0] || "");
    });
}

/* the LIKEP query for table t */
function queryFor(t, q) {
    var kq = kwQuery(q);
    return kq && hasFulltext(t) ? kwQuery(phrased(q)) || kq : kq;
}

/* a search Texis could not use at all: only noise words ("the and of"), so no index entry (count -1) */
/* nothing found because the query had only very common words?  Only an index can tell: without one (a small
   table, read whole) Texis reports no counts for any query, and "nothing found" is just that */
function onlyNoise(r, t) {
    var ci = (r && r.countInfo) || {};
    return (!r || !r.rows || !r.rows.length) && ci.indexCount < 0 && ci.rowsMatchedMin < 0 && hasFulltext(t);
}
function hasFulltext(t) {
    return hasIndex(t + "_x");
}

function countOf(r) {
    var ci = (r && r.countInfo) || {}, c = ci.rowsMatchedMin >= 0 ? ci.rowsMatchedMin : ci.indexCount;
    var n = (r && r.rows) ? r.rows.length : 0;
    return typeof c === "number" && c >= 0 ? Math.max(c, n) : n;
}

/* ---- saved memories ---- */

function words(t) {
    var o = {};
    String(t || "").toLowerCase().replace(NOT_WORDS, " ").split(/\s+/).forEach(function (w) {
        w = w.replace(/^[.:\/-]+|[.:\/-]+$/g, "");        /* "units." is "units"; "8.5" and "10.0.0.9" are kept */
        if (w.length > 2 || (w && w.charCodeAt(0) >= 0x3040)) o[w] = 1;     /* a Chinese or Japanese word may be one character */
    });
    return o;
}
/* how alike a new text b is to a saved one a (0..1): shared words over all words, or, when b has at least
   three words, the part of b's words that a has too (b says nothing a does not: "Owns a DS1522+ NAS" is in
   "Owns a DS1522+ NAS, not a DS920+") */
function alike(a, b) {
    var wa = words(a), wb = words(b), n = 0, all = {};
    for (var k in wa) { all[k] = 1; if (wb[k]) n++; }
    for (k in wb) all[k] = 1;
    var t = Object.keys(all).length, nb = Object.keys(wb).length;
    var j = t ? n / t : 0, inside = nb >= 3 ? n / nb : 0;
    return inside >= 0.9 ? Math.max(j, 0.75) : j;
}

/* a memory's title: as written with it, else its first words */
var TITLE_MAX = 60;
function cleanTitle(t) {
    return String(t || "").replace(/\s+/g, " ").replace(/^["'\s]+|["'.:;,\s]+$/g, "").slice(0, TITLE_MAX);
}
function titleOf(m) {
    if (m.title) return m.title;
    var w = String(m.text || "").replace(/^(the )?users? (is|has|prefers|wants|likes) /i, "").split(/\s+/).slice(0, 5).join(" ");
    return cleanTitle(w.length > 40 ? w.slice(0, 40) : w);
}

function row(r) {
    return { id: r.id, kind: r.kind, title: r.title || "", text: r.text, keywords: r.keywords || "", source: r.source || "", created: r.created,
             updated: r.updated, pinned: !!r.pinned, superseded: r.superseded || "" };
}

function get(uid, id) {
    var t = tables(uid).m;
    if (!has(t)) return null;
    var r = db().one("select * from " + t + " where id = ?", [String(id)]);
    return r ? row(r) : null;
}

/* the same words, as far as a duplicate goes: case, spacing and punctuation aside ("Prefers metric units." is
   "prefers metric units"); a "not" or "never" makes it different */
function sameText(a, b) {
    var n = function (x) { return String(x || "").toLowerCase().replace(/[^\w\u00c0-\uffff%$@:\/+#-]+/g, " ").trim(); };
    return n(a) === n(b);
}

/* the words that carry a memory's meaning: four letters or more, not filler ("Eats meat every day" -> eats, meat,
   every); a short fact said again in other words keeps few words in proportion, but these */
var FILLER = {};
("with that this from have their they them about into when what been were also only very much more some such than then " +
 "there these those will would your user users likes like wants prefers always never every each other being does done").split(" ")
    .forEach(function (w) { FILLER[w] = 1; });
function content(t) {
    var o = {}, w = words(t);
    for (var k in w) if ((k.length >= 4 || k.charCodeAt(0) >= 0x3040) && !FILLER[k]) o[k] = 1;
    return o;
}

/* the saved memories related to a new text: found by keywords, then related if they share two of these words, a
   third of the shorter one's, or 30% of all their words ("Is vegetarian and never eats meat" and "Eats meat every
   day": eats, meat; "always" or "never" counts for nothing here: that is for the caller to read).  Most alike
   first -> [memory + score] */
function related(uid, text, keywords, max) {
    var t = tables(uid).m;
    if (!has(t)) return [];
    var kq = queryFor(t, text + " " + (keywords || ""));
    if (!kq) return [];
    var cw = content(text), nc = Object.keys(cw).length;
    return db().exec("select * from " + t + " where superseded = '' and title\\text\\keywords likep ?", [kq], { maxRows: 8 }).rows
        .map(function (r) {
            var m = row(r), rw = content(r.text), nr = Object.keys(rw).length, shared = 0;
            for (var k in rw) if (cw[k]) shared++;
            m.shared = shared;
            m.score = Math.round(100 * Math.max(alike(r.text, text), alike(text, r.text))) / 100;
            m.isRelated = shared >= 2 || (shared >= 1 && shared >= Math.max(1, Math.min(nc, nr)) / 3) || m.score >= 0.3;
            return m;
        })
        .filter(function (m) { return m.isRelated; })
        .sort(function (a, b) { return b.shared - a.shared || b.score - a.score; })
        .slice(0, max || 3)
        .map(function (m) { delete m.isRelated; return m; });
}

/* save one: {kind, title, text, keywords, source, pinned, force, at}.  at (ms): when it was said, for one read
   from a chat later on (now, if left out): a memory's times say how recent what it says is.  The same text saved already: -> {duplicate: it}.
   Related memories saved already (they may say the same, or the opposite: "always" against "never"): nothing
   is saved -> {related: [memory + score]}, for the caller (the model, or the person) to decide: the same (no
   need), a correction of one (update() it), or a different fact (save again with force).  Else {saved}. */
function save(uid, m) {
    var t = tables(uid).m;
    var text = String(m.text || "").trim().slice(0, 2000), kind = KINDS.indexOf(m.kind) >= 0 ? m.kind : "note";
    if (!text) return { error: "nothing to remember" };
    ensure(t, "m");
    var near = related(uid, text, (m.title || "") + " " + (m.keywords || ""), 3);
    for (var i = 0; i < near.length; i++) if (sameText(near[i].text, text)) return { duplicate: near[i] };
    if (!m.force && near.length) return { related: near };
    var now = +m.at || Date.now(), id = newId();
    db().exec("insert into " + t + " values (?, ?, ?, ?, ?, ?, ?, ?, '', ?)",
              [id, kind, cleanTitle(m.title), text, String(m.keywords || "").slice(0, 500), String(m.source || "").slice(0, 64), now, now, m.pinned ? 1 : 0]);
    grown(t, "m");
    return { saved: get(uid, id) };
}

/* change one: a new row with the new text, the old one marked superseded by it -> {saved} or {error}.  Its time is
   m.at (when the new text was said) or now; one only pinned or given another kind keeps its time. */
function update(uid, id, m) {
    var t = tables(uid).m, old = get(uid, id);
    if (!old) return { error: "no such memory" };
    var text = m.text !== undefined ? String(m.text).trim().slice(0, 2000) : old.text;
    if (!text) return { error: "nothing to remember" };
    var now = +m.at || (text === old.text ? old.updated : Date.now()), nid = newId();
    db().exec("insert into " + t + " values (?, ?, ?, ?, ?, ?, ?, ?, '', ?)",
              [nid, KINDS.indexOf(m.kind) >= 0 ? m.kind : old.kind, m.title !== undefined && cleanTitle(m.title) ? cleanTitle(m.title) : old.title, text,
               String(m.keywords !== undefined ? m.keywords : old.keywords).slice(0, 500), String(m.source || old.source || "").slice(0, 64),
               old.created, now, (m.pinned !== undefined ? m.pinned : old.pinned) ? 1 : 0]);
    db().exec("update " + t + " set superseded = ? where id = ?", [nid, old.id]);
    grown(t, "m");
    return { saved: get(uid, nid) };
}

/* the copies of it that chats were given (studio-memorytools.js shown()) */
function dropShown(uid) {
    try { require(process.scriptPath + "/lib/studio-store.js").dropShown(uid); } catch (e) {}
}

/* forget one, with the history it replaced -> {forgotten: n} */
function forget(uid, id) {
    var t = tables(uid).m, n = 0, ids = [String(id)];
    if (!has(t)) return { forgotten: 0 };
    while (ids.length) {
        var cur = ids.pop();
        db().exec("select id from " + t + " where superseded = ?", [cur], { maxRows: 1000 }).rows.forEach(function (r) { ids.push(r.id); });
        n += db().exec("delete from " + t + " where id = ?", [cur]).rowCount || 0;
    }
    if (n) dropShown(uid);
    return { forgotten: n };
}

/* the current memories, for the settings page: {kind, q} filter, newest first */
function list(uid, opts) {
    opts = opts || {};
    var t = tables(uid).m;
    if (!has(t)) return [];
    var where = "superseded = ''", args = [], kq = queryFor(t, opts.q);
    if (opts.kind && KINDS.indexOf(opts.kind) >= 0) { where += " and kind = ?"; args.push(opts.kind); }
    if (kq) { where += " and title\\text\\keywords likep ?"; args.push(kq); }
    return db().exec("select * from " + t + " where " + where + (kq ? "" : " order by updated desc"), args,
                     { maxRows: opts.max || 500 }).rows.map(row);
}

/* ---- the Memory page (apps/memory.js) ---- */

/* the source filter: "chat" (saved in a chat), "app" (an app through the MCP server), "settings" (added by hand) */
function sourceWhere(src, args) {
    /* "app:..." as a range (";" follows ":"): no pattern syntax to get wrong */
    if (src === "app") return " and source >= 'app:' and source < 'app;'";
    if (src === "settings") return " and source = 'settings'";
    if (src === "chat") return " and source <> 'settings' and source <> '' and (source < 'app:' or source >= 'app;')";
    return "";
}

/* a page of the current memories: {q, kind, source, sort: "new"|"best", page (from 1), per} -> {total, page, per,
   items: [memory, with versions: how many earlier ones]}.  Newest first, or best match first for a search. */
function page(uid, opts) {
    opts = opts || {};
    var t = tables(uid).m, per = Math.max(1, Math.min(100, opts.per || 20)), pg = Math.max(1, opts.page || 1);
    if (!has(t)) return { total: 0, page: pg, per: per, items: [] };
    var where = "superseded = ''", args = [], kq = opts.q ? queryFor(t, opts.q) : "";
    if (opts.kind && KINDS.indexOf(opts.kind) >= 0) { where += " and kind = ?"; args.push(opts.kind); }
    where += sourceWhere(opts.source, args);
    if (kq) { where += " and title\\text\\keywords likep ?"; args.push(kq); }
    var total = (db().one("select count(*) n from " + t + " where " + where, args) || {}).n || 0;
    var order = kq && opts.sort !== "new" ? "" : " order by updated desc";
    var rows = db().exec("select * from " + t + " where " + where + order, args, { maxRows: per, skipRows: (pg - 1) * per }).rows.map(row);
    rows.forEach(function (m) { m.versions = versions(uid, m.id).length; });
    return { total: total, page: pg, per: per, items: rows };
}

/* the earlier versions of a memory (each changed into the next), newest first -> [memory] */
function versions(uid, id) {
    var t = tables(uid).m, out = [], cur = String(id), seen = {};
    if (!has(t)) return out;
    for (var i = 0; i < 200; i++) {
        var r = db().one("select * from " + t + " where superseded = ?", [cur]);
        if (!r || seen[r.id]) break;
        seen[r.id] = 1;
        out.push(row(r));
        cur = r.id;
    }
    return out;
}

/* a page of the user's past conversations matching q: {page, per, since, until} -> {total, page, per, summaries
   (the first page: chats whose summary matches), items: [{conv, title, at, rnd, text (snippet)}]} */
function convPage(uid, q, opts) {
    opts = opts || {};
    var tb = tables(uid), per = Math.max(1, Math.min(100, opts.per || 20)), pg = Math.max(1, opts.page || 1);
    var out = { total: 0, page: pg, per: per, summaries: [], items: [] };
    if (!kwQuery(q)) return out;
    function dates(where, args) {
        if (opts.since) { where += " and at >= ?"; args.push(+opts.since); }
        if (opts.until) { where += " and at <= ?"; args.push(+opts.until); }
        return where;
    }
    if (pg === 1 && has(tb.s)) {
        var sq = queryFor(tb.s, q), sa = [sq], sw = dates("title\\body likep ?", sa);
        out.summaries = db().exec("select conv, at, title, abstract(body, 400, 'querybest', ?) snip from " + tb.s + " where " + sw,
                                  [sq].concat(sa), { maxRows: 5 }).rows.map(function (x) {
            return { conv: x.conv, title: x.title, at: x.at, text: x.snip };
        });
    }
    if (has(tb.r)) {
        var rq = queryFor(tb.r, q), args = [rq], where = dates("body likep ?", args);
        out.total = (db().one("select count(*) n from " + tb.r + " where " + where, args) || {}).n || 0;
        out.items = db().exec("select conv, rnd, at, title, abstract(body, 600, 'querybest', ?) snip from " + tb.r + " where " + where,
                              [rq].concat(args), { maxRows: per, skipRows: (pg - 1) * per }).rows.map(function (x) {
            return { conv: x.conv, title: x.title, at: x.at, rnd: x.rnd, text: x.snip };
        });
    }
    return out;
}

/* search them: {kind, since, until (ms), k, snip} -> {count, rows: [{id, kind, text (snippet), updated, pinned}]} */
function search(uid, query, opts) {
    opts = opts || {};
    var t = tables(uid).m, kq = kwQuery(query);
    if (!kq) return { count: 0, rows: [], why: "only very common words" };
    if (!has(t)) return { count: 0, rows: [] };
    kq = queryFor(t, query);
    var where = "superseded = '' and title\\text\\keywords likep ?", args = [kq];
    if (opts.kind && KINDS.indexOf(opts.kind) >= 0) { where += " and kind = ?"; args.push(opts.kind); }
    if (opts.since) { where += " and updated >= ?"; args.push(+opts.since); }
    if (opts.until) { where += " and updated <= ?"; args.push(+opts.until); }
    var r = db().exec("select id, kind, title, text, updated, pinned, abstract(text, ?, 'querybest', ?) snip from " + t + " where " + where,
                      [opts.snip || 600, kq].concat(args), { maxRows: opts.k || 6, includeCounts: true });
    if (onlyNoise(r, t)) return { count: 0, rows: [], why: "only very common words" };
    return { count: countOf(r), rows: r.rows.map(function (x) {
        return { id: x.id, kind: x.kind, title: x.title || "", text: x.snip, updated: x.updated, pinned: !!x.pinned }; }) };
}

/* the profile for the start of a chat: pinned memories first, then preferences and instructions, newest
   first, up to maxChars (about 4 characters a token) -> [memory] */
function profile(uid, maxChars) {
    var t = tables(uid).m, out = [], used = 0;
    if (!has(t)) return out;
    db().exec("select * from " + t + " where superseded = '' and (pinned = 1 or kind = 'preference' or kind = 'instruction') " +
              "order by pinned desc, updated desc", [], { maxRows: 200 }).rows.forEach(function (r) {
        var n = r.text.length + (r.title || "").length + 14;
        if (used + n > maxChars) return;
        used += n;
        out.push(row(r));
    });
    return out;
}

/* the index for the start of a chat: the titles of the current memories not in the profile (facts, projects,
   notes), newest first, up to maxChars -> {titles: [..], more: how many left out} */
function index(uid, maxChars, exclude) {
    var t = tables(uid).m, out = [], used = 0, more = 0, skip = {};
    if (!has(t)) return { titles: out, more: 0 };
    (exclude || []).forEach(function (id) { skip[id] = 1; });
    var seen = {};
    db().exec("select id, title, text from " + t + " where superseded = '' order by updated desc", [], { maxRows: 5000 }).rows.forEach(function (r) {
        if (skip[r.id]) return;
        var ti = titleOf(r), k = ti.toLowerCase();
        if (seen[k]) return;
        seen[k] = 1;
        if (used + ti.length + 3 > maxChars) { more++; return; }
        used += ti.length + 3;
        out.push(ti);
    });
    return { titles: out, more: more };
}

/* ---- the user's conversations ---- */

function textOf(msg) {
    if (typeof msg.content === "string" && msg.content) return msg.content;
    return (msg.parts || []).filter(function (p) { return p.type === "text"; }).map(function (p) { return p.text; }).join("\n");
}

/* index conversation conv ({id, title, messages, created, updated}) for user uid: its exchanges, one row
   each (the user's message and the reply).  Written from the first one that is new or differs from what is
   indexed (the last may have grown; an earlier one may have been edited, or messages deleted), and nothing
   of what the chat no longer holds is left -> the rows written */
function indexConversation(uid, conv) {
    if (!conv || !conv.id || !Array.isArray(conv.messages)) return 0;
    var t = tables(uid).r, rounds = [], cur = null;
    conv.messages.forEach(function (m) {
        var x = textOf(m);
        if (m.role === "user") { cur = { user: x, reply: "", at: +m.time || +conv.updated || Date.now() }; rounds.push(cur); }
        else if (m.role === "assistant" && cur && x) cur.reply += (cur.reply ? "\n" : "") + x;
    });
    var id = String(conv.id);
    if (!rounds.length) {
        if (has(t)) db().exec("delete from " + t + " where conv = ?", [id]);
        return 0;
    }
    ensure(t, "r");
    var bodies = rounds.map(function (r) {
        return ("User: " + r.user + (r.reply ? "\nAssistant: " + r.reply : "")).slice(0, 16000); });
    var have = db().exec("select rnd, body from " + t + " where conv = ? order by rnd", [id], { maxRows: 100000 }).rows, from = 0;
    while (from < have.length && from < bodies.length && have[from].rnd === from && have[from].body === bodies[from]) from++;
    if (from < have.length) db().exec("delete from " + t + " where conv = ? and rnd >= ?", [id, Math.min(from, have[from].rnd)]);
    var title = String(conv.title || "").slice(0, 200), n = 0;
    for (var i = from; i < rounds.length; i++) {
        db().exec("insert into " + t + " values (?, ?, ?, ?, ?)", [id, i, rounds[i].at, title, bodies[i]]);
        n++;
    }
    if (title) db().exec("update " + t + " set title = ? where conv = ? and title <> ?", [title, id, title]);
    if (n) grown(t, "r", n);
    return n;
}

function unindexConversation(uid, id) {
    var tb = tables(uid);
    if (has(tb.r)) db().exec("delete from " + tb.r + " where conv = ?", [String(id)]);
    if (has(tb.s)) db().exec("delete from " + tb.s + " where conv = ?", [String(id)]);
    if (progress(uid)[String(id)]) setProgress(uid, id, null);      /* a deleted chat */
    unqueue(uid, id);
}

/* search the user's conversations: {since, until (ms), k, snip} -> {count, rows: [{conv, title, at,
   rnd, text (snippet)}]}, at most two exchanges from one conversation */
function recall(uid, query, opts) {
    opts = opts || {};
    var tb = tables(uid), t = tb.r, st = tb.s, kq = kwQuery(query);
    if (!kq) return { count: 0, rows: [], why: "only very common words" };
    var k = opts.k || 6, per = {}, rows = [], count = 0, noise = false;
    function dates(where, args) {
        if (opts.since) { where += " and at >= ?"; args.push(+opts.since); }
        if (opts.until) { where += " and at <= ?"; args.push(+opts.until); }
        return where;
    }
    /* the chats' summaries (written by the memory job) first: at most two, and a third of the results */
    if (has(st)) {
        var sq = queryFor(st, query), sa = [sq], sw = dates("title\\body likep ?", sa);
        var sr = db().exec("select conv, at, title, abstract(body, ?, 'querybest', ?) snip from " + st + " where " + sw,
                           [opts.snip || 700, sq].concat(sa), { maxRows: Math.min(2, Math.ceil(k / 3)), includeCounts: true });
        if (onlyNoise(sr, st)) noise = true;
        else sr.rows.forEach(function (x) {
            per[x.conv] = 1;
            rows.push({ conv: x.conv, title: x.title, at: x.at, summary: true, text: x.snip });
        });
    }
    /* then the exchanges, at most two from one chat */
    if (has(t)) {
        var rq = queryFor(t, query), args = [rq], where = dates("body likep ?", args);
        var r = db().exec("select conv, rnd, at, title, abstract(body, ?, 'querybest', ?) snip from " + t + " where " + where,
                          [opts.snip || 700, rq].concat(args), { maxRows: k * 3, includeCounts: true });
        if (onlyNoise(r, t)) noise = true;
        else {
            count = countOf(r);
            r.rows.forEach(function (x) {
                if (rows.length >= k || (per[x.conv] = (per[x.conv] || 0) + 1) > 2) return;
                rows.push({ conv: x.conv, title: x.title, at: x.at, rnd: x.rnd, text: x.snip });
            });
        }
    }
    if (noise && !rows.length) return { count: 0, rows: [], why: "only very common words" };
    return { count: Math.max(count, rows.length), rows: rows };
}

/* ---- summaries and progress (written by the memory job, memory-job.js) ---- */

/* a chat's summary (one per chat, replaced); at: when the chat was last active */
function saveSummary(uid, conv, title, body, at) {
    var t = tables(uid).s;
    ensure(t, "s");
    db().exec("delete from " + t + " where conv = ?", [String(conv)]);
    db().exec("insert into " + t + " values (?, ?, ?, ?)", [String(conv), +at || Date.now(), String(title || "").slice(0, 200), String(body || "").slice(0, 4000)]);
    grown(t, "s");
}

function getSummary(uid, conv) {
    var t = tables(uid).s;
    if (!has(t)) return null;
    return db().one("select conv, at, title, body from " + t + " where conv = ?", [String(conv)]) || null;
}

/* how far the job has read each of the user's chats: {conv: {rounds, at}} (a file: kept when memories or the
   index are forgotten, so that a chat read once is not read again) */
function progressFile(uid) {
    return DIR + "/progress/" + tables(uid).m.slice(2) + ".json";
}
function progress(uid) {
    try { return JSON.parse(readFile(progressFile(uid), true)) || {}; } catch (e) { return {}; }
}
function setProgress(uid, conv, p) {
    var all = progress(uid), f = progressFile(uid);
    if (p) all[String(conv)] = p; else delete all[String(conv)];
    mkdir(DIR + "/progress");
    writeFile(f + ".tmp", JSON.stringify(all));
    rename(f + ".tmp", f);
}

/* ---- chats waiting to be read (memory-job.js learn), one file each: {user, admin, conv, touched} ---- */

var QUEUE = DIR + "/queue";

function queueFile(uid, conv) { return QUEUE + "/" + tables(uid).m.slice(2) + "__" + conv + ".json"; }
function enqueue(uid, admin, conv) {
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(String(conv))) return;
    var f = queueFile(uid, conv);
    mkdir(QUEUE);
    writeFile(f + ".tmp", JSON.stringify({ user: String(uid), admin: !!admin, conv: String(conv), touched: Date.now() }));
    rename(f + ".tmp", f);
}

/* no longer to be read: chat conv, or (no conv) every chat of the user's.  One being read just now is not saved from
   either: the job looks for its entry again before it writes anything (memory-job.js) */
function unqueue(uid, conv) {
    if (conv !== undefined) { try { rmFile(queueFile(uid, conv)); } catch (e) {} return; }
    var own = tables(uid).m.slice(2) + "__";
    try { readDir(QUEUE).forEach(function (n) { if (n.indexOf(own) === 0) try { rmFile(QUEUE + "/" + n); } catch (e) {} }); } catch (e) {}
}

function queued() {
    var out = [];
    try { readDir(QUEUE).forEach(function (n) {
        if (!/\.json$/.test(n)) return;
        try { var e = JSON.parse(readFile(QUEUE + "/" + n, true)); e.file = QUEUE + "/" + n; out.push(e); } catch (x) {}
    }); } catch (e) {}
    return out;
}

/* done with entry e, unless the chat was saved again since it was read */
function dequeue(e) {
    try {
        var now = JSON.parse(readFile(e.file, true));
        if (now.touched === e.touched) rmFile(e.file);
    } catch (x) {}
}

/* the reading process, if running: its pid file */
function learnerPid() {
    try {
        var pid = parseInt(readFile(DIR + "/learn.pid", true), 10);
        /* (after a restart of the machine the number may be another program's) */
        if (pid > 1 && kill(pid, 0) && (pid === process.getpid() ||
            /memory-job\.js|^rampart\.exe/m.test(shell("ps -o args= -p " + pid + " 2>/dev/null || " +       /* Windows: its name */
                                                     "tasklist //NH //FI 'PID eq " + pid + "' 2>/dev/null").stdout))) return pid;
    } catch (e) {}
    return 0;
}

/* ---- a user's whole memory ---- */

/* what: "memories", "conversations" or "all": the user's tables dropped -> the rows they held */
function forgetAll(uid, what) {
    var tb = tables(uid), n = 0;
    if (what === "memories" || what === "all") {
        unqueue(uid);                    /* chats waiting to be read would bring some of them back */
        n += drop(tb.m);
        dropShown(uid);
    }
    if (what === "conversations" || what === "all") { n += drop(tb.r); n += drop(tb.s); }
    return n;
}

/* how much a user has: {memories, conversations, rounds} */
function stats(uid) {
    var tb = tables(uid), out = { memories: 0, rounds: 0, conversations: 0 };
    if (has(tb.m)) out.memories = (db().one("select count(*) n from " + tb.m + " where superseded = ''") || {}).n || 0;
    if (has(tb.r)) {
        out.rounds = (db().one("select count(*) n from " + tb.r) || {}).n || 0;
        out.conversations = db().exec("select distinct conv from " + tb.r, [], { maxRows: 100000 }).rows.length;
    }
    return out;
}

module.exports = { KIND_HELP: KIND_HELP, INDEX_AT: INDEX_AT, index: index, titleOf: titleOf, TITLE_MAX: TITLE_MAX, KINDS: KINDS, related: related, sameText: sameText, page: page, versions: versions, convPage: convPage, kwQuery: kwQuery, phrased: phrased, tables: tables, safe: safe, save: save, update: update, forget: forget, get: get,
                   list: list, search: search, profile: profile, indexConversation: indexConversation,
                   unindexConversation: unindexConversation, recall: recall, saveSummary: saveSummary,
                   getSummary: getSummary, progress: progress, setProgress: setProgress,
                   enqueue: enqueue, queued: queued, dequeue: dequeue, learnerPid: learnerPid,
                   forgetAll: forgetAll, stats: stats, DIR: DIR };
