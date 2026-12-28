/* Reading a chat for memory, after it has been idle (memory-job.js learn): one request to the user's model
   for what is worth remembering about them, and a summary of the chat for searching past chats (when they
   turned on "Search my past conversations").  Only for users who turned on "Read my chats afterwards", where the
   administrator allows it (both off by default).

   Only the exchanges since the last reading are read as new; the summary covers the whole chat, from the
   last summary and those exchanges.  Progress is kept by lib/studio-memory.js (progress()).

     learn(user, admin, conv, {memories, summary}, done(err, {saved, updated, summary, skipped}))
*/

rampart.globalize(rampart.utils);

var lib = process.scriptPath + "/lib/";
var mem = require(lib + "studio-memory.js");
var llms = require(lib + "studio-llm.js");

var EXCHANGE_MAX = 6000;        /* characters of one exchange read */
var KNOWN_MAX = process.env.RIS_MEMORY_KNOWN !== undefined && process.env.RIS_MEMORY_KNOWN !== "" ?
                +process.env.RIS_MEMORY_KNOWN || 0 : 40;     /* saved memories shown with a chat (RIS_MEMORY_KNOWN) */
var MAX_NEW = 6;                /* memories taken from one reading */

function textOf(m) {
    if (typeof m.content === "string" && m.content) return m.content;
    return (m.parts || []).filter(function (p) { return p.type === "text"; }).map(function (p) { return p.text; }).join("\n");
}

/* the chat's exchanges: [{user, reply}] (as studio-memory.js indexes them) */
function exchanges(conv) {
    var out = [], cur = null;
    (conv.messages || []).forEach(function (m) {
        if (m.role === "user") { cur = { user: textOf(m), reply: "" }; out.push(cur); }
        else if (m.role === "assistant" && cur) cur.reply += (cur.reply ? "\n" : "") + textOf(m);
    });
    return out;
}

function clip(s, n) {
    s = String(s || "").trim();
    return s.length > n ? s.slice(0, n) + " [...]" : s;
}

/* characters of chat to read, from the model's context (about 3 characters a token, half of it) */
function readBudget(contextTokens) {
    var n = +contextTokens || 32768;
    return Math.max(8000, Math.min(60000, Math.floor(n * 1.5) - 6000));
}

function instructions(o) {
    var parts = ["You read a chat between a user and an AI assistant, to help the assistant in later chats. " +
                 "Reply with one JSON object only, no other text."];
    if (o.memories)
        parts.push("\"memories\": lasting things about the USER worth remembering in later, unrelated chats: facts " +
            "about them (work, home, setup, people they mention, what they own), their projects, how they want " +
            "answers to be, and standing instructions to the assistant. Each one a " +
            "short sentence that makes sense on its own, about the user in the third person ('Prefers metric units', " +
            "'Has a home server called firefly'). Not: details that only matter for this one task, what the " +
            "assistant said or suggested, general knowledge, or anything already in the known memories below. " +
            "Never passwords, keys, tokens or other secrets. Most chats have none: then []. At most " + MAX_NEW + ". " +
            "Each: {\"private\": true or false (below), \"every_chat\": true or false (below), \"kind\": one of " + mem.KINDS.join(", ") + ", \"title\": a name for " +
            "it in 2 to 5 words ('Metric units', 'Daughter Emma'), \"text\": ..., \"keywords\": other words for it}." +
            "\nKinds: " + mem.KIND_HELP + ". 'Likes jazz' and 'Wants to visit Japan' are facts, not preferences; " +
            "'Wants short answers' and 'Is vegetarian' are preferences." +
            "\n\"every_chat\" is true only when the assistant should keep it in mind in EVERY later chat, whatever it is " +
            "about: how its answers should be (short, in Spanish, metric, no emoji), or a diet, allergy or limitation that " +
            "suggestions must respect ('Is vegan' is true). False for what matters " +
            "only when its subject comes up (tastes in games, films, food or travel, brands, routines, goals, beliefs, how " +
            "one text or project should be) and for a role or style asked for in one task. Most are false." +
            "\n\"private\" is true when it says anything about the health of the user or of someone they mention (illness, " +
            "injury, symptoms, pregnancy, mental health, stress, therapy, any kind of therapy, medicines, losing weight), about their money (income, " +
            "salary, debts, loans, mortgage, savings, investments, budget; not the price of a thing they bought), about " +
            "religion, politics, ethnicity, sexuality or intimate matters, or legal trouble; else false. Diet, food allergies and " +
            "sport are not private. Decide it for each one, honestly: private ones are not kept." +
            "\n\"updates\": known memories that this chat shows are now wrong or out of date: [{\"id\": its id, " +
            "\"private\": true when the correction adds something private to it, else false, \"text\": the corrected " +
            "memory, \"title\": a new title only if the old one no longer fits}], else []. A corrected memory keeps " +
            "everything else the memory said, above all numbers, brought up to date ('Has 37 old coins', and now they " +
            "bought one: 'Has 38 old coins'), and " +
            "changes only what is wrong ('Grows tomatoes on a balcony in Zaragoza' becomes 'Grows tomatoes on a " +
            "balcony in Valencia'), without 'not ...'. Something given as an update is not also given as a new memory.");
    if (o.summary)
        parts.push("\"summary\": the whole chat, every exchange and not only the new ones, in 2 to 6 sentences: " +
            "each topic discussed, with the specific names, models, numbers, places, decisions and conclusions, so " +
            "that it can be found later by keyword.");
    parts.push("Format: {" + [o.memories ? "\"memories\": [...], \"updates\": [...]" : "", o.summary ? "\"summary\": \"...\"" : ""]
               .filter(Boolean).join(", ") + "}");
    return parts.join("\n\n");
}

/* the chat to read: every exchange (those from `from' on are new), the newest kept when they do not all fit in
   budget characters, with the earlier summary standing in for those left out */
function transcript(conv, ex, from, earlier, budget) {
    var head = "Chat title: " + clip(conv.title || "New chat", 200) + "\n", blocks = [];
    for (var i = 0; i < ex.length; i++)
        blocks.push("Exchange " + (i + 1) + (i >= from ? " (new)" : " (read before)") + ":\nUser: " + clip(ex[i].user, EXCHANGE_MAX / 2) +
                    "\nAssistant: " + clip(ex[i].reply, EXCHANGE_MAX / 2));
    var total = head.length + blocks.reduce(function (n, b) { return n + b.length + 2; }, 0);
    if (total > budget && earlier) head += "\nEarlier summary of this chat (for the exchanges left out):\n" + earlier + "\n";
    var used = head.length, keep = [];
    for (var j = blocks.length - 1; j >= 0; j--) {
        if (used + blocks[j].length + 2 > budget && keep.length) break;
        keep.unshift(blocks[j]); used += blocks[j].length + 2;
    }
    if (keep.length < blocks.length) head += "\n[" + (blocks.length - keep.length) + " older exchanges left out]\n";
    return head + "\n" + keep.join("\n\n");
}

/* the saved memories shown with a chat: those it is about (found with the words of its new exchanges), then the
   newest, KNOWN_MAX in all */
function known(user, ex, from) {
    var seen = {}, out = [];
    if (KNOWN_MAX <= 0) return out;
    function add(m) { if (out.length < KNOWN_MAX && !seen[m.id]) { seen[m.id] = 1; out.push(m); } }
    var words = ex.slice(from).map(function (e) { return e.user; }).join(" ").toLowerCase()
        .match(/[\w\u00c0-\uffff][\w\u00c0-\uffff.%$@:\/+#-]{3,}/g) || [], uniq = {}, q = [];
    words.forEach(function (w) { if (!uniq[w] && q.length < 40) { uniq[w] = 1; q.push(w); } });
    if (q.length) try { mem.search(user, q.join(" "), { k: Math.ceil(KNOWN_MAX * 0.6), snip: 2000 }).rows.forEach(function (r) {
        var full = mem.get(user, r.id); if (full) add(full); }); } catch (e) {}
    mem.list(user, { max: KNOWN_MAX }).forEach(add);
    return out.map(function (m) { return "[" + m.id + "] " + m.kind + ", " + mem.titleOf(m) + ": " + m.text; });
}

/* new memories that collide with saved ones: one more request decides each (the same: nothing; a correction:
   it replaces that one; a different fact: saved beside it) -> done(saved texts, updated texts) */
/* when a chat was last said something in: its newest message (conv.updated also moves when it is renamed or pinned) */
function saidAt(conv) {
    var t = 0;
    (conv.messages || []).forEach(function (m) { if (+m.time > t) t = +m.time; });
    return t || +conv.updated || Date.now();
}

/* does a memory know better than the chat being read?  Yes when it was said later, in another chat or by hand: an older
   chat read late never puts back what a later one corrected ("turns 8" after "turns 9").  What is saved from a chat is
   dated with saidAt(), not with when it was read, so chats waiting to be read correct each other in the right order. */
function newerThan(conv, m) {
    return m.source !== conv.id && +m.updated > saidAt(conv);
}

function settle(m, user, conv, clashes, still, done) {
    var list = clashes.map(function (c, i) {
        return "New memory " + (i + 1) + ": " + c.x.text + "\nSaved memories related to it:\n" +
               c.related.map(function (r) { return "  [" + r.id + "] " + r.kind + ", " + mem.titleOf(r) + ": " + r.text; }).join("\n");
    }).join("\n\n");
    var msgs = [{ role: "system", content: "Each new memory about a user is shown with saved memories related to it. Decide each: " +
        "\"same\" if a saved one already says it; \"replace\" if the new one corrects, updates or contradicts a saved one (a " +
        "\"not\", \"never\" or \"always\" changes the meaning: read closely), with that one's id; \"separate\" if it is a " +
        "different fact. Reply with one JSON object only: {\"decisions\": [{\"n\": number of the new memory, \"action\": " +
        "\"same\"|\"replace\"|\"separate\", \"id\": the replaced memory's id, for replace}]}" },
                { role: "user", content: list }];
    var saved = [], updated = [];
    ask(m, msgs, true, function (err, text) {
        var r = !err && parse(text), dec = r && Array.isArray(r.decisions) ? r.decisions : [], now = still();
        if (!now || !now.memories) dec = [];
        dec.forEach(function (d) {
            var c = clashes[(parseInt(d && d.n, 10) || 0) - 1];
            if (!c || c.done) return;
            c.done = true;
            if (d.action === "replace") {
                var old = c.related.filter(function (x) { return x.id === String(d.id); })[0];       /* only one it was shown */
                if (!old || newerThan(conv, old)) return;
                var u = mem.update(user, old.id, { title: c.x.title, text: c.x.text, kind: c.x.kind, keywords: c.x.keywords || undefined,
                                                source: conv.id, at: saidAt(conv) });
                if (u.saved) updated.push(old.text + " -> " + u.saved.text);
            } else if (d.action === "separate") {
                var s = mem.save(user, { kind: c.x.kind, title: c.x.title, text: c.x.text, keywords: c.x.keywords, source: conv.id, at: saidAt(conv), force: true });
                if (s.saved) saved.push(s.saved.text);
            }
        });
        done(saved, updated);       /* undecided (no answer): not saved; the chat is read again only if it grows */
    });
}

/* marked private by the model (health, money...): never kept.  Asked for each memory, for told only "no sensitive
   details" models kept therapy, debts and salaries (measured: memtest/RESULTS.md).  What the user wants remembered of
   that they tell the assistant in the chat, which saves it then */
function isPrivate(x) {
    return x["private"] === true || /^(true|yes)$/i.test(String(x["private"])) || PRIVATE_WORDS.test(x.text);
}
/* a net under that, for the clearest cases the model lets through (English only; one left out too many costs little) */
var PRIVATE_WORDS = /\b((psycho)?therap(y|ist|ists|ies)|diagnos(ed|is)|depression|anxiety|panic attacks?|antidepressants?|medications?|miscarriage|debts?|salary|mortgages?|loans?|bankruptcy|net worth)\b/i;

/* the kind to save x as: a preference or instruction goes into every chat, so only one that belongs in every chat stays
   one (asked for each, as above); the others are facts, found when their subject comes up */
function kindOf(x) {
    var every = x.every_chat === true || /^(true|yes)$/i.test(String(x.every_chat));
    return /^(preference|instruction)$/.test(x.kind) && x.every_chat !== undefined && !every ? "fact" : x.kind;
}

/* the model's reply -> object or null (a ```json fence, or text around the object, is allowed) */
function parse(text) {
    var t = String(text || "").replace(/<think>[\s\S]*?<\/think>/g, "").replace(/```(?:json)?/g, "");
    var a = t.indexOf("{"), b = t.lastIndexOf("}");
    if (a < 0 || b <= a) return null;
    try { return JSON.parse(t.slice(a, b + 1)); } catch (e) { return null; }
}

/* the model this user chats with, ready for one request: {client, entry, context} or {error} */
function modelFor(user, admin) {
    var models = llms.userModels(user, admin), id = llms.modelId(user, models);
    if (!id || !models[id]) return { error: "no model" };
    var e = models[id].entry, info = llms.probe(e);
    if (!info.online && !info.unlisted) return { error: "the model is not available" + (info.error ? ": " + info.error : ""), retry: true };
    var c = llms.turnClient(e, llms.makeClient(e));
    if (info.name) c.model = info.name;
    if (!c.model) return { error: "the model has no name" };
    return { client: c, entry: e, context: info.maxTokens };
}

function ask(m, messages, json, done) {
    var params = { temperature: 0.2, max_tokens: 1500 };
    if (m.entry.thinking) params.chat_template_kwargs = { enable_thinking: false };
    if (json) params.response_format = { type: "json_object" };
    m.client.params = params;
    m.client.query(messages, function () {}, function (res) { done(res.error, String(res.fullText || "")); });
}

/* o: {memories, summary: what to write, still: function -> the same as it is now, or null when nothing of this chat may
   be written any more (deleted, or memory turned off, while the model was reading it)} */
function learn(user, admin, conv, o, done) {
    var still = o.still || function () { return o; };
    function newer(m) { return newerThan(conv, m); }
    var ex = exchanges(conv), prog = mem.progress(user)[conv.id] || { rounds: 0, at: 0 };
    if (!ex.length) return done(null, { skipped: "empty" });
    /* the last exchange read may have grown since: read it again */
    var from = Math.max(0, Math.min(prog.rounds, ex.length) - (prog.rounds && +conv.updated > prog.at ? 1 : 0));
    if (from >= ex.length) return done(null, { skipped: "nothing new" });
    var m = modelFor(user, admin);
    if (m.error) return done(m.error, { retry: !!m.retry });
    var prev = o.summary ? mem.getSummary(user, conv.id) : null;
    var system = instructions(o);
    var body = transcript(conv, ex, from, prev && prev.body, readBudget(m.context));
    if (o.memories) {
        var k = known(user, ex, from);
        body = "Known memories (id, kind, title: text):\n" + (k.length ? k.join("\n") : "(none)") + "\n\n" + body;
    }
    var msgs = [{ role: "system", content: system }, { role: "user", content: body }];

    function apply(text) {
        var r = parse(text), out = { saved: [], updated: [], summary: false };
        if (!r) return done("the model's reply was not JSON", { retry: false, reply: text.slice(0, 300) });
        var now = still();
        if (!now) return done(null, { skipped: "deleted, or memory turned off, while it was read" });
        o = { memories: o.memories && now.memories, summary: o.summary && now.summary };
        if (o.memories) {
            /* the changes first: a new memory that says the same as a changed one is then not saved again */
            (Array.isArray(r.updates) ? r.updates : []).slice(0, MAX_NEW).forEach(function (x) {
                var old = x && x.id && mem.get(user, String(x.id));
                if (!old || old.superseded || typeof x.text !== "string" || !x.text.trim() || x.text.trim() === old.text) return;
                if (isPrivate(x)) { out.left = (out.left || 0) + 1; return; }
                if (newer(old)) { out.kept = (out.kept || 0) + 1; return; }
                var u = mem.update(user, old.id, { text: x.text.trim().slice(0, 500), title: typeof x.title == "string" ? x.title : undefined,
                                                source: conv.id, at: saidAt(conv) });
                if (u.saved) out.updated.push(old.text + " -> " + u.saved.text);
            });
            var clashes = [];
            (Array.isArray(r.memories) ? r.memories : []).slice(0, MAX_NEW).forEach(function (x) {
                if (!x || typeof x.text !== "string" || !x.text.trim()) return;
                if (isPrivate(x)) { out.left = (out.left || 0) + 1; return; }
                var nx = { kind: kindOf(x), title: typeof x.title == "string" ? x.title : "", text: x.text.trim().slice(0, 500), keywords: String(x.keywords || "").slice(0, 300) };
                var s = mem.save(user, { kind: nx.kind, title: nx.title, text: nx.text, keywords: nx.keywords, source: conv.id, at: saidAt(conv) });
                if (s.saved) out.saved.push(s.saved.text);
                else if (s.related) clashes.push({ x: nx, related: s.related });
            });
        }
        if (o.summary && typeof r.summary === "string" && r.summary.trim()) {
            mem.saveSummary(user, conv.id, conv.title, r.summary.trim(), conv.updated);
            out.summary = true;
        }
        mem.setProgress(user, conv.id, { rounds: ex.length, at: +conv.updated || Date.now() });
        if (!clashes || !clashes.length) return done(null, out);
        out.settled = clashes.length;
        settle(m, user, conv, clashes, still, function (saved, updated) {
            out.saved = out.saved.concat(saved);
            out.updated = out.updated.concat(updated);
            done(null, out);
        });
    }

    ask(m, msgs, true, function (err, text) {
        if (!err) return apply(text);
        /* a server that refuses response_format: once more without it */
        ask(m, msgs, false, function (err2, text2) {
            if (err2) return done(typeof err2 == "object" ? (err2.message || JSON.stringify(err2)) : String(err2), { retry: true });
            apply(text2);
        });
    });
}

module.exports = { learn: learn, _test: { exchanges: exchanges, parse: parse, transcript: transcript, instructions: instructions,
                                          readBudget: readBudget } };
