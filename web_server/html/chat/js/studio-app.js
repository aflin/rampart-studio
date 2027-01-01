/* The chat page.  The conversation lives here: each question is sent with
   all that came before, and the reply arrives over the websocket as events
   that build up the assistant message's parts (thinking, text, tool calls). */

(function () {
    'use strict';

    var $ = function (id) { return document.getElementById(id); };
    var IMAGE_EDGE = 1568;                  /* longest side sent to the model */
    var FILE_MAX = 20 * 1024 * 1024;
    var SEND_MAX = 48 * 1024 * 1024;        /* characters in one request */

    var me = null, history = null, socket = null, connecting = null;
    var models = [], modelInfo = {}, modelNames = {}, serverSettings = { servers: [], storage: 'server' };
    var mine = [], formWanted = null;       /* the user's own MCP servers */
    var myModels = [], editModel = null;    /* the model definitions I edit */
    var adminData = null, adminNotes = {};
    var list = [], conv = null, running = null, pending = [];
    var prefs = {
        model: '', search: false, code: false, think: true, effort: '', system: '',
        temperature: '', top_p: '', top_k: '', max_tokens: '', display: 'running',
        bigInput: false          /* the larger message box: Enter adds a new line, Send sends */
    };

    /* ---------------- small helpers ---------------- */

    function el(tag, cls, text) {
        var e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined) e.textContent = text;
        return e;
    }

    function button(label, cls, onclick, title) {
        var b = el('button', cls, label);
        b.type = 'button';
        if (title) b.title = title;
        b.addEventListener('click', onclick);
        return b;
    }

    function uid(prefix) {
        return prefix + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
    }

    function notice(text) {
        $('status').textContent = text || '';
    }

    function toast(text) {
        var t = el('div', 'toast', text);
        document.body.appendChild(t);
        setTimeout(function () { t.remove(); }, 6000);
    }

    function copy(text, btn) {
        var done = function () {
            var was = btn.textContent;
            btn.textContent = 'Copied';
            setTimeout(function () { btn.textContent = was; }, 1200);
        };
        if (navigator.clipboard && window.isSecureContext)
            navigator.clipboard.writeText(text).then(done);
        else {                              /* plain http on another host */
            var ta = el('textarea');
            ta.value = text;
            document.body.appendChild(ta);
            ta.select();
            if (document.execCommand('copy')) done();
            ta.remove();
        }
    }

    function savePrefs() {
        try { localStorage.setItem('studio-prefs-' + me.user, JSON.stringify(prefs)); } catch (e) {}
    }

    function toLogin() {
        location.href = '/apps/auth/login?returnTo=' + encodeURIComponent(location.pathname);
    }

    /* the HTTP API; a body makes it a POST */
    function api(path, body) {
        var opts = { credentials: 'same-origin' };
        if (body) {
            opts.method = 'POST';
            opts.headers = { 'Content-Type': 'application/json', 'X-CSRF-Token': me ? me.csrf : '' };
            opts.body = JSON.stringify(body);
        }
        return fetch('/apps/chat/' + path, opts).then(function (r) {
            if (r.status === 403 || r.status === 401) { toLogin(); throw new Error('signed out'); }
            return r.json().then(function (j) {
                if (!r.ok) throw new Error(j.error || r.statusText);
                return j;
            });
        });
    }

    /* ---------------- the websocket ---------------- */

    function connect() {
        if (socket && socket.readyState === WebSocket.OPEN) return Promise.resolve();
        if (connecting) return connecting;
        connecting = new Promise(function (resolve, reject) {
            var ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') +
                                   location.host + '/wsapps/llmchat.js');
            var opened = false;
            ws.onopen = function () { opened = true; socket = ws; connecting = null; resolve(); };
            ws.onmessage = function (e) {
                var m;
                try { m = JSON.parse(e.data); } catch (err) { return; }
                receive(m);
            };
            ws.onclose = function () {
                if (socket === ws) socket = null;
                connecting = null;
                if (running) {
                    running.message.parts.push({ type: 'error', text: 'The connection to the server was lost.' });
                    finishTurn();
                }
                if (!opened) {
                    /* refused: is the session still good? */
                    api('me.json').catch(function () {});
                    reject(new Error('could not connect'));
                }
            };
        });
        return connecting;
    }

    function sendCmd(cmd) {
        return connect().then(function () { socket.send(JSON.stringify(cmd)); });
    }

    function receive(m) {
        switch (m.type) {
        case 'hello': return;
        case 'sandbox_uploads':             /* the new message's attachments, now also in the sandbox */
            var sc = running && running.conv.id === m.conv ? running.conv : conv.id === m.conv ? conv : null;
            var su = sc && sc.messages.filter(function (x) { return x.role === 'user'; }).pop();
            (su && su.attachments || []).forEach(function (a) {
                m.saved.forEach(function (s) { if (s.name === a.name) a.saved = s.path; });
            });
            if (su) persist(sc);
            return;
        case 'sandbox_notice':
            return toast(m.text);
        case 'sandbox_procs':               /* what runs in a chat's code sandbox */
            procsByConv[m.conv] = { list: m.list || [], at: Date.now() };
            return renderProcs();
        case 'model':
            modelInfo[m.id] = m;
            return showModel();
        case 'model_mine':
            myModels = m.models;
            if (editModel) {
                var def = myModels.filter(function (x) { return x.id === editModel; })[0];
                editModel = null;
                if (def) modelDialog(def);
            }
            return;
        case 'model_test':
            delete modelInfo[m.model];
            if (!m.ok) toast('The model was saved, but its server did not answer: ' + m.error);
            else if (m.names.length > 1)
                toast('Using ' + m.name + '. The server offers ' + m.names.length + ' models: edit to choose another.');
            modelNames[m.model] = m.names;
            return;
        case 'model_error':
            return toast(m.message);
        case 'settings':
            var storageChanged = m.storage !== serverSettings.storage;
            serverSettings = m;
            showMemoryLink(!!(m.memory && m.memory.allowed && m.memory.on));
            if (storageChanged) useStorage(m.storage);
            useModels(m);
            buildToolMenu();
            return showToggles();
        case 'app_tokens':
            appTokens = m.list;
            return drawAppTokens();
        case 'app_token':
            newToken = m;
            return drawAppTokens();
        case 'memory_stats':
            memStats = m;
            var mj = m.job && m.job.state === 'running';
            if (mj) setTimeout(function () { sendCmd({ cmd: 'memory_stats' }); }, 2000);    /* indexing: follow it */
            return drawMemStats();
        case 'admin':
            adminData = m;
            if (formWanted === 'admin') {        /* "Add server" from the tools menu */
                formWanted = null;
                openSettings('admin');
                return serverForm(null, 'admin');
            }
            return $('settings').open && openSettings('admin');
        case 'mcp_test':
            adminNotes[m.server] = m.ok ? 'Connected: ' + m.count + ' tools' : 'Failed: ' + m.error;
            if (/^u_/.test(m.server)) {
                if (!m.ok) toast('Could not connect: ' + m.error);
                sendCmd({ cmd: 'mcp_mine' });
            }
            return buildToolMenu();
        case 'mcp_mine':
            mine = m.servers;
            return buildToolMenu();
        case 'mcp_error':
            return toast(m.message);
        case 'title':
            return setTitle(m.conv, m.title);
        }
        if (!running || m.turn !== running.id) {
            if (m.type === 'error') toast(m.message);
            return;
        }
        turnEvent(m);
    }

    function lastPart(type, r) {
        var parts = running.message.parts, p = parts[parts.length - 1];
        if (p && p.type === type && p.r === r) return p;
        endThinking();
        p = { type: type, r: r, text: '' };
        if (type === 'think') p.started = Date.now();
        parts.push(p);
        return p;
    }

    function endThinking() {
        var parts = running.message.parts, p = parts[parts.length - 1];
        if (p && p.type === 'think' && p.started) { p.ms = Date.now() - p.started; delete p.started; }
    }

    function toolPart(id) {
        return running.message.parts.filter(function (p) { return p.type === 'tool' && p.id === id; }).pop();
    }

    function turnEvent(m) {
        var msg = running.message, p;
        switch (m.type) {
        case 'status':
            return showStatus(m.text);
        case 'think':
            if (!running.first) running.first = Date.now();
            lastPart('think', m.r).text += m.text;
            showStatus('thinking');
            break;
        case 'text':
            if (!running.first) running.first = Date.now();
            lastPart('text', m.r).text += m.text;
            showStatus('answering');
            break;
        case 'tool':
            endThinking();
            msg.parts.push({ type: 'tool', r: m.r, id: m.id, name: m.name, label: m.label,
                             args: m.args, status: 'waiting' });
            break;
        case 'approve':
            p = toolPart(m.id);
            if (p) p.status = 'approve';
            showStatus('waiting for your permission');
            break;
        case 'tool_running':
            p = toolPart(m.id);
            if (p) { p.status = 'running'; showStatus(p.label); }
            break;
        case 'tool_result':
            p = toolPart(m.id);
            if (p) {
                p.status = m.status;
                p.result = m.result;
                p.summary = m.summary;
                p.images = m.images;
                if (m.gallery && m.gallery.length) p.gallery = m.gallery;
                if (m.files && m.files.length) p.files = m.files;
                p.ms = m.ms;
            }
            break;
        case 'sources':
            msg.sources = m.list;
            break;
        case 'error':
            endThinking();
            msg.parts.push({ type: 'error', text: m.message });
            break;
        case 'done':
            return finishTurn(m.usage);
        }
        scheduleRender();
    }

    function showStatus(text) {
        if (running && running.conv === conv) notice(text + '…');
    }

    function finishTurn(usage) {
        var r = running;
        if (!r) return;
        endThinking();
        running = null;
        r.message.parts.forEach(function (p) {
            if (p.type === 'tool' && /^(waiting|approve|running)$/.test(p.status)) p.status = 'stopped';
        });
        r.message.ms = Date.now() - r.started;
        if (usage) r.message.usage = usage;
        r.conv.updated = Date.now();
        persist(r.conv);
        notice('');
        if (r.conv === conv) {
            renderMessage(r.message, true);
            showContext();
        }
        showComposer();
        if (!r.conv.titled && r.message.parts.some(function (p) { return p.type === 'text'; })) {
            r.conv.titled = true;
            var question = r.conv.messages.filter(function (m) { return m.role === 'user'; })[0];
            var answer = r.message.parts.filter(function (p) { return p.type === 'text'; })
                          .map(function (p) { return p.text; }).join('');
            sendCmd({ cmd: 'title', model: prefs.model, conv: r.conv.id,
                      text: 'User: ' + question.content.slice(0, 600) + '\nAssistant: ' + answer.slice(0, 600) });
        }
    }

    /* ---------------- sending ---------------- */

    /* what the server needs of the conversation, within the request limit */
    function outgoing(messages) {
        var last = messages[messages.length - 1];
        var out = messages.map(function (m) {
            if (m.role === 'user') return { role: 'user', content: m.content, attachments: m.attachments &&
                m.attachments.map(function (a) {
                    var c = {};
                    for (var k in a) c[k] = a[k];
                    /* the original goes once, with the message, and only to the code tools */
                    if (m === last && prefs.code && serverSettings.code && a.raw) c.raw = a.raw;
                    return c;
                }) };
            return { role: 'assistant', stopped: m.stopped, parts: m.parts.filter(function (p) {
                return p.type === 'text' || p.type === 'tool';
            }).map(function (p) {
                return p.type === 'text' ? { type: 'text', r: p.r, text: p.text }
                    : { type: 'tool', r: p.r, id: p.id, name: p.name, args: p.args,
                        result: p.result, images: p.images, gallery: p.gallery };
            }) };
        });
        /* too big: leave out the oldest images */
        for (var i = 0; i < out.length && JSON.stringify(out).length > SEND_MAX; i++) {
            if (out[i].attachments)
                out[i].attachments = out[i].attachments.filter(function (a) { return a.kind !== 'image'; });
            (out[i].parts || []).forEach(function (p) { delete p.images; });
        }
        return out;
    }

    /* answer the conversation's last user message */
    function ask() {
        var c = conv;
        var message = { role: 'assistant', parts: [], time: Date.now(), model: modelInfo[prefs.model] &&
                        modelInfo[prefs.model].name };
        var messages = outgoing(c.messages);
        c.messages.forEach(function (x) {         /* originals are sent once */
            (x.attachments || []).forEach(function (a) { delete a.raw; });
        });
        c.messages.push(message);
        running = { id: uid('t'), conv: c, message: message, started: Date.now() };
        showComposer();
        renderThread();
        follow(true);

        var num = function (v) { return v === '' || v === null ? undefined : Number(v); };
        sendCmd({
            cmd: 'chat', turn: running.id, model: prefs.model, messages: messages, conv: c.id,
            options: {
                search: prefs.search, code: prefs.code, thinking: prefs.think, effort: prefs.effort,
                memory: memoryOn(c), incognito: !!c.incognito,
                system: prefs.system, allowed: c.allowed || [],
                params: { temperature: num(prefs.temperature), top_p: num(prefs.top_p),
                          top_k: num(prefs.top_k), max_tokens: num(prefs.max_tokens) }
            }
        }).catch(function (e) {
            message.parts.push({ type: 'error', text: e.message });
            finishTurn();
        });
    }

    function submit() {
        var text = $('input').value.trim();
        if (running) return toast('Wait for the current answer, or stop it first.');
        if (!text && !pending.length) return;
        if (pending.some(function (a) { return a.loading; })) return toast('Still reading an attachment.');
        var m = { role: 'user', content: text, time: Date.now() };
        if (pending.length) m.attachments = pending;
        pending = [];
        if (!conv.messages.length) {
            conv.title = text.slice(0, 60) || 'Attachments';
            conv.created = Date.now();
        }
        conv.messages.push(m);
        conv.updated = Date.now();
        $('input').value = '';
        resizeInput();
        showAttachments();
        persist(conv);
        ask();
    }

    function stop() {
        if (!running) return;
        sendCmd({ cmd: 'cancel' });
        running.message.stopped = true;
        finishTurn();
    }

    /* ---------------- conversations ---------------- */

    function persist(c) {
        if (!c.messages.length) return Promise.resolve();
        return history.save(c).then(refreshList).catch(function (e) {
            toast('Could not save the chat: ' + (e && e.message || e));
        });
    }

    function refreshList() {
        var q = $('search').value.trim();
        return (q ? history.search(q) : history.list()).then(function (l) {
            list = l;
            renderList();
        });
    }

    /* incognito: kept in this browser only, never remembered */
    function newChat(incognito) {
        conv = { id: uid('c'), title: incognito === true ? 'Incognito chat' : 'New chat', messages: [] };
        if (incognito === true) conv.incognito = true;
        pending = [];
        showAttachments();
        renderThread();
        renderList();
        showComposer();
        showContext();
        showToggles();
        notice('');
        $('input').focus();
    }

    function openChat(id) {
        var get = running && running.conv.id === id ? Promise.resolve(running.conv) : history.load(id);
        get.then(function (c) {
            if (!c) return;
            conv = c;
            renderThread();
            renderList();
            showComposer();
            showContext();
            showToggles();
            notice('');
            follow(true);
            if (window.innerWidth < 800) $('app').classList.remove('sidebar-open');
        });
    }

    /* change a stored chat that may or may not be the one on screen */
    function update(id, change) {
        var open = running && running.conv.id === id ? running.conv : conv.id === id ? conv : null;
        return (open ? Promise.resolve(open) : history.load(id)).then(function (c) {
            if (!c) return;
            change(c);
            return persist(c);
        });
    }

    function setTitle(id, title) {
        update(id, function (c) { c.title = title; c.titled = true; });
    }

    function removeChat(id) {
        if (!confirm('Delete this chat?')) return;
        if (running && running.conv.id === id) stop();
        history.remove(id).then(function () {
            if (conv.id === id) newChat();
            return refreshList();
        });
        /* its code sandbox goes too (kept on the server, whichever way chats are kept) */
        api('sandbox.json', { remove: id }).catch(function () {});
    }

    function exportChat(id) {
        history.load(id).then(function (c) {
            var out = ['# ' + c.title];
            c.messages.forEach(function (m) {
                out.push('## ' + (m.role === 'user' ? 'You' : 'Assistant'));
                if (m.role === 'user') out.push(m.content);
                else out.push(answerText(m));
            });
            var a = el('a');
            a.href = URL.createObjectURL(new Blob([out.join('\n\n') + '\n'], { type: 'text/markdown' }));
            a.download = c.title.replace(/[^\w\- ]+/g, '').trim().slice(0, 60) + '.md';
            a.click();
            setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
        });
    }

    function group(c) {
        if (c.pinned) return 'Pinned';
        var day = new Date().setHours(0, 0, 0, 0);
        if (c.updated >= day) return 'Today';
        if (c.updated >= day - 86400000) return 'Yesterday';
        if (c.updated >= day - 7 * 86400000) return 'Previous 7 days';
        return 'Older';
    }

    function renderList() {
        var nav = $('convlist'), groups = {};
        nav.textContent = '';
        list.forEach(function (c) { (groups[group(c)] = groups[group(c)] || []).push(c); });
        ['Pinned', 'Today', 'Yesterday', 'Previous 7 days', 'Older'].forEach(function (name) {
            if (!groups[name]) return;
            nav.appendChild(el('h2', '', name));
            groups[name].forEach(function (c) {
                var row = el('div', 'conv' + (conv && c.id === conv.id ? ' active' : '') + (c.incognito ? ' incognito' : ''));
                var open = button(c.title || 'Chat', 'title', function () { openChat(c.id); });
                open.title = c.title + (c.incognito ? ' (incognito: kept in this browser only, not remembered)' :
                                        c.where === 'browser' ? ' (kept in this browser)' : '');
                if (c.incognito) open.insertBefore(el('span', 'mark', 'Incognito'), open.firstChild);
                else if (c.where === 'browser') open.insertBefore(el('span', 'mark', 'Browser'), open.firstChild);
                row.appendChild(open);
                var actions = el('span', 'actions');
                actions.appendChild(button(c.pinned ? '★' : '☆', 'icon', function () {
                    update(c.id, function (x) { x.pinned = !c.pinned; });
                }, c.pinned ? 'Unpin' : 'Pin'));
                actions.appendChild(button('✎', 'icon', function () {
                    var t = prompt('Title', c.title);
                    if (t && t.trim()) setTitle(c.id, t.trim());
                }, 'Rename'));
                actions.appendChild(button('⤓', 'icon', function () { exportChat(c.id); }, 'Export as markdown'));
                actions.appendChild(button('✕', 'icon', function () { removeChat(c.id); }, 'Delete'));
                row.appendChild(actions);
                nav.appendChild(row);
            });
        });
        if (!list.length)
            nav.appendChild(el('p', 'empty', $('search').value ? 'Nothing found' : 'No chats yet'));
    }

    /* ---------------- the message thread ---------------- */

    var nodes = new WeakMap();      /* message or part -> its element */
    var renderQueued = false;

    function scheduleRender() {
        if (renderQueued) return;
        renderQueued = true;
        setTimeout(function () {
            renderQueued = false;
            if (running && running.conv === conv) renderMessage(running.message);
        }, 60);
    }

    function answerText(m) {
        return m.parts.filter(function (p) { return p.type === 'text'; })
                      .map(function (p) { return p.text; }).join('\n\n');
    }

    /* a message's time: "14:05" today, "Dec 20, 14:05" this year, else with the year */
    function when(ms) {
        var d = new Date(ms), now = new Date(), t = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        if (d.toDateString() === now.toDateString()) return t;
        var o = { month: 'short', day: 'numeric' };
        if (d.getFullYear() !== now.getFullYear()) o.year = 'numeric';
        return d.toLocaleDateString([], o) + ', ' + t;
    }

    function seconds(ms) {
        if (ms < 1000) return ms + ' ms';
        if (ms < 60000) return (ms / 1000).toFixed(1) + ' s';
        return Math.floor(ms / 60000) + ' min ' + Math.round(ms % 60000 / 1000) + ' s';
    }

    function renderThread() {
        var thread = $('thread');
        thread.textContent = '';
        nodes = new WeakMap();
        if (conv.incognito)
            thread.appendChild(el('div', 'incognito-note', 'Incognito: this chat is kept only in this browser, and ' +
                                  'nothing in it is remembered or searched later. Delete it from the list when you are done.'));
        if (!conv.messages.length)
            thread.appendChild(el('div', 'welcome', 'How can I help?'));
        conv.messages.forEach(function (m) { renderMessage(m, !running || running.message !== m); });
    }

    function renderMessage(m, final) {
        var box = nodes.get(m);
        if (!box) {
            box = el('article', 'msg ' + m.role);
            nodes.set(m, box);
            $('thread').appendChild(box);
            if (m.role === 'user') renderUser(box, m);
            else {
                box.appendChild(el('div', 'parts'));
                box.appendChild(el('div', 'after'));
            }
        }
        if (m.role === 'user') return;
        var live = !!running && running.message === m;
        var parts = box.firstChild;
        m.parts.forEach(function (p, i) {
            var active = live && i === m.parts.length - 1;
            var node = nodes.get(p);
            if (!node) {
                node = makePart(p);
                nodes.set(p, node);
                parts.appendChild(node);
            }
            updatePart(node, p, active, final);
        });
        var after = box.lastChild;
        after.textContent = '';
        if (live) {
            if (!m.parts.length) after.appendChild(el('span', 'waiting', '●●●'));
            return;
        }
        if (m.stopped) after.appendChild(el('div', 'stopped', 'Stopped'));
        var dls = downloads(m);
        if (dls) after.appendChild(dls);
        if (m.sources && m.sources.length) after.appendChild(sourceChips(m.sources));
        var bar = el('div', 'bar');
        bar.appendChild(button('Copy', 'ghost', function (e) { copy(answerText(m), e.target); }));
        bar.appendChild(button('Regenerate', 'ghost', function () { regenerate(m); }));
        bar.appendChild(button('Delete', 'ghost', function () { deleteMessage(m); }));
        var info = [];
        if (m.time) info.push(when(m.time));
        if (m.ms) info.push(seconds(m.ms));
        if (m.usage) info.push(m.usage.completion + ' tokens');
        if (m.usage && m.usage.perSecond) info.push(m.usage.perSecond.toFixed(1) + ' tok/s');
        if (info.length) bar.appendChild(el('span', 'info', info.join(' · ')));
        after.appendChild(bar);
    }

    /* ---- the files offered in the chat (show_files, bundle_app): their links are at the step that made them, which can be
       far up.  Repeated under the answer, with any offered earlier that the answer names; and the names become links ---- */

    function offeredIn(m, found) {
        (m.parts || []).forEach(function (p) {
            (p.files || []).forEach(function (f) {
                if ((f.shown || f.folder) && !f.image && /^\/apps\/chat\/sandbox-(file|zip)\?/.test(f.url || '')) {
                    delete found[f.path];               /* made again: the newest, last */
                    found[f.path] = f;
                }
            });
        });
        return found;
    }

    function fileLink(f, text, cls) {
        var a = el('a', cls || '', text);
        a.href = f.url;
        a.setAttribute('download', f.folder ? '' : f.path.replace(/^.*\//, ''));
        a.title = 'Download ' + f.path + (f.folder ? ' as .zip' : '');
        return a;
    }

    /* make the names of files in an answer's text links -> the files named.  By path, or by name alone when it is one
       file's; whole names only, and not in code blocks (commands) */
    function linkNames(node, files) {
        var names = {}, named = [], paths = Object.keys(files);
        paths.forEach(function (p) {
            var base = p.replace(/^.*\//, '');
            names[p] = files[p];
            if (base.length > 5 && !files[p].folder && paths.filter(function (q) { return q.replace(/^.*\//, '') === base; }).length === 1)
                names[base] = files[p];
        });
        function file(s) {
            s = s.trim().replace(/^sandbox:/, '').replace(/^(\/home\/[^\/]+|~|\.)\//, '').replace(/^\//, '').replace(/\/$/, '');
            return Object.prototype.hasOwnProperty.call(names, s) ? names[s] : null;
        }
        function use(f) { if (named.indexOf(f) < 0) named.push(f); return f; }
        var walk = document.createTreeWalker(node, NodeFilter.SHOW_TEXT), texts = [], t;
        while ((t = walk.nextNode())) if (!t.parentNode.closest('pre, .code-block, button')) texts.push(t);
        texts.forEach(function (t) {
            var link = t.parentNode.closest('a'), bits = t.nodeValue.split(/([^\s"'`()\[\]<>,;:!?*|]+)/), out = document.createDocumentFragment(), hit = false;
            if (link) {                                 /* the model's own idea of a link to it */
                var href = '', to;
                try { href = decodeURIComponent(link.getAttribute('href') || ''); } catch (e) {}
                to = file(href) || (/^https?:/i.test(href) ? null : file(t.nodeValue));
                if (to) { use(to); link.href = to.url; link.setAttribute('download', to.folder ? '' : to.path.replace(/^.*\//, '')); link.removeAttribute('target'); }
                return;
            }
            var code = t.parentNode.closest('code');
            if (code && !file(code.textContent)) return;        /* a command that has the name in it */
            bits.forEach(function (b, i) {
                var end = i % 2 ? /\.*$/.exec(b)[0] : '', w = end ? b.slice(0, -end.length) : b, f = i % 2 && w ? file(w) : null;
                /* a folder's plain name is an ordinary word unless it is written as code or as a path */
                if (f && f.folder && w.indexOf('/') < 0 && !code) f = null;
                if (!f) return out.appendChild(document.createTextNode(b));
                hit = true;
                out.appendChild(fileLink(use(f), w));
                if (end) out.appendChild(document.createTextNode(end));
            });
            if (hit) t.parentNode.replaceChild(out, t);
        });
        return named;
    }

    function downloads(m) {
        var c = conv, before = {}, i = c ? c.messages.indexOf(m) : -1;
        for (var j = 0; j <= i; j++) offeredIn(c.messages[j], before);
        if (!Object.keys(before).length) return null;
        var list = offeredIn(m, {});
        m.parts.forEach(function (p) {
            var node = nodes.get(p);
            if (p.type !== 'text' || !node) return;
            if (!node._named) node._named = linkNames(node, before);
            node._named.forEach(function (f) { if (!list[f.path]) list[f.path] = f; });
        });
        var paths = Object.keys(list);
        if (!paths.length) return null;
        var box = el('div', 'sources downloads');
        box.appendChild(el('span', 'label', 'Downloads'));
        paths.slice(-12).forEach(function (p) {
            var f = list[p], a = fileLink(f, '⬇ ' + (f.path === '(home)' ? f.path : f.path.replace(/^.*\//, '')) + (f.folder ? '.zip' : ''), 'chip');
            a.appendChild(el('small', '', sizeText(f.size)));
            box.appendChild(a);
        });
        return box;
    }

    function renderUser(box, m) {
        var bubble = el('div', 'bubble');
        (m.attachments || []).forEach(function (a) { bubble.appendChild(attachmentChip(a)); });
        if (m.content) bubble.appendChild(el('div', 'text', m.content));
        box.appendChild(bubble);
        var bar = el('div', 'bar');
        bar.appendChild(button('Copy', 'ghost', function (e) { copy(m.content, e.target); }));
        bar.appendChild(button('Edit', 'ghost', function () { edit(box, m); }));
        bar.appendChild(button('Delete', 'ghost', function () { deleteMessage(m); }));
        if (m.time) {
            var t = el('span', 'info', when(m.time));
            t.title = new Date(m.time).toLocaleString();
            bar.appendChild(t);
        }
        box.appendChild(bar);
    }

    function edit(box, m) {
        if (running) return toast('Stop the current answer first.');
        box.textContent = '';
        var ta = el('textarea', 'editbox');
        ta.value = m.content;
        box.appendChild(ta);
        var bar = el('div', 'bar show');
        bar.appendChild(button('Send', 'primary', function () {
            var i = conv.messages.indexOf(m);
            if (i < conv.messages.length - 2 && !confirm('Later messages will be removed. Continue?')) return;
            m.content = ta.value.trim();
            conv.messages.length = i + 1;
            conv.updated = Date.now();
            persist(conv);
            ask();
        }));
        bar.appendChild(button('Cancel', 'ghost', function () { renderThread(); }));
        box.appendChild(bar);
        ta.style.height = ta.scrollHeight + 'px';
        ta.focus();
    }

    function regenerate(m) {
        if (running) return toast('Stop the current answer first.');
        var i = conv.messages.indexOf(m);
        if (i < conv.messages.length - 1 && !confirm('Later messages will be removed. Continue?')) return;
        conv.messages.length = i;
        ask();
    }

    /* a question goes with its answer; an answer can go alone */
    function deleteMessage(m) {
        if (running && running.conv === conv) return toast('Stop the current answer first.');
        var i = conv.messages.indexOf(m);
        var n = m.role === 'user' && conv.messages[i + 1] && conv.messages[i + 1].role === 'assistant' ? 2 : 1;
        conv.messages.splice(i, n);
        conv.updated = Date.now();
        if (conv.messages.length) persist(conv);
        else history.remove(conv.id).then(refreshList);
        renderThread();
        showContext();
    }

    /* thinking and tool sections: open as the setting says, until the user
       opens or closes one, which then stays as they left it */
    function autoOpen(d, active) {
        if (d.dataset.user) return;
        var open = prefs.display === 'open' || (prefs.display === 'running' && active);
        if (d.open !== open) d.open = open;
    }

    function collapsible(cls) {
        var d = el('details', cls);
        var s = el('summary');
        s.addEventListener('click', function () { d.dataset.user = '1'; });
        d.appendChild(s);
        return d;
    }

    function sizeText(n) {
        return n < 1024 ? n + ' B' : n < 1048576 ? Math.round(n / 1024) + ' kB' : (n / 1048576).toFixed(1) + ' MB';
    }

    /* a text or code file of the sandbox, shown in the chat: highlighted, the first lines, with a
       download; an HTML file can also be previewed, in an iframe with an origin of its own (sandbox
       without allow-same-origin), so its scripts cannot reach Rampart Studio */
    var VIEW_LINES = 400;
    var LANGS = { js: 'javascript', mjs: 'javascript', ts: 'typescript', py: 'python', html: 'markup', htm: 'markup',
                  xml: 'markup', svg: 'markup', css: 'css', json: 'json', sh: 'bash', bash: 'bash', c: 'c', h: 'c',
                  cpp: 'cpp', cc: 'cpp', hpp: 'cpp', java: 'java', go: 'go', rs: 'rust', rb: 'ruby', php: 'php',
                  sql: 'sql', md: 'markdown', yml: 'yaml', yaml: 'yaml', pl: 'perl', lua: 'lua', ini: 'ini',
                  toml: 'toml', csv: 'csv', txt: 'text', log: 'text' };

    function fileViewer(f) {
        var box = el('div', 'file-view'), head = el('div', 'file-head'), body = el('div', 'file-body md');
        var name = f.path.replace(/^.*\//, ''), ext = (/\.([A-Za-z0-9]+)$/.exec(name) || [])[1] || '';
        head.appendChild(el('code', '', f.path));
        head.appendChild(el('small', '', sizeText(f.size)));
        var tools = el('span', 'file-tools');
        var frame = null, text = null;
        if (f.kind === 'html') tools.appendChild(button('Preview', 'ghost', function () {
            if (frame) { frame.remove(); frame = null; body.hidden = false; return; }
            if (text === null) return;
            frame = document.createElement('iframe');
            frame.setAttribute('sandbox', 'allow-scripts allow-forms allow-modals');
            frame.setAttribute('referrerpolicy', 'no-referrer');
            frame.title = 'Preview of ' + f.path + ' (static: requests to its own server do not work here)';
            frame.srcdoc = text;
            body.hidden = true;
            box.appendChild(frame);
        }, 'Show the page (static), or its source again'));
        var dl = el('a', 'dl', 'Download');
        dl.href = f.url;
        dl.setAttribute('download', name);
        tools.appendChild(dl);
        head.appendChild(tools);
        box.appendChild(head);
        box.appendChild(body);
        body.appendChild(el('p', 'note', 'Loading…'));
        fetch(f.url, { credentials: 'same-origin' }).then(function (r) {
            if (!r.ok) throw new Error(r.status);
            return r.text();
        }).then(function (t) {
            text = t;
            var lines = t.split('\n'), part = lines.slice(0, VIEW_LINES).join('\n'), fence = '```';
            while (part.indexOf(fence) >= 0) fence += '`';
            body.textContent = '';
            StudioMarkdown.render(body, fence + (LANGS[ext.toLowerCase()] || 'text') + '\n' + part + '\n' + fence, true);
            if (lines.length > VIEW_LINES)
                body.appendChild(el('p', 'note', (lines.length - VIEW_LINES) + ' more lines: download the file to see all of it.'));
        }).catch(function () {
            body.textContent = '';
            body.appendChild(el('p', 'note', 'The file could not be loaded (it may have been changed or removed since).'));
        });
        return box;
    }

    function makePart(p) {
        if (p.type === 'text') return el('div', 'md');
        if (p.type === 'error') return el('div', 'error', p.text);
        if (p.type === 'think') {
            var d = collapsible('think');
            var body = el('div', 'think-body md');
            followOwnTail(body);
            d.appendChild(body);
            return d;
        }
        var wrap = el('div', 'tool');
        var t = collapsible('tool-details');
        var tb = el('div', 'tool-body');
        tb.appendChild(el('div', 'label', 'Arguments'));
        var args = p.args || '{}';
        try { args = JSON.stringify(JSON.parse(args), null, 2); } catch (e) {}
        tb.appendChild(el('pre', 'args', args));
        t.appendChild(tb);
        wrap.appendChild(t);
        wrap.appendChild(el('div', 'ask'));
        wrap.appendChild(el('div', 'images'));
        return wrap;
    }

    function updatePart(node, p, active, final) {
        if (p.type === 'text') {
            if (node._text !== p.text || (final && !node._final)) {
                node._text = p.text;
                node._final = !!final;
                node._named = null;
                StudioMarkdown.render(node, p.text, final);
            }
            return;
        }
        if (p.type === 'think') {
            node.firstChild.textContent = p.started ? 'Thinking…'
                : p.ms ? 'Thought for ' + seconds(p.ms) : 'Thought';
            node.classList.toggle('live', !!p.started);
            autoOpen(node, active);
            var body = node.lastChild;
            if (node._text !== p.text) {
                node._text = p.text;
                StudioMarkdown.render(body, p.text);
                if (!body._detached) body.scrollTop = body.scrollHeight;
            }
            return;
        }
        if (p.type !== 'tool') return;
        var d = node.firstChild, state = { waiting: 'queued', approve: 'needs permission', running: 'running',
            ok: '', error: 'failed', denied: 'not allowed', stopped: 'stopped' }[p.status] || '';
        node.className = 'tool ' + p.status;
        d.firstChild.textContent = p.label + (state ? ' — ' + state : '') +
                                   (p.ms !== undefined ? ' (' + seconds(p.ms) + ')' : '');
        autoOpen(d, active && p.status !== 'ok');
        if (p.status === 'approve') d.open = true;      /* show what is being asked */
        if (p.result !== undefined && !node._result) {
            node._result = true;
            d.lastChild.appendChild(el('div', 'label', 'Result'));
            d.lastChild.appendChild(el('pre', 'result', p.summary || p.result));
            if (p.summary && p.summary !== p.result) {
                var raw = el('details', 'raw');
                raw.appendChild(el('summary', '', 'Sent to the model (' + p.result.length + ' characters)'));
                raw.appendChild(el('pre', '', p.result));
                d.lastChild.appendChild(raw);
            }
            (p.images || []).forEach(function (src) {
                if (/^data:image\//.test(src)) node.lastChild.appendChild(picture(src));
            });
            /* files the code tools made or changed in the chat's sandbox: images shown, others downloads;
               those the model chose to show (show_files): text and code in a viewer, folders as a .zip or .tar.gz */
            if (p.files && p.files.length) {
                var fl = el('div', 'sandbox-files');
                p.files.forEach(function (f) {
                    if (f.folder && /^\/apps\/chat\/sandbox-zip\?/.test(f.url || '')) {
                        return ['.zip', '.tar.gz'].forEach(function (as) {
                            var z = el('a', 'chip', '⬇ ' + f.path + (f.path === '(home)' ? '' : '/') + ' as ' + as);
                            z.href = f.url + (as === '.zip' ? '' : '&as=tar.gz');
                            z.appendChild(el('small', '', f.count + ' file' + (f.count === 1 ? '' : 's') + ', ' + sizeText(f.size)));
                            fl.appendChild(z);
                        });
                    }
                    if (!/^\/apps\/chat\/sandbox-file\?/.test(f.url || '')) return;
                    if (f.shown && (f.kind === 'text' || f.kind === 'html'))
                        return node.lastChild.appendChild(fileViewer(f));
                    if (f.image) {
                        var im = picture(f.url);
                        im.className = 'made';
                        im.title = f.path;
                        node.lastChild.appendChild(im);
                    }
                    var a = el('a', 'chip', (f.shown ? '⬇ ' : f.changed ? '✎ ' : '+ ') + f.path);
                    a.href = f.url;
                    a.setAttribute('download', f.path.replace(/^.*\//, ''));
                    a.appendChild(el('small', '', sizeText(f.size)));
                    fl.appendChild(a);
                });
                if (fl.firstChild) node.lastChild.appendChild(fl);
                /* a single-file app: how to start it, whatever the model says of it */
                p.files.forEach(function (f) {
                    if (!f.run || !f.run.cmd) return;
                    var how = el('div', 'howto');
                    how.appendChild(el('div', '', 'To run it on ' + f.run.system + ', in a terminal, in the folder you saved it in:'));
                    how.appendChild(el('pre', '', f.run.cmd));
                    if (f.run.note) how.appendChild(el('small', '', f.run.note));
                    node.lastChild.appendChild(how);
                });
            }
            /* images Rampart Studio's image tools made, from its Images API */
            (p.gallery || []).forEach(function (g) {
                if (!/^\/apps\/ris\/image\.png\?/.test(g.url || '')) return;
                var img = picture(g.url);
                img.className = 'made';
                img.title = 'Also in your Images gallery';
                node.lastChild.appendChild(img);
            });
        }
        var ask = node.children[1];
        if (p.status === 'approve' && !ask.firstChild) {
            var answer = function (a) {
                if (a === 'always') (running.conv.allowed = running.conv.allowed || []).push(p.name);
                sendCmd({ cmd: 'approve', id: p.id, answer: a });
                ask.textContent = '';
                p.status = 'waiting';
                scheduleRender();
            };
            if (p.name === 'request_internet') {
                /* internet access for the chat's sandbox: these hosts, all hosts, or neither */
                var na = {};
                try { na = JSON.parse(p.args || '{}'); } catch (e) {}
                var hosts = (Array.isArray(na.hosts) ? na.hosts : [na.hosts]).filter(Boolean).map(String);
                var q = el('span', 'net-ask');
                q.appendChild(document.createTextNode('Allow the sandbox to reach '));
                q.appendChild(el('strong', '', hosts.join(', ') || '(no hosts given)'));
                q.appendChild(document.createTextNode(' for this chat?'));
                if (na.reason) { q.appendChild(el('br')); q.appendChild(el('small', '', String(na.reason))); }
                ask.appendChild(q);
                ask.appendChild(button(hosts.length > 1 ? 'Allow these hosts' : 'Allow this host', 'primary', function () { answer('allow'); }));
                ask.appendChild(button('Allow access to all hosts', '', function () { answer('all'); }));
                ask.appendChild(button('Deny', 'ghost', function () { answer('deny'); }));
            } else {
                ask.appendChild(el('span', '', 'Allow this tool call?'));
                ask.appendChild(button('Allow', 'primary', function () { answer('allow'); }));
                ask.appendChild(button('Always in this chat', '', function () { answer('always'); }));
                ask.appendChild(button('Deny', 'ghost', function () { answer('deny'); }));
            }
        } else if (p.status !== 'approve')
            ask.textContent = '';
    }

    function picture(src) {
        var img = el('img', 'thumb');
        img.src = src;
        img.alt = 'image';
        img.addEventListener('click', function () {
            var d = el('dialog', 'viewer');
            var big = el('img');
            big.src = src;
            d.appendChild(big);
            d.addEventListener('click', function () { d.close(); d.remove(); });
            document.body.appendChild(d);
            d.showModal();
        });
        return img;
    }

    function sourceChips(sources) {
        var box = el('div', 'sources'), SHOWN = 6;
        box.appendChild(el('span', 'label', 'Sources'));
        function chip(s) {
            var host = '';
            try { host = new URL(s.link).hostname.replace(/^www\./, ''); } catch (e) {}
            var a = el('a', 'chip', (s.title || host).slice(0, 60));
            if (/^https?:\/\//i.test(s.link)) a.href = s.link;
            a.target = '_blank';
            a.rel = 'noopener noreferrer';
            a.title = s.link;
            if (host) a.appendChild(el('small', '', host));
            return a;
        }
        sources.slice(0, SHOWN).forEach(function (s) { box.appendChild(chip(s)); });
        if (sources.length > SHOWN) {
            var more = button('+' + (sources.length - SHOWN) + ' more', 'chip', function () {
                more.remove();
                sources.slice(SHOWN).forEach(function (s) { box.appendChild(chip(s)); });
            });
            box.appendChild(more);
        }
        return box;
    }

    /* ---------------- scrolling ---------------- */

    /* A scrolling box follows new content while it is at the bottom.  Any
       move up by the user releases it; returning to the bottom, or the
       jump button, takes it up again. */
    function watchScroll(box, onChange) {
        var last = box.scrollTop, touching = false;
        function atBottom() { return box.scrollHeight - box.scrollTop - box.clientHeight < 24; }
        function set(detached) {
            if (box._detached !== detached) { box._detached = detached; if (onChange) onChange(); }
        }
        box.addEventListener('wheel', function (e) {
            if (e.deltaY < 0 && box.scrollHeight > box.clientHeight) set(true);
        }, { passive: true });
        box.addEventListener('touchstart', function () { touching = true; }, { passive: true });
        box.addEventListener('touchend', function () { touching = false; }, { passive: true });
        box.addEventListener('scroll', function () {
            /* moving up is the user: following only ever moves down */
            if (box.scrollTop < last - 2 && !atBottom()) set(true);
            else if (atBottom() && !touching) set(false);
            last = box.scrollTop;
        }, { passive: true });
        box._detached = false;
        box._attach = function () { set(false); box.scrollTop = box.scrollHeight; };
    }

    function followOwnTail(box) { watchScroll(box); }

    function follow(force) {
        var s = $('scroller');
        if (force) s._attach();
        else if (!s._detached) s.scrollTop = s.scrollHeight;
        $('tobottom').hidden = !s._detached;
    }

    /* ---------------- attachments ---------------- */

    function attachmentChip(a, onremove) {
        var c = el('span', 'attachment ' + a.kind);
        if (a.kind === 'image' && a.data) c.appendChild(picture(a.data));
        else c.appendChild(el('span', '', '📄 ' + a.name + (a.loading ? ' (reading…)' : '')));
        if (onremove) c.appendChild(button('✕', 'icon', onremove, 'Remove ' + a.name));
        return c;
    }

    function showAttachments() {
        var box = $('attachments');
        box.textContent = '';
        pending.forEach(function (a) {
            box.appendChild(attachmentChip(a, function () {
                pending.splice(pending.indexOf(a), 1);
                showAttachments();
            }));
        });
    }

    function readAs(file, how) {
        return new Promise(function (resolve, reject) {
            var r = new FileReader();
            r.onload = function () { resolve(r.result); };
            r.onerror = function () { reject(r.error); };
            r['readAs' + how](file);
        });
    }

    /* downscale, and turn anything the browser can show into PNG or JPEG */
    function readImage(file) {
        return createImageBitmap(file).then(function (bmp) {
            var scale = Math.min(1, IMAGE_EDGE / Math.max(bmp.width, bmp.height));
            if (scale === 1 && /^image\/(png|jpeg)$/.test(file.type) && file.size < 2 * 1024 * 1024)
                return readAs(file, 'DataURL');
            var c = el('canvas');
            c.width = Math.max(1, Math.round(bmp.width * scale));
            c.height = Math.max(1, Math.round(bmp.height * scale));
            var g = c.getContext('2d');
            var png = file.type === 'image/png' && file.size < 1024 * 1024;
            if (!png) { g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); }
            g.drawImage(bmp, 0, 0, c.width, c.height);
            return c.toDataURL(png ? 'image/png' : 'image/jpeg', 0.9);
        });
    }

    function addFiles(files) {
        Array.prototype.forEach.call(files, function (file) {
            var isImage = /^image\//.test(file.type) && file.type !== 'image/svg+xml';
            var info = modelInfo[prefs.model];
            if (file.size > FILE_MAX) return toast(file.name + ' is larger than 20 MB.');
            /* with Rampart Studio's images, the image tools can use an image the model cannot see */
            if (isImage && info && !info.vision && !(me && me.images))
                return toast('This model cannot see images, so ' + file.name + ' was not attached.');
            var a = { kind: isImage ? 'image' : 'doc', name: file.name || 'pasted', loading: true };
            pending.push(a);
            showAttachments();
            /* the original, for the code sandbox (~/uploads); not enumerable, so never saved with the chat */
            var raw = !serverSettings.code ? Promise.resolve() : readAs(file, 'DataURL').then(function (url) {
                Object.defineProperty(a, 'raw', { value: url.slice(url.indexOf(',') + 1), writable: true,
                                                  configurable: true, enumerable: false });
            });
            var work = isImage
                ? readImage(file).then(function (data) { a.data = data; })
                : readAs(file, 'ArrayBuffer').then(function (buf) {
                    /* text files are read here; others (PDF, Word, ...) by the server */
                    var bytes = new Uint8Array(buf);
                    if (bytes.subarray(0, 8000).indexOf(0) < 0 && !/\.(pdf|rtf|eml|mbox)$/i.test(a.name)) {
                        try {
                            a.text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
                            return;
                        } catch (e) {}
                    }
                    return readAs(file, 'DataURL').then(function (url) {
                        return api('extract.json', { name: a.name, data: url.slice(url.indexOf(',') + 1) });
                    }).then(function (r) { a.text = r.text; });
                });
            Promise.all([work, raw]).then(function () {
                delete a.loading;
                showAttachments();
            }).catch(function (e) {
                if (pending.indexOf(a) >= 0) pending.splice(pending.indexOf(a), 1);
                showAttachments();
                toast(a.name + ': ' + (e && e.message || 'could not be read'));
            });
        });
    }

    /* ---------------- header and composer ---------------- */

    function showModel() {
        var info = modelInfo[prefs.model];
        $('modelname').textContent = !info ? '' : info.loading ? info.name + ' · loading…' :
            !info.online ? 'model server not reachable' + (info.error ? ' (' + info.error + ')' : '')
            : info.name + (info.vision ? ' · vision' : '');
        /* the model Rampart Studio runs, while it starts: ask again until it is ready */
        clearTimeout(showModel.timer);
        if (info && info.loading) {
            var id = prefs.model;
            showModel.timer = setTimeout(function () {
                if (prefs.model === id) sendCmd({ cmd: 'model', model: id }).catch(function () {});
            }, 3000);
        }
        showContext();
    }

    /* set up the controls for the model now in use */
    function chooseModel(id) {
        var m = models.filter(function (x) { return x.id === id; })[0];
        if (!m) return;
        $('think').hidden = !m.thinking;
        var effort = $('effort');
        effort.textContent = '';
        effort.appendChild(new Option('default effort', ''));
        m.efforts.forEach(function (e) { effort.appendChild(new Option(e + ' effort', e)); });
        effort.value = m.efforts.indexOf(prefs.effort) >= 0 ? prefs.effort : '';
        effort.hidden = !m.efforts.length || !prefs.think;
        sendCmd({ cmd: 'model', model: id });
    }

    function showContext() {
        var info = modelInfo[prefs.model], used = 0;
        for (var i = conv ? conv.messages.length - 1 : -1; i >= 0; i--) {
            var u = conv.messages[i].usage;
            if (u) { used = u.total; break; }
        }
        $('context').textContent = used && info && info.maxTokens
            ? Math.round(used / info.maxTokens * 100) + '% of ' + Math.round(info.maxTokens / 1024) + 'k context' : '';
    }

    function showToggles() {
        $('websearch').hidden = !serverSettings.webSearch;
        $('websearch').setAttribute('aria-pressed', !!prefs.search);
        $('codebtn').hidden = !serverSettings.code;
        $('codebtn').setAttribute('aria-pressed', !!prefs.code);
        $('think').setAttribute('aria-pressed', !!prefs.think);
        /* Memory: when the user has it on; per chat; an incognito chat has none */
        var mo = serverSettings.memory, mb = $('memorybtn');
        mb.hidden = !(mo && mo.allowed && mo.on);
        mb.disabled = !!(conv && conv.incognito);
        mb.setAttribute('aria-pressed', !!conv && memoryOn(conv));
        mb.title = conv && conv.incognito ? 'An incognito chat is never remembered' :
            'Memory for this chat: when off, this chat neither uses what is remembered nor adds to it';
        var on = serverSettings.servers.filter(function (s) { return s.selected; });
        $('mcpbtn').hidden = !serverSettings.mcp;
        if (!serverSettings.mcp) $('mcpmenu').hidden = true;
        $('mcpbtn').textContent = 'MCP' + (on.length ? ' (' + on.length + ')' : '') + ' ▾';
        $('mcpbtn').setAttribute('aria-pressed', on.length > 0);
    }

    /* the bar's Memory page link: memory offered and on for this user */
    function showMemoryLink(on) {
        $('memorynav').hidden = !on;
        $('appnav').hidden = !me.images && !me.models && !on;
    }

    /* does this chat use and feed memory (when the user has memory on) */
    function memoryOn(c) {
        return !c.incognito && c.memory !== false;
    }

    /* an on/off switch: a checkbox drawn as one */
    function toggle(on, label, change) {
        var box = check(on);
        box.className = 'switch';
        box.setAttribute('role', 'switch');
        box.setAttribute('aria-label', label);
        box.addEventListener('change', function () { change(box.checked); });
        return box;
    }

    /* The MCP dropdown.  Built when the server's list arrives, never from
       inside a click on it: removing the clicked element would close it. */
    function buildToolMenu() {
        var menu = $('mcpmenu');
        menu.textContent = '';
        menu.appendChild(el('div', 'menu-title', 'MCP servers'));
        serverSettings.servers.forEach(function (s) {
            var row = el('div', 'mcp-row');
            row.dataset.id = s.id;
            var text = el('div', 'mcp-text');
            text.appendChild(el('span', 'mcp-name', s.name));
            var note = s.tools !== null ? s.tools + ' tools' : 'not connected yet';
            if (/^Failed/.test(adminNotes[s.id] || '')) note = 'could not connect';
            if (s.own) note += ' · yours';
            if (s.shared) note += ' · ' + (SERVER_FOR[s.shared] || '').toLowerCase();
            text.appendChild(el('small', '', note));
            row.appendChild(text);
            if (s.own) {
                row.appendChild(button('✎', 'icon', function () {
                    var def = mine.filter(function (x) { return x.id === s.id; })[0];
                    if (def) openServerDialog(def);
                }, 'Edit ' + s.name));
                row.appendChild(button('✕', 'icon', function () {
                    if (confirm('Remove ' + s.name + '?')) sendCmd({ cmd: 'mcp_remove', server: s.id });
                }, 'Remove ' + s.name));
            }
            row.appendChild(toggle(s.selected, 'Use ' + s.name, function (on) {
                sendCmd({ cmd: 'mcp_select', server: s.id, on: on });
            }));
            menu.appendChild(row);
        });
        if (!serverSettings.servers.length)
            menu.appendChild(el('p', 'note', 'No servers yet.'));
        if (!serverSettings.canAdd) return;
        menu.appendChild(button('+ Add server', 'wide', function () {
            $('mcpmenu').hidden = true;
            if (me.admin) {                 /* a shared server, with all options */
                formWanted = 'admin';
                adminData = null;
                sendCmd({ cmd: 'admin_get' });
            } else
                openServerDialog(null);
        }));
    }

    /* the settings dialog holding only the form for one's own server */
    function openServerDialog(server) {
        var d = $('settings');
        d.textContent = '';
        var head = el('div', 'dlg-head');
        head.appendChild(el('span', 'spacer'));
        head.appendChild(button('✕', 'icon', function () { d.close(); }, 'Close'));
        d.appendChild(head);
        d.appendChild(el('div', 'dlg-body'));
        serverForm(server, 'mine');
        if (!d.open) d.showModal();
    }

    /* ---------------- background processes in the chat's sandbox ---------------- */

    var procsByConv = {}, procsAsked = null, procsTimer = null;

    function askProcs() {
        if (!serverSettings.code || !socket || procsAsked === conv.id) return;
        procsAsked = conv.id;
        sendCmd({ cmd: 'sandbox_procs', conv: conv.id }).catch(function () {});
    }

    function mmss(s) {
        s = Math.max(0, Math.round(s));
        return Math.floor(s / 60) + ':' + ('0' + s % 60).slice(-2);
    }

    function renderProcs() {
        var box = $('procs'), got = procsByConv[conv.id];
        var live = got ? got.list.filter(function (p) { return p.running; }) : [];
        box.hidden = !live.length;
        box.textContent = '';
        clearInterval(procsTimer);
        if (!live.length) return;
        box.appendChild(el('span', 'label', 'Running in this chat\'s sandbox'));
        live.forEach(function (p) {
            var row = el('span', 'proc');
            var cmd = p.command.length > 60 ? p.command.slice(0, 57) + '…' : p.command;
            row.appendChild(el('code', '', cmd));
            var left = el('small', '', '');
            row.appendChild(left);
            row.appendChild(button('Stop', 'ghost', function () {
                sendCmd({ cmd: 'sandbox_stop', conv: conv.id, id: p.id }).catch(function () {});
            }, 'Stop ' + p.id));
            row._left = left;
            row._end = got.at + p.left * 1000;
            box.appendChild(row);
        });
        var tick = function () {
            Array.prototype.forEach.call(box.querySelectorAll('.proc'), function (r) {
                r._left.textContent = mmss((r._end - Date.now()) / 1000) + ' left';
            });
        };
        tick();
        procsTimer = setInterval(tick, 1000);
    }

    function showComposer() {
        askProcs();
        renderProcs();
        var here = !!running && running.conv === conv;
        $('stop').hidden = !running;
        $('stop').textContent = running && !here ? 'Stop other chat' : 'Stop';
        $('send').hidden = here;
    }

    function resizeInput() {
        var t = $('input');
        t.style.height = 'auto';
        t.style.height = Math.min(t.scrollHeight, window.innerHeight * (prefs.bigInput ? 0.7 : 0.35)) + 'px';
    }

    /* the larger message box (as Signal's): taller, and Enter adds a new line; Send, or Ctrl/Cmd+Enter, sends */
    function showInputSize() {
        var big = !!prefs.bigInput, b = $('expandinput');
        $('composer').classList.toggle('big', big);
        b.setAttribute('aria-pressed', big);
        b.title = big ? 'Back to the usual message box: Enter sends, Shift+Enter adds a new line'
                      : 'A larger message box: Enter adds a new line, and Send (or Ctrl+Enter) sends';
        $('input').placeholder = big ? 'Send a message (Enter adds a line; Send or Ctrl+Enter sends)' : 'Send a message';
        resizeInput();
    }

    /* ---------------- settings ---------------- */

    function field(parent, label, input) {
        var l = el('label', 'field');
        l.appendChild(el('span', '', label));
        l.appendChild(input);
        parent.appendChild(l);
        return input;
    }

    function textInput(value, placeholder) {
        var i = el('input');
        i.value = value === undefined ? '' : value;
        if (placeholder) i.placeholder = placeholder;
        return i;
    }

    function area(value, placeholder) {
        var t = el('textarea');
        t.rows = 3;
        t.value = value || '';
        if (placeholder) t.placeholder = placeholder;
        return t;
    }

    function select(options, value) {
        var s = el('select');
        options.forEach(function (o) { s.appendChild(new Option(o[1], o[0])); });
        s.value = value;
        return s;
    }

    function check(value) {
        var c = el('input');
        c.type = 'checkbox';
        c.checked = !!value;
        return c;
    }

    var memStats = null, settingsTabNow = null, appTokens = null, newToken = null;
    function openSettings(tab) {
        settingsTabNow = tab;
        var d = $('settings');
        d.textContent = '';
        var head = el('div', 'dlg-head');
        head.appendChild(button('Chat', tab === 'chat' ? 'tab active' : 'tab', function () { openSettings('chat'); }));
        if (me.admin)
            head.appendChild(button('Administration', tab === 'admin' ? 'tab active' : 'tab', function () {
                adminData = null;
                sendCmd({ cmd: 'admin_get' });
                openSettings('admin');
            }));
        head.appendChild(el('span', 'spacer'));
        head.appendChild(button('✕', 'icon', function () { d.close(); }, 'Close'));
        d.appendChild(head);
        var body = el('div', 'dlg-body');
        d.appendChild(body);
        if (tab === 'admin') adminTab(body); else chatTab(body);
        if (!d.open) d.showModal();
    }

    function chatTab(body) {
        function bind(key, input) {
            input.addEventListener('change', function () {
                prefs[key] = input.value;
                savePrefs();
                if (key === 'display') renderThread();
            });
            return input;
        }
        bind('system', field(body, 'Extra instructions for the assistant', area(prefs.system)));
        bind('temperature', field(body, 'Temperature (0–2)', textInput(prefs.temperature, 'default')));
        bind('top_p', field(body, 'Top P (0–1)', textInput(prefs.top_p, 'default')));
        bind('top_k', field(body, 'Top K', textInput(prefs.top_k, 'default')));
        bind('max_tokens', field(body, 'Most tokens per reply', textInput(prefs.max_tokens, 'default')));
        bind('display', field(body, 'Thinking and tool sections', select(
            [['collapsed', 'Collapsed'], ['running', 'Open while running'], ['open', 'Always open']], prefs.display)));
        memorySection(body);
    }

    /* Memory: the user's own settings, all off until they turn them on (when the administrator offers it) */
    function memorySection(body) {
        var mo = serverSettings.memory;
        if (!mo || !mo.allowed) return;
        body.appendChild(el('h3', '', 'Memory'));
        body.appendChild(el('p', 'note', 'The assistant remembers what you tell it to (and, if you choose, what seems worth keeping), ' +
            'and can search your earlier chats. Only you see your memories. Turn it off for one chat with Memory under the message box; ' +
            'Incognito chats are never remembered.'));
        var on = field(body, 'Memory', check(mo.on));
        var auto = field(body, 'Save memories automatically', check(mo.autoSave));
        var convs = field(body, 'Search my past conversations', check(mo.searchConvs));
        var read = mo.readerAllowed ? field(body, 'Read my chats afterwards', check(mo.readChats)) : null;
        function dim(off) { [auto, convs, read].forEach(function (c) { if (c) c.disabled = off; }); }
        dim(!mo.on);
        body.appendChild(el('p', 'note', 'Saving automatically: the assistant keeps what seems useful later (preferences, facts about you and ' +
            'your projects) as you chat. Otherwise it saves only when you ask it to remember something. Searching past conversations indexes your chats kept on this server' +
            (serverSettings.storage === 'server' ? '' : ' (chats are kept in your browser here, so there are none to index)') + '.' +
            (read ? ' Reading chats afterwards: once a chat has been quiet for a few minutes it is read again for lasting facts the ' +
                    'assistant missed, and for a summary that helps searching (one or two more requests to your model per chat, which ' +
                    'cost money with a paid online service). Health, money and other private matters are left out.' : '')));
        function set(o) { sendCmd(Object.assign({ cmd: 'memory_set' }, o)); }
        on.addEventListener('change', function () { dim(!on.checked); set({ on: on.checked }); });
        auto.addEventListener('change', function () { set({ autoSave: auto.checked }); });
        convs.addEventListener('change', function () { set({ searchConvs: convs.checked }); });
        if (read) read.addEventListener('change', function () { set({ readChats: read.checked }); });
        /* what is stored, and the index of past chats while it is being made */
        var line = el('p', 'note');
        line.id = 'memstats';
        body.appendChild(line);
        if (!memStats) line.textContent = 'Reading what is stored…';
        else drawMemStats();
        sendCmd({ cmd: 'memory_stats' });            /* the assistant may have saved some since */
        var bar = el('div', 'row');
        bar.appendChild(button('Forget all memories', 'danger', function () {
            if (confirm('Forget every memory the assistant has saved for you? This cannot be undone.')) sendCmd({ cmd: 'memory_forget', what: 'memories' });
        }));
        bar.appendChild(button('Forget everything', 'danger', function () {
            if (confirm('Forget every memory, and remove your conversations from memory\'s index (your chats themselves are kept)? ' +
                        '"Search my past conversations" is turned off. This cannot be undone.')) sendCmd({ cmd: 'memory_forget', what: 'all' });
        }));
        body.appendChild(bar);
        var link = el('p', 'note');
        link.appendChild(document.createTextNode('Your saved memories, to search, change and forget, and your past conversations: the '));
        var a = el('a', '', 'Memory page'); a.href = '/memory/';
        link.appendChild(a); link.appendChild(document.createTextNode('.'));
        body.appendChild(link);
        appSection(body);
    }

    /* tokens for other apps: the memory MCP server (apps/mcp.js) */
    function appSection(body) {
        body.appendChild(el('h4', '', 'Connect another app'));
        body.appendChild(el('p', 'note', 'Other apps that speak MCP (Claude Code, Claude Desktop, other agents) can search your memory ' +
            'and save to it, with a token of their own. A token is shown once, when it is made; revoke it here when the app ' +
            'no longer needs it. It works while Memory is on, and reaches your past chats only if "Search my past conversations" is on.'));
        var row = el('div', 'row mem-add');
        var name = textInput('', 'Name of the app, e.g. "Claude Code on my laptop"');
        function make() { sendCmd({ cmd: 'app_token_add', name: name.value.trim() || 'app' }); name.value = ''; }
        name.addEventListener('keydown', function (e) { if (e.key === 'Enter') { e.preventDefault(); make(); } });
        row.appendChild(name); row.appendChild(button('Make a token', 'ghost', make));
        body.appendChild(row);
        var box = el('div', 'app-tokens');
        box.id = 'apptokens';
        body.appendChild(box);
        newToken = null;
        drawAppTokens();
        sendCmd({ cmd: 'app_tokens' });
    }

    function drawAppTokens() {
        var box = $('apptokens');
        if (!box) return;
        box.textContent = '';
        if (newToken) {
            var url = location.origin + '/apps/mcp/memory', cmd = 'claude mcp add --transport http studio-memory ' + url +
                ' --header "Authorization: Bearer ' + newToken.token + '"';
            var made = el('div', 'token-made');
            made.appendChild(el('p', '', 'Token for ' + newToken.name + ' (copy it now: it is not shown again):'));
            var code = el('pre', 'token', newToken.token);
            made.appendChild(code);
            made.appendChild(button('Copy token', 'ghost', function (e) { copy(newToken.token, e.target); }));
            made.appendChild(el('p', '', 'Address: ' + url + ', with the header Authorization: Bearer <token>. For Claude Code:'));
            made.appendChild(el('pre', 'token', cmd));
            made.appendChild(button('Copy command', 'ghost', function (e) { copy(cmd, e.target); }));
            box.appendChild(made);
        }
        if (!appTokens) { box.appendChild(el('p', 'note', 'Reading…')); return; }
        if (!appTokens.length) { box.appendChild(el('p', 'note', 'No apps connected.')); return; }
        appTokens.forEach(function (t) {
            var r = el('div', 'mem');
            var head = el('div', 'mem-head');
            head.appendChild(el('span', 'mem-text', t.name));
            head.appendChild(el('span', 'mem-date', 'made ' + when(t.created) + (t.used ? ', last used ' + when(t.used) : ', not used yet')));
            head.appendChild(el('span', 'spacer'));
            head.appendChild(button('Revoke', 'ghost', function () {
                if (confirm('Revoke the token for ' + t.name + '? That app can no longer reach your memory.')) {
                    if (newToken && newToken.name === t.name) newToken = null;
                    sendCmd({ cmd: 'app_token_remove', id: t.id });
                }
            }));
            r.appendChild(head);
            box.appendChild(r);
        });
    }

    function drawMemStats() {
        var line = $('memstats'), mo = serverSettings.memory;
        if (!line || !memStats || !memStats.stats) return;
        var st = memStats.stats, j = memStats.job, t = st.memories + (st.memories === 1 ? ' memory' : ' memories') + ' saved; ' +
            st.conversations + (st.conversations === 1 ? ' conversation' : ' conversations') + ' searchable.';
        if (j && j.state === 'running') t += ' Indexing your past chats: ' + j.done + ' of ' + j.total + '…';
        else if (j && j.state === 'error' && mo && mo.searchConvs) t += ' Indexing stopped: ' + j.error + '.';
        line.textContent = t;
    }

    function admin(settings) {
        return sendCmd({ cmd: 'admin_save', settings: settings });
    }

    function adminTab(body) {
        if (!adminData) return body.appendChild(el('p', '', 'Loading…'));
        var a = el('a', '', 'Manage users and sessions');
        a.href = '/apps/auth/admin/';
        a.target = '_blank';
        body.appendChild(a);

        /* the model a user starts with (until they choose another) */
        var choices = [['', me.models ? 'The model Rampart Studio runs (Models page), else the first'
                                       : 'The default in lib/studio-models.js, else the first']].concat(
            (serverSettings.models || []).filter(function (x) { return x.kind !== 'own'; })
                .map(function (x) { return [x.id, x.label]; }));
        var dm = field(body, 'Default chat model', select(choices, adminData.defaultModel || ''));
        dm.addEventListener('change', function () { admin({ defaultModel: dm.value }); });
        var storage = field(body, 'Keep conversations', select(
            [['browser', 'In each user\'s browser'], ['server', 'On this server']], adminData.storage));
        storage.addEventListener('change', function () { admin({ storage: storage.value }); });
        var ws = field(body, 'Offer web search', check(adminData.webSearch));
        ws.addEventListener('change', function () { admin({ webSearch: ws.checked }); });
        var mem = field(body, 'Offer memory to users', check(adminData.memory));
        mem.addEventListener('change', function () { admin({ memory: mem.checked }); });
        body.appendChild(el('p', 'note', 'Each user turns it on for themselves in their Chat settings (it is off until they do): ' +
            'memories they ask the assistant to keep, optionally saved automatically, and a search of their chats kept on this server. ' +
            'Turned off here, it is not offered or used; what users stored is kept until they forget it.'));
        var mrd = field(body, 'Let users have their chats read afterwards', check(adminData.memoryReader));
        mrd.addEventListener('change', function () { admin({ memoryReader: mrd.checked }); });
        body.appendChild(el('p', 'note', 'Off by default. Allowed, each user can turn on "Read my chats afterwards" in their Memory settings: ' +
            'a chat that has been quiet for a few minutes is read once more for memories and a summary, in the background. ' +
            'It takes one or two more requests to the user\'s model per chat, so it keeps a local model busier.'));
        if (adminData.rampartDocsInstalled) {
            var rd = field(body, 'Offer Rampart\'s documentation to the model', check(adminData.rampartDocs));
            rd.addEventListener('change', function () { admin({ rampartDocs: rd.checked }); });
            body.appendChild(el('p', 'note', 'A rampart_docs tool, and an instruction to read the documentation ' +
                'before answering about Rampart or writing Rampart code (Rampart is not Node.js).'));
        }
        var um = field(body, 'Users may add their own MCP servers', check(adminData.userMcp));
        um.addEventListener('change', function () { admin({ userMcp: um.checked }); });
        body.appendChild(el('p', 'note', 'Their own servers must be HTTP at public addresses. Servers you add ' +
                                         'below can be anywhere; share one with all users to put it in their menu.'));

        var umd = field(body, 'Users may add their own models (online API services)', check(adminData.userModels));
        umd.addEventListener('change', function () { admin({ userModels: umd.checked }); });
        body.appendChild(el('p', 'note', 'For model services with an OpenAI-compatible API at public addresses, such as ' +
            'OpenAI or OpenRouter, each with the user\'s own key; not for models on this machine, which run from the ' +
            'Models page. Users add them from the model menu at the top of the page.'));

        /* the code sandbox (Rampart Studio, Linux) */
        if (adminData.sandbox) {
            var sb = adminData.sandbox, st = sb.status || {};
            var saveSb = function (k, v) { var o = {}; o[k] = v; admin({ sandbox: o }); };
            body.appendChild(el('h3', '', 'Code sandbox'));
            body.appendChild(el('p', 'note', st.ok
                ? 'Lets the model write and run code (bash, Python, C, rampart and the other programs installed ' +
                  'here) in a sandbox of its own per chat: it sees only its own files and the system\'s programs, ' +
                  'has no network (unless internet access is set to ask, below), and has time, memory and disk limits. Users switch it on with Code under the ' +
                  'message box.' + (st.limits === 'process' ? ' Memory and process limits apply per process only ' +
                  'here: run loginctl enable-linger for the account Rampart Studio runs as, for limits on the ' +
                  'whole sandbox.' : '') + (st.platform === 'macos' ? ' On this Mac it is macOS\'s own sandbox ' +
                  '(no root, no system change): programs may not open ports (a server uses one of the listening ' +
                  'sockets it is given, on 127.0.0.1), and LMDB does not work inside it.' : '')
                : 'Not available here: ' + (st.why || 'unknown') + '.'));
            if (st.ok) {
                var sh = sb.shared || { paths: [], notes: [] };
                body.appendChild(el('p', 'note', 'Shared with every sandbox from this server (SANDBOX_PATHS in ' +
                    'studio.conf): ' + (sh.paths.length ? sh.paths.map(function (x) {
                        return x.path + (x.rw ? ' (read-write)' : ''); }).join(', ') : 'nothing beyond the system\'s ' +
                    'programs and rampart') + (sh.notes.length ? '. Not shared: ' + sh.notes.join('; ') : '') + '.'));
                var sbOn = field(body, 'Offer the code tools', check(sb.enabled));
                sbOn.addEventListener('change', function () { saveSb('enabled', sbOn.checked); });
                var sbUsers = field(body, 'For', select([['admins', 'Administrators'], ['all', 'All users']], sb.users));
                sbUsers.addEventListener('change', function () { saveSb('users', sbUsers.value); });
                var sbAsk = field(body, 'Before each command', select(
                    [['ask', 'Ask the user'], ['never', 'Run it without asking']], sb.approval));
                sbAsk.addEventListener('change', function () { saveSb('approval', sbAsk.value); });
                var sbNet = field(body, 'Internet access', select(
                    [['off', 'None'], ['ask', 'Ask the user, per chat and host']], sb.net || 'off'));
                sbNet.addEventListener('change', function () { saveSb('net', sbNet.value); });
                body.appendChild(el('p', 'note', 'With "Ask the user", the model asks for the hosts it needs, and ' +
                    'the user allows those hosts, or all hosts, for that chat. It goes through a proxy outside the ' +
                    'sandbox, which never reaches private or local network addresses (this server, the LAN). ' +
                    'Turning it off stops access at once, also in running sandboxes.'));
                [['timeout', 'Time per command (seconds)'], ['memory', 'Memory per command (MB)'],
                 ['disk', 'Disk per chat (MB)'], ['expire', 'Remove a chat\'s sandbox after it is unused for (days)'],
                 ['bgMax', 'Longest a background process may run (seconds)'],
                 ['bgCount', 'Background processes at once per chat (0: none)'],
                 ['rounds', 'Tool calls per message with Code on']
                ].forEach(function (x) {
                    var inp = field(body, x[1], textInput(String(sb[x[0]]), ''));
                    inp.addEventListener('change', function () {
                        if (+inp.value > 0 || (x[0] === 'bgCount' && inp.value !== '' && +inp.value === 0)) saveSb(x[0], +inp.value);
                    });
                });
            }
        }

        body.appendChild(el('h3', '', 'MCP servers'));
        adminData.servers.forEach(function (s) {
            var row = el('div', 'server');
            var top = el('div', 'server-top');
            top.appendChild(el('strong', '', s.name));
            top.appendChild(el('small', '', (s.enabled ? '' : 'disabled · ') + (SERVER_FOR[s.users] || '') + ' · ' +
                (s.transport === 'http' ? s.url : [s.command].concat(s.args || []).join(' '))));
            top.appendChild(el('span', 'spacer'));
            top.appendChild(button('Test', '', function () {
                adminNotes[s.id] = 'Connecting…';
                sendCmd({ cmd: 'mcp_test', server: s.id });
                openSettings('admin');
            }, 'Connect and list its tools'));
            top.appendChild(button('Edit', '', function () { serverForm(s, 'admin'); }));
            top.appendChild(button('Remove', 'ghost', function () {
                if (confirm('Remove ' + s.name + '?'))
                    admin({ mcpServers: adminData.servers.filter(function (x) { return x !== s; }) });
            }));
            row.appendChild(top);
            if (adminNotes[s.id]) row.appendChild(el('div', 'note', adminNotes[s.id]));
            if (s.tools && s.tools.length) {
                var det = el('details');
                det.appendChild(el('summary', '', s.tools.length + ' tools'));
                s.tools.forEach(function (t) {
                    var l = el('label', 'toolrow');
                    var c = check((s.disabledTools || []).indexOf(t.name) < 0);
                    c.addEventListener('change', function () {
                        s.disabledTools = (s.disabledTools || []).filter(function (n) { return n !== t.name; });
                        if (!c.checked) s.disabledTools.push(t.name);
                        admin({ mcpServers: adminData.servers });
                    });
                    l.appendChild(c);
                    l.appendChild(el('code', '', t.name));
                    l.appendChild(el('span', '', (t.description || '').slice(0, 160)));
                    det.appendChild(l);
                });
                row.appendChild(det);
            }
            body.appendChild(row);
        });
        body.appendChild(button('+ Add server', 'primary', function () { serverForm(null, 'admin'); }));
    }

    function lines(text) {
        return text.split('\n').map(function (l) { return l.trim(); }).filter(Boolean);
    }

    function pairs(text, sep) {
        var out = {};
        lines(text).forEach(function (l) {
            var i = l.indexOf(sep);
            if (i > 0) out[l.slice(0, i).trim()] = l.slice(i + 1).trim();
        });
        return out;
    }

    function unpairs(o, sep) {
        return Object.keys(o || {}).map(function (k) { return k + sep + o[k]; }).join('\n');
    }

    /* who an administrator's server is for */
    var SERVER_FOR = { me: 'Only me', admin: 'Administrators', all: 'All users' };

    /* mode 'admin': a shared server, or one for this administrator only.  mode 'mine': a user's own, HTTP only. */
    function serverForm(server, mode) {
        var own = mode === 'mine';
        var s = server || { transport: 'http', enabled: true, users: 'admin', approval: 'ask' };
        var body = $('settings').querySelector('.dlg-body');
        body.textContent = '';
        body.appendChild(el('h3', '', server ? 'Edit ' + s.name : 'Add an MCP server'));
        var name = field(body, 'Name', textInput(s.name));
        var transport = own ? { value: 'http' } : field(body, 'Connection', select(
            [['http', 'HTTP (a URL)'], ['stdio', 'Local program (stdio)']], s.transport));
        var http = el('div'), stdio = el('div');
        body.appendChild(http);
        var url = field(http, 'URL', textInput(s.url, 'https://example.com/mcp'));
        var headers = field(http, 'Headers, one per line', area(unpairs(s.headers, ': '), 'Authorization: Bearer …'));
        var command, args, env, users, enabled;
        if (!own) {
            body.appendChild(stdio);
            command = field(stdio, 'Command', textInput(s.command, 'full path or a program on the PATH'));
            args = field(stdio, 'Arguments, one per line', area((s.args || []).join('\n')));
            env = field(stdio, 'Environment, NAME=value per line', area(unpairs(s.env, '=')));
            stdio.appendChild(el('p', 'note', 'The program runs on the server, with the server\'s permissions.'));
            var show = function () { http.hidden = transport.value !== 'http'; stdio.hidden = !http.hidden; };
            transport.addEventListener('change', show);
            show();
        }
        var approval = field(body, 'Before running a tool', select([['ask', own ? 'Ask me' : 'Ask the user'],
            ['readonly', 'Ask unless the tool is read-only'], ['never', 'Run without asking']], s.approval));
        if (!own) {
            users = field(body, 'Who may use it', select(
                Object.keys(SERVER_FOR).map(function (k) { return [k, SERVER_FOR[k]]; }), s.users));
            var whose = el('p', 'note', 'Only me: other administrators do not see it or its headers, and cannot use it.');
            var showWhose = function () { whose.hidden = users.value !== 'me'; };
            users.addEventListener('change', showWhose); showWhose();
            body.appendChild(whose);
            enabled = field(body, 'Enabled', check(s.enabled !== false));
        }
        var off = (s.disabledTools || []).slice();
        if (own && s.tools && s.tools.length) {
            var det = el('details');
            det.appendChild(el('summary', '', s.tools.length + ' tools'));
            s.tools.forEach(function (t) {
                var l = el('label', 'toolrow');
                var c = check(off.indexOf(t.name) < 0);
                c.addEventListener('change', function () {
                    off = off.filter(function (n) { return n !== t.name; });
                    if (!c.checked) off.push(t.name);
                });
                l.appendChild(c);
                l.appendChild(el('code', '', t.name));
                l.appendChild(el('span', '', (t.description || '').slice(0, 160)));
                det.appendChild(l);
            });
            body.appendChild(det);
        }

        function leave() {
            if (own) $('settings').close(); else openSettings('admin');
        }
        var bar = el('div', 'bar show');
        bar.appendChild(button('Save and test', 'primary', function () {
            if (!name.value.trim()) return toast('The server needs a name.');
            var type = transport.value;
            if (type === 'http' ? !/^https?:\/\//i.test(url.value.trim()) : !command.value.trim())
                return toast(type === 'http' ? 'Enter an http or https URL.' : 'Enter a command.');
            var entry = { name: name.value.trim(), url: url.value.trim(), headers: pairs(headers.value, ':'),
                          approval: approval.value, disabledTools: off };
            if (own) {
                entry.id = s.id;
                sendCmd({ cmd: 'mcp_add', server: entry });
                return leave();
            }
            var id = s.id || name.value.toLowerCase().replace(/[^a-z0-9_\-]+/g, '-').slice(0, 24);
            if (!server && adminData.servers.some(function (x) { return x.id === id; }))
                return toast('There is already a server with that name.');
            entry.id = id;
            entry.transport = type;
            entry.command = command.value.trim();
            entry.args = lines(args.value);
            entry.env = pairs(env.value, '=');
            entry.users = users.value;
            entry.enabled = enabled.checked;
            adminNotes[id] = 'Connecting…';
            var all = adminData.servers.filter(function (x) { return x.id !== id; }).concat([entry]);
            adminData = null;
            admin({ mcpServers: all }).then(function () { sendCmd({ cmd: 'mcp_test', server: id }); });
            openSettings('admin');
        }));
        bar.appendChild(button('Cancel', 'ghost', leave));
        body.appendChild(bar);
    }

    /* ---------------- start ---------------- */

    /* kept on the server: with this browser's store too, for incognito chats (one list of both) */
    function useStorage(kind) {
        history = kind === 'server' ? StudioHistory.merged(StudioHistory.remote(api), StudioHistory.local(me.user))
                                    : StudioHistory.local(me.user);
        var note = $('storagenote');
        note.textContent = '';
        history.persistent().then(function (ok) {
            note.appendChild(el('span', '', kind === 'server' ? 'Chats are saved on the server.'
                : ok ? 'Chats are saved in this browser.'
                : 'This browser refuses storage; chats last until you leave the page.'));
            var inc = button('Incognito', 'ghost incognito-btn', function () { newChat(true); },
                'A new chat kept only in this browser, never remembered or searched later');
            note.appendChild(inc);
            if (kind === 'server') offerUpload(note);
        });
        if (conv) newChat();
        return (kind === 'browser' ? StudioHistory.importOld(history) : Promise.resolve())
            .then(refreshList);
    }

    /* chats made while storage was in the browser */
    function offerUpload(note) {
        var browser = history.browser, server = history.server;
        StudioHistory.importOld(browser).then(browser.list).then(function (l) {
            l = l.filter(function (m) { return !m.incognito; });      /* those stay here */
            if (!l.length) return;
            var b = button('Move ' + l.length + ' chats from this browser', 'ghost', function () {
                b.disabled = true;
                l.reduce(function (p, m) {
                    return p.then(function () { return browser.load(m.id); })
                            .then(function (c) { return server.save(c); })
                            .then(function () { return browser.remove(m.id); });
                }, Promise.resolve()).then(function () { b.remove(); })
                .catch(function (e) { toast('Move failed: ' + e.message); })
                .then(refreshList);
            });
            note.appendChild(b);
        });
    }

    /* the list of models and which is chosen, as the server has them */
    function useModels(m) {
        models = m.models;
        var changed = prefs.model !== m.model;
        prefs.model = m.model;
        buildModelMenu();
        if (changed || !modelInfo[m.model]) chooseModel(m.model);
        else showModel();
    }

    function buildModelMenu() {
        var menu = $('modelmenu');
        menu.textContent = '';
        var current = models.filter(function (x) { return x.id === prefs.model; })[0];
        $('modelbtn').textContent = (current ? current.label : 'Model') + ' ▾';
        menu.appendChild(el('div', 'menu-title', 'Models'));
        models.forEach(function (x) {
            var row = el('div', 'mcp-row');
            var pick = button('', 'model-pick', function () {
                $('modelmenu').hidden = true;
                if (x.id !== prefs.model) sendCmd({ cmd: 'model_select', model: x.id });
            });
            pick.setAttribute('role', 'menuitemradio');
            pick.setAttribute('aria-checked', x.id === prefs.model);
            pick.appendChild(el('span', 'mcp-name', x.label));
            var note = x.kind === 'own' ? 'yours' : '';
            if (me.admin && x.kind === 'shared') note = x.users === 'all' ? 'all users' : 'administrators only';
            if (me.admin && x.kind === 'config') note = x.id === 'studio' ? 'run by Rampart Studio (Models page)' : 'from studio-models.js';
            if (note) pick.appendChild(el('small', '', note));
            row.appendChild(pick);
            if (x.kind === 'own' || (me.admin && x.kind === 'shared')) {
                row.appendChild(button('✎', 'icon', function () {
                    $('modelmenu').hidden = true;
                    editModel = x.id;
                    sendCmd({ cmd: 'model_mine' });
                }, 'Edit ' + x.label));
                row.appendChild(button('✕', 'icon', function () {
                    if (confirm('Remove ' + x.label + '?')) sendCmd({ cmd: 'model_remove', model: x.id });
                }, 'Remove ' + x.label));
            }
            menu.appendChild(row);
        });
        if (serverSettings.canAddModel)
            menu.appendChild(button('+ Add model', 'wide', function () {
                $('modelmenu').hidden = true;
                modelDialog(null);
            }));
    }

    function modelDialog(model) {
        var d = $('settings');
        d.textContent = '';
        var head = el('div', 'dlg-head');
        head.appendChild(el('span', 'spacer'));
        head.appendChild(button('✕', 'icon', function () { d.close(); }, 'Close'));
        d.appendChild(head);
        var body = el('div', 'dlg-body');
        d.appendChild(body);
        var m = model || { vision: 'auto', reasoning: 'none', users: 'admin' };
        body.appendChild(el('h3', '', model ? 'Edit ' + m.label : 'Add a model'));
        body.appendChild(el('p', 'note', 'Any server with an OpenAI-compatible API.' +
            (me.admin ? '' : ' It must be at a public address.')));
        var label = field(body, 'Name', textInput(m.label));
        var url = field(body, 'URL', textInput(m.url, 'https://api.example.com/v1'));
        var key = field(body, 'API key (sent as a Bearer token)', textInput(m.apiKey));
        key.type = 'password';
        key.autocomplete = 'off';
        var headers = field(body, 'Other headers, one per line', area(unpairs(m.headers, ': '), 'x-api-key: …'));
        var name = field(body, 'Model name', textInput(m.model, 'blank: the server\'s first'));
        if (model && modelNames[model.id] && modelNames[model.id].length) {
            var dl = el('datalist');
            dl.id = 'modelnames';
            modelNames[model.id].forEach(function (n) { dl.appendChild(new Option(n)); });
            body.appendChild(dl);
            name.setAttribute('list', dl.id);
        }
        var vision = field(body, 'Accepts images', select(
            [['auto', 'Ask the server'], ['yes', 'Yes'], ['no', 'No']], m.vision));
        var reasoning = field(body, 'Reasoning controls', select([['none', 'None'],
            ['openai', 'Effort (reasoning_effort)'], ['llama', 'Thinking and effort (llama-server template)']], m.reasoning));
        var system = field(body, 'System prompt', area(m.system, 'blank: the default'));
        var users = me.admin ? field(body, 'Who may use it', select(
            [['admin', 'Administrators'], ['all', 'All users']], m.users)) : null;
        var bar = el('div', 'bar show');
        bar.appendChild(button('Save and test', 'primary', function () {
            if (!label.value.trim()) return toast('The model needs a name.');
            if (!/^https?:\/\//i.test(url.value.trim())) return toast('Enter an http or https URL.');
            sendCmd({ cmd: 'model_add', model: {
                id: m.id, label: label.value.trim(), url: url.value.trim(), apiKey: key.value,
                headers: pairs(headers.value, ':'), model: name.value.trim(), vision: vision.value,
                reasoning: reasoning.value, system: system.value, users: users ? users.value : undefined } });
            d.close();
        }));
        bar.appendChild(button('Cancel', 'ghost', function () { d.close(); }));
        body.appendChild(bar);
        if (!d.open) d.showModal();
    }


    function wire() {
        $('newchat').addEventListener('click', newChat);
        $('search').addEventListener('input', refreshList);
        $('send').addEventListener('click', submit);
        $('stop').addEventListener('click', stop);
        $('input').addEventListener('input', resizeInput);
        $('input').addEventListener('keydown', function (e) {
            if (e.key !== 'Enter' || e.isComposing) return;
            if (e.ctrlKey || e.metaKey) { e.preventDefault(); submit(); }                 /* sends in either box */
            else if (!e.shiftKey && !prefs.bigInput) { e.preventDefault(); submit(); }   /* the larger box: a new line */
        });
        $('expandinput').addEventListener('click', function () {
            prefs.bigInput = !prefs.bigInput;
            savePrefs();
            showInputSize();
            $('input').focus();
        });
        $('modelbtn').addEventListener('click', function () {
            if ($('modelmenu').hidden) sendCmd({ cmd: 'settings' });
            $('modelmenu').hidden = !$('modelmenu').hidden;
        });
        $('effort').addEventListener('change', function () { prefs.effort = this.value; savePrefs(); });
        $('websearch').addEventListener('click', function () {
            prefs.search = !prefs.search;
            savePrefs();
            showToggles();
        });
        $('codebtn').addEventListener('click', function () {
            prefs.code = !prefs.code;
            savePrefs();
            showToggles();
        });
        $('memorybtn').addEventListener('click', function () {
            if (!conv || conv.incognito) return;
            if (conv.memory === false) delete conv.memory; else conv.memory = false;
            showToggles();
            persist(conv);
        });
        $('think').addEventListener('click', function () {
            prefs.think = !prefs.think;
            savePrefs();
            showToggles();
            $('effort').hidden = !prefs.think || $('effort').options.length < 2;
        });
        $('mcpbtn').addEventListener('click', function () {
            if ($('mcpmenu').hidden) {      /* another tab may have changed it */
                sendCmd({ cmd: 'settings' });
                if (!me.admin) sendCmd({ cmd: 'mcp_mine' });
            }
            $('mcpmenu').hidden = !$('mcpmenu').hidden;
        });
        document.addEventListener('click', function (e) {
            var wrap = e.target.closest('.menu-wrap');
            if (!wrap || !wrap.contains($('mcpmenu'))) $('mcpmenu').hidden = true;
            if (!wrap || !wrap.contains($('modelmenu'))) $('modelmenu').hidden = true;
            var c = e.target.closest('.copy-code');
            if (c) copy(c.closest('.code-block').querySelector('code').textContent, c);
        });
        $('opensettings').addEventListener('click', function () { openSettings('chat'); });
        $('togglesidebar').addEventListener('click', function () {
            $('app').classList.toggle(window.innerWidth < 800 ? 'sidebar-open' : 'sidebar-closed');
        });

        $('attach').addEventListener('click', function () { $('file').click(); });
        $('file').addEventListener('change', function () { addFiles(this.files); this.value = ''; });
        $('input').addEventListener('paste', function (e) {
            if (e.clipboardData.files.length) { e.preventDefault(); addFiles(e.clipboardData.files); }
        });
        var depth = 0;
        function hasFiles(e) { return Array.prototype.indexOf.call(e.dataTransfer.types, 'Files') >= 0; }
        window.addEventListener('dragenter', function (e) {
            if (hasFiles(e)) { e.preventDefault(); depth++; $('dropzone').hidden = false; }
        });
        window.addEventListener('dragover', function (e) { if (hasFiles(e)) e.preventDefault(); });
        window.addEventListener('dragleave', function (e) {
            if (hasFiles(e) && --depth <= 0) { depth = 0; $('dropzone').hidden = true; }
        });
        window.addEventListener('drop', function (e) {
            if (!hasFiles(e)) return;
            e.preventDefault();
            depth = 0;
            $('dropzone').hidden = true;
            addFiles(e.dataTransfer.files);
        });

        var scroller = $('scroller');
        watchScroll(scroller, function () { $('tobottom').hidden = !scroller._detached; });
        new ResizeObserver(function () { follow(); }).observe($('thread'));
        $('tobottom').addEventListener('click', function () { follow(true); });
    }

    /* opened from Rampart Studio's Images page with ?image=JOB&index=N: that image, attached */
    /* a chat named in the address (/chat/?conv=ID, as the Memory page links them): opened, and the address cleaned */
    function openFromLink() {
        var id = new URLSearchParams(location.search).get('conv');
        if (!id || !/^[A-Za-z0-9_-]{1,64}$/.test(id)) return;
        window.history.replaceState(null, '', location.pathname);
        refreshList().then(function () { openChat(id); });
    }

    function attachFromImages() {
        var q = new URLSearchParams(location.search), id = q.get('image');
        if (!id || !me.images) return;
        window.history.replaceState(null, '', location.pathname);
        var index = parseInt(q.get('index'), 10) || 0;
        fetch('/apps/ris/status.json?id=' + encodeURIComponent(id), { credentials: 'same-origin' })
            .then(function (r) { return r.json(); })
            .then(function (job) {
                var f = job.files && job.files[index];
                if (!f) throw new Error('that image was not found');
                return fetch('/apps/ris/image.png?f=' + encodeURIComponent(f) + '&j=' + encodeURIComponent(id),
                             { credentials: 'same-origin' }).then(function (r) {
                    if (!r.ok) throw new Error('that image could not be loaded');
                    return r.blob();
                }).then(function (blob) {
                    addFiles([new File([blob], f, { type: blob.type || 'image/png' })]);
                    $('input').focus();
                });
            }).catch(function (e) { toast('Could not attach the image: ' + e.message); });
    }

    api('me.json').then(function (info) {
        me = info;
        $('username').textContent = me.user + (me.admin ? ' (administrator)' : '');
        try {
            var saved = JSON.parse(localStorage.getItem('studio-prefs-' + me.user));
            for (var k in saved) prefs[k] = saved[k];
        } catch (e) {}
        serverSettings.storage = me.storage;
        $('imagesnav').hidden = !me.images;
        $('modelsnav').hidden = !me.models;
        showMemoryLink(!!me.memory);
        if (me.images) {                    /* inside Rampart Studio */
            $('brand').textContent = 'Rampart Studio';
            document.title = 'Chat · Rampart Studio';
        }
        wire();
        showInputSize();
        conv = { id: uid('c'), title: 'New chat', messages: [] };
        useStorage(me.storage);
        newChat();
        openFromLink();
        return connect().then(attachFromImages);
    }).catch(function (e) {
        if (e.message !== 'signed out') toast(e.message);
    });
})();
