/* Accounts for Rampart Studio (see the rampart-auth documentation for all the settings).
   Level 0 is an administrator, 50 an ordinary user.  Create accounts with
   ./studio.sh adduser NAME [--admin], or under Settings -> Users once signed in as an
   administrator. */

var login = "/apps/auth/login?returnTo=$origin";

/* the sign-in and user pages (rampart's auth app) in Rampart Studio's look, with its top bar: the
   theme, the switch back to Images and Chat, and, once signed in, who and Sign out (filled in by
   the script at the end, from /apps/ris/me.json; it answers only a signed-in user) */
var beginHtml = '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
    + '<meta name="viewport" content="width=device-width, initial-scale=1">'
    + '<title>$title · Rampart Studio</title>'
    + '<link rel="stylesheet" href="/css/auth.css">'
    + '<script src="/js/studio-theme.js"></script>'
    + '</head><body>'
    + '<header class="studio-bar">'
    +   '<a class="brand" href="/" style="color: inherit; text-decoration: none">Rampart Studio</a>'
    +   '<nav class="apps" aria-label="Rampart Studio"><a href="/chat/">Chat</a><a href="/studio/">Images</a>'
    +     '<a href="/models/" id="studio-models" hidden>Models</a></nav>'
    +   '<span class="grow"></span>'
    +   '<span class="who" id="studio-who"></span>'
    +   '<a class="bar-btn" id="studio-users" href="/apps/auth/admin/" hidden>Users</a>'
    +   '<a class="bar-btn" id="studio-signout" href="/apps/auth/logout" hidden>Sign out</a>'
    +   '<button class="theme-toggle" type="button"></button>'
    + '</header>';

var endHtml = '<script>'
    + 'fetch("/apps/ris/me.json", {credentials: "same-origin"})'
    + '.then(function (r) { return r.ok ? r.json() : null; })'
    + '.then(function (me) {'
    +   'if (!me || !me.user) return;'
    +   'document.getElementById("studio-who").textContent = me.user + (me.admin ? " (administrator)" : "");'
    +   'document.getElementById("studio-signout").hidden = false;'
    +   'if (me.admin) { document.getElementById("studio-users").hidden = false;'
    +     'document.getElementById("studio-models").hidden = false; }'
    + '}).catch(function () {});'
    + '</script></body></html>';

module.exports = {
    cookieName: "rp_studio_session",

    beginHtml: beginHtml,
    endHtml: endHtml,

    csrf: true,
    allowRegistration: false,
    minPasswordLength: 8,

    sessionExpiry: 7 * 86400,
    sessionRefresh: 300,

    /* the session cookie travels over https only, when Studio serves https (studio.conf: HTTPS);
       over plain http it has to be allowed to, and so do passwords: use that on this machine only */
    cookieFlags: { secure: !!process.env.RIS_HTTPS },

    /* the pages hold no data, so only the APIs and the chat's websocket are protected; the
       pages send you to the sign-in form when those refuse */
    protectedPaths: {
        "/apps/auth/admin": { level: 0,  redirect: login },
        "/apps/ris/":       { level: 50 },
        "/apps/chat/":      { level: 50 },
        "/apps/memory/":    { level: 50 },
        "/apps/models/":    { level: 0 },
        "/wsapps/":         { level: 50 }
    }
};
