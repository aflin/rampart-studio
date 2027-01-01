# The code sandbox

On Linux and macOS; on Windows the code tools stay off.

The chat's model can also write and run code, with tools like a coding agent's: `run_command` (bash),
`read_file` (with line numbers, or a range of lines), `write_file`, `edit_file` (an exact piece of text
replaced), `list_files` (glob patterns) and `search` (regular expressions, with file and line); those that only read
also open rampart's own folder. It can use bash,
Python, the C compiler, rampart and whatever else is installed on the server. Everything runs in a sandbox made
with bubblewrap, one per chat, kept between commands:

- It sees `/usr` (the system's programs and libraries, read-only, but not `/usr/local`), the rampart Rampart
  Studio runs on (read-only, as `/usr/local/rampart` wherever it is installed, with `rampart` and `python3r` in
  `/usr/local/bin`), a few files of `/etc` and the CA certificates, and its own home, `/home/<user>`, which
  starts empty; and Google Chrome's or Firefox's own folder in `/opt`, when they are installed there. Not your `/home`, the rest of `/usr/local` and `/opt`, `/var`, Rampart Studio's own files or the
  GPU. `SANDBOX_PATHS` in `studio.conf` shares more paths, read-only or (`rw:PATH`) read-write.
- It has no network of its own; neither this machine's services nor your LAN can be reached from it. **Internet
  access** (a setting, off by default) can be set to *Ask the user*: the model then asks for the hosts it needs,
  with its reason, and the user answers in the chat with **Allow these hosts**, **Allow access to all hosts** or
  **Deny**, for that chat. Allowed traffic goes through a proxy outside the sandbox (`https_proxy`, which curl,
  pip, git over https, Python and rampart-curl use by themselves; the model is told never to write it into code,
  so downloaded apps connect directly). The proxy never reaches private, loopback or link-local addresses (this
  machine, the LAN, cloud metadata), whatever was allowed; turning the setting off stops access at once, also in
  running sandboxes. Grants are logged in `web_server/data/sandbox/audit.log`. Programs that do not use a proxy
  (ssh, raw sockets) have no network.
- Each command has a time limit and a memory limit, and each chat a disk limit. Memory, CPU and process limits
  for the whole sandbox need the account's systemd user manager (`loginctl enable-linger <account>` keeps it
  running on a server). Without it each program has the memory limit, and what the whole sandbox uses is looked at every
  two seconds: over the limit, it is stopped.
- The model tries the web pages it makes in a browser there: Google Chrome or Chromium (not Ubuntu's, which is a snap), with
  rampart-chromeview, which has Puppeteer's methods. It can look at the pictures it takes, or at any image in its home, with
  `read_file`, when it can see images. Without a browser it is told that there is none.
- It is off until an administrator turns it on in the chat page's Settings, for administrators or for everyone;
  users then switch **Code** on under the message box. By default `run_command` asks the user first (Allow,
  Always in this chat, Deny); the file tools run nothing of the model's, so they do not ask.
- Files a command makes are shown in the chat: images inline, other files as downloads, for that user only. With
  `show_files` the model presents its results: text and code in a viewer (an HTML file can also be previewed
  statically, in an iframe with an origin of its own), and folders as `.zip` and `.tar.gz` downloads (links are
  stored as links, never followed).
- With `bundle_app` it makes a Rampart app it wrote into a single executable file, with Rampart, its modules and the
  app inside, for macOS, Linux, Windows and FreeBSD, whatever this server runs on
  ([Single-File Bundles](https://rampart.dev/docs/rampart-extras.html#single-file-bundles)). Rampart Studio, not the
  sandbox, fetches Rampart for those systems from rampart.dev (the first time; checked against the published
  SHA-256), also when the sandbox has no internet access, and keeps it in `web_server/data/rampart-builds/`, which
  sandboxes see read-only; it may be deleted. Modules that are more than files beside the program (rampart-python,
  the local AI ones) cannot go in a bundle. The chat shows how to start each file beside its download.
- What `show_files` and `bundle_app` offered is listed again under the answer (Downloads), and a file's name in a later
  answer is its download link.
- With Code on, a message may take up to 60 tool calls (an administrator setting; 12 otherwise). At the limit
  the model says what is done and what is left, and the user can tell it to continue.
- Files attached with Code on are also put in the sandbox, in `~/uploads/` (as the original file; the model is
  told the path, and is shown only the start of a long one).
- Background processes (`start_process`, `process_output`, `list_processes`, `stop_process`, `extend_process`),
  such as a server to test against: the model asks for a duration, capped by an administrator setting (30
  minutes by default; 3 at once per chat). Later commands run beside them in the same sandbox and reach them on
  `localhost`. The chat page shows what is running, with the time left and a Stop button. They stop when their
  time is up, when the chat is deleted, or when the chat's page is closed or reloaded (the sandbox is held by
  the page's connection).
- A chat's sandbox is removed with the chat, and after it has been unused for 30 days (a setting). Every command
  is logged in `web_server/data/sandbox/audit.log`.

bubblewrap has to be able to make sandboxes. Most Linux systems allow it; Ubuntu 24.04 and later block it until
Ubuntu's AppArmor profile for it is installed, which needs root once. `./setup.sh` explains and offers to do it
(`--sandbox yes`), and `./setup.sh --sandbox remove` undoes it.

## On a Mac

The sandbox is macOS's own (Seatbelt, `sandbox-exec`), run as Rampart Studio's account, with no
root and no change to the system; it needs Apple's command line tools (`xcode-select --install`). macOS has no
namespaces, so it differs from Linux:

- The home is the chat's real folder (`web_server/data/sandbox/<user>/<chat>/home`), and paths are the real
  ones. It may read the system (`/usr`, `/System`, `/Library`, `/Applications`, Xcode), rampart's folder, its
  home and a private temporary folder, and `SANDBOX_PATHS`; not `/Users`, `/Volumes`, `/usr/local`, `/opt`
  (Homebrew) or the shared temporary folders. It may write only its home and temporary folder. Xcode's real
  `clang`, `python3`, `git` and `make` come first in `PATH` (not `/usr/bin`'s stand-ins, which write outside).
- It may signal and see only its own processes; setuid programs (`sudo`, `ps`) do not run.
- No network, and programs may not open ports: macOS's sandbox cannot keep a listening socket on loopback (it
  would also take connections from the LAN). Instead the supervisor binds four free ports on `127.0.0.1` before
  it enters the sandbox and passes them in as open sockets (file descriptors 3 and up; `LISTEN_FDS`,
  `LISTEN_PORTS`); a server uses one of those, and commands may connect to those ports only (and to unix sockets
  in its home). rampart-server takes one with `bind: "fd:3"`, rampart's standard `web_server/` layout with
  `bindFd: 3, port: false, daemon: false` in `web_server_conf.js`, Python with `socket.socket(fileno=3)`.
  Ready-made servers that can only open a port of their own (a database server, say) cannot listen here.
- rampart-sql works: each sandbox has its own lock server, on a unix socket in its temporary folder
  (`TEXIS_LOCK_SERVER`). No LMDB (it needs System V semaphores, which cannot be limited to the sandbox).
- With Internet access on, the supervisor starts the proxy outside the sandbox, on one more port on `127.0.0.1`,
  the only other one the sandbox may connect to.
- Limits: file size, open files and processes (`setrlimit`); memory is watched and the sandbox stopped over it.
  Its processes are found, to measure and to stop, by asking macOS what their sandbox may read
  (`sandbox_check`), so even one that detaches and clears its environment is stopped with the rest.

[Back to the README](../README.md)
