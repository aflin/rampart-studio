# Chat

The chat's models are all defined in the web pages. The **Models** page runs one on this machine ([Chat models
and the Models page](models.md)). Administrators add outside servers with **+ Add model** in the chat's settings
(Administration), and edit and delete them there: a llama-server address such as `http://host:8080` (run it with
`--jinja` for tools) or any OpenAI-compatible server's `/v1` URL, with an API key if it wants one (kept on the
server, never sent to the page), for administrators only or for everyone; they may also let users add their own.
Image support and context size are read from the server. (An earlier install's `CHAT_URL`/`CHAT_KEY` in
`studio.conf` is moved there, once, by `./studio.sh start`, as "Outside server (host:port)".)

- **Image tools**: whenever the chat's model can call tools, it is offered `create_image` and `edit_image`, run
  on the image engine with the loaded model, as the signed-in user. An edit changes the most recent image in the
  conversation: one attached, or one the tools made (a model that cannot see images can still edit an attached
  one).
- **MCP servers**, from the MCP menu under the message box: administrators add shared ones (streamable HTTP, or
  a program run on this machine) for administrators or for everyone, or one for themselves only (**Only me**:
  not even other administrators see it), each asking before every tool call, before calls not marked read-only,
  or never. A setting lets users add their own (HTTP only, at public addresses).
- **Web search**: DuckDuckGo, then Exa, Brave, Firecrawl and Wikipedia, the first with results; administrators
  can turn it off. Search and page fetches block the server thread they run on.
- **Rampart's documentation**: a `rampart_docs` tool reads the documentation of the rampart the server runs on
  (`web_server/ide/docs/source/`, starting with `overview.md`, written for coding assistants): the overview, a
  file's sections, one section, a range of lines, or a search. The model is told that Rampart is not Node.js,
  and to read the documentation before answering about Rampart or writing Rampart code. It works with or without
  the code sandbox, for every user; administrators can turn it off. (Inside the sandbox the same files are also
  in `/usr/local/rampart/web_server/ide/docs/source/`.)
- **Conversations** are kept in each user's browser, or on the server (an administrator setting).
- Attached documents (PDF, Word, ...) are read with `rampart-totext`; scanned pages are not OCRed.
- The chat page loads markdown-it, DOMPurify, KaTeX, Prism and Mermaid from public CDNs.

- **Code**: the model can write and run code in a sandbox of its own: [The code sandbox](sandbox.md).
- **Memory**: what the assistant remembers between chats: [Memory](memory.md).

A table whose links hold a "|" is shown as the model meant it. The small chevron above the message box makes it larger:
there Enter adds a line, and Send or Ctrl+Enter sends.

[Back to the README](../README.md)
