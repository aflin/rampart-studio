# Memory

The assistant can remember things about each user between chats. Each user turns it on in the chat's settings
(Memory); an administrator can turn it off for everyone (Administration, "Offer memory to users", on by
default).

- **Memory**: the user's saved preferences and instructions (and pinned memories) go into every chat, with the
  titles of everything else saved (so the model knows what there is to search for), and the model gets one
  `memory_search` tool over everything saved (and, if turned on, the user's past chats) and tools to save,
  change and forget memories. It saves when asked ("remember that …"). A new memory like saved ones is shown
  beside them first: it replaces one, is kept as well, or is not needed.
- **Save memories automatically**: the model also saves what seems worth keeping as the user chats.
- **Read my chats afterwards**: each chat is read once more after it has been quiet for five minutes
  (`RIS_MEMORY_IDLE` seconds, in the server's environment) for lasting facts the model missed and, with past
  chats searchable, a summary. Off by default, and offered only when an administrator allows it (Settings,
  Administration, "Let users have their chats read afterwards"). It takes one or two more requests to the user's
  model per chat; what it finds about health, money and other private matters is left out. Done by
  `memory-job.js learn`, which ends itself when there is nothing to read. Memories are dated by when it was
  said, so a chat read late never undoes a later correction; a chat deleted while it is read leaves nothing.
- **Search my past conversations**: the user's chats kept on the server are indexed (those there already, in the
  background), so the model can find what was said in them.
- **The Memory page** (`/memory/`, in the bar when memory is on): the saved memories, paged, to search (with
  kind and source filters), add, edit, pin and forget, each with where it came from (a chat, linked; an app;
  added there) and its earlier versions; and the past conversations, to search, each result linked to its chat.
  The chat's Settings keep the switches, the counts, "Forget everything" and "Connect another app". The
  **Memory** button under the message box turns memory off for one chat (it neither uses nor feeds it); an
  **Incognito** chat (next to "Chats are saved on the server.") is kept only in the browser and never
  remembered. The conversation list shows the chats on the server and in the browser together.
- **Storage**: `web_server/data/memory/`, a Texis database with each user's own tables (saved memories, past
  chats, summaries). Search is by keyword (`LIKEP`); no embedding model is needed (keyword search did as well as
  hybrid vector search on the LongMemEval benchmark). A table has no fulltext index until it passes 2,000 rows,
  and is read whole until then; words of any language, URLs, paths and email addresses are found however they
  are written.
- **Other apps** (MCP): `/apps/mcp/memory` serves the same tools (and `memory_profile`) to other apps that speak
  the Model Context Protocol over HTTP, such as Claude Code. Each user makes a token for each app in Settings
  (Memory, "Connect another app"), shown once and revocable there; requests carry it as `Authorization: Bearer
  rsm_...` (it stops working when the account is deleted), and memories saved that way are marked with the app's
  name:

      claude mcp add --transport http studio-memory https://studio.example/apps/mcp/memory \
          --header "Authorization: Bearer rsm_..."

Up to 40 saved memories are shown to the model that reads a chat afterwards; `RIS_MEMORY_KNOWN`, in the server's
environment, changes that.

[Back to the README](../README.md)
