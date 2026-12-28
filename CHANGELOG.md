# Changelog

## 0.1.6 (draft)

### New: memory in Chat

The assistant can remember things about you between chats, and search your earlier conversations. Everything
is off until you turn it on (Settings, Chat, Memory), and an administrator can turn it off for the whole server
(Settings, Administration, "Offer memory to users"; on by default).

- **Memory.** Tell the assistant "remember that …" and it saves it. Your saved preferences and instructions are
  given to it at the start of every chat; it searches the rest (facts about you, your setup and projects) when a
  question may depend on them.
- **Save memories automatically.** The assistant also keeps what seems worth keeping without being asked, as you chat.
- **Read my chats afterwards** (only if the administrator allows it; off by default). Each chat is read once more
  after it has been quiet for a few minutes, for lasting facts the assistant missed and a short summary (one or two
  more requests to your model per chat, which cost money with a paid online service). Health, money and other private
  matters are left out.
- **Search my past conversations.** Your chats kept on the server are indexed, so the assistant can find what
  was said in them. Turning it on indexes the chats you already have, in the background.
- **The Memory page** (in the bar next to Chat, Images and Models when memory is on): your saved memories,
  paged, to search (with kind and source filters), add, edit, pin (always given to the assistant) and forget,
  each with where it came from (the chat it was saved in, linked) and its earlier versions; and your past
  conversations, to search, each result linked to its chat. Settings keep "Forget all memories" and
  "Forget everything".
- **Memory button** under the message box: turn memory off for one chat. That chat neither uses what is
  remembered nor adds to it.
- **Incognito** (next to "Chats are saved on the server."): a chat kept only in this browser, never
  remembered or searched later, marked in the list, with its own delete button. The list shows the chats on
  the server and in this browser together.
- **No silent duplicates or contradictions:** before a memory is saved, related saved ones are shown (to the
  model, the background reader, or you on the Memory page), to decide whether the new one replaces one (kept in
  its history), is a separate fact, or is known already; only exactly the same text is refused by itself, so a
  "never" where an old memory says "always" is not mistaken for a duplicate.
- **Memory titles and an index:** each memory has a short title ("Daughter Emma", "Beehive app") written with it by
  the model, the background reader or you; titles are searched, shown on the Memory page, and listed at the start of
  every chat as an index of what else is saved, so the model knows what to search for.
- **Times on messages**: when each message was sent.
- **A larger message box**: the small chevron above the message box makes it taller; there Enter adds a new
  line and Send (or Ctrl/Cmd+Enter) sends. The chevron switches back; the choice is remembered. Ctrl/Cmd+Enter
  also sends from the usual box.
- **Memory for other apps**: `/apps/mcp/memory` is an MCP server with the same tools, for Claude Code,
  Claude Desktop and other agents. Each app gets its own token (Settings, Memory, "Connect another app"),
  shown once with a ready `claude mcp add` command, and revocable there.
- Memory is stored with Rampart's own search engine (Texis), one set of tables per user, keyword search with
  no embedding model needed. Small tables are searched whole; a fulltext index is added when a user's table
  passes 2,000 rows. Measured on LongMemEval: about as good as the best setups tested with the same model
  (78.7% on the S set, 71.3% on the 10x larger M set), and keyword search was as good as hybrid vector search.

### GPU sharing

- On a GPU without room for both models (one card of 24 GB or less, or a Mac with 32 GB or less), the chat
  model and the image model take turns: an image stops the chat model and loads the image model; the chat
  model comes back when the chat needs it. The chat's image tool and enhanced captions (written by the chat
  model; pup is not used then) work across the switch. Automatic by default; the Models page sets it
  (Automatic, Take turns, Keep both loaded) and the size limits.

### Models page

- **MoMoE:** a model downloaded from the MoMoE tab shows its progress in its row, and starts with MoMoE
  chosen as its engine. A model MoMoE always drafts with a draft layer of its own (Swift's MTP layer) says so
  in the start dialog ("Drafting: always on") and on the running model's line ("mtp drafting").
- **MoMoE 0.1.7** works, with its "several requests at once" (`--parallel`) also for models on a Mac and the DGX Spark. The
  running model's line shows how many chats MoMoE really answers at once, with a note when that is fewer than set.
- **Start settings are remembered** per model, with "Reset to defaults".
- **Both GPUs** can be chosen for a chat model on a machine with more than one: llama.cpp splits the model's
  layers across them, and MoMoE gets `--gpus` and offers its two-card options (`--helper-tier`, `--replicas`).
- Memory and sizes are shown in GiB and MiB, as `free`, `nvidia-smi` and `ls -lh` count them (a 12 GB card
  shows 12.0 GiB, not 12.9 GB).
- **Mac:** memory use counts the model files Metal keeps in memory (MoMoE and llama.cpp looked far smaller
  than they were), with a warning when the system is swapping.
- Clicks are no longer lost when the page refreshes under the mouse (e.g. "Update MoMoE" seemed to do nothing).

### MCP servers

- An administrator can add an MCP server for **Only me**: with everything a shared one can do (also a local program or
  an address on your network), but not seen or used by anyone else, other administrators included.

### Install

- **`./upgrade.sh`** upgrades Rampart Studio, the Rampart in its folder and MoMoE with one command, keeping your
  settings and data, and restarts Rampart Studio if it was running. It shows what the new
  version brings before it asks (`--check` only shows that). A Rampart elsewhere
  on the machine is never changed: when it is too old, the script offers to install one for Rampart Studio alone.
  Coming from 0.1.5 or older, run the installer again on your folder
  (`curl -fsSL https://rampart.dev/install-studio.sh | sh`): it does the same.
- The prompt enhancer (pup) is downloaded only if you choose it in setup; otherwise a **Download pup** button
  on the Models page fetches it later. Disk sizes in the README and installer updated.

### Fixed

- **FLUX Klein on Windows**: setup did not download the image model and its decoder (6.2 GB). Run `./setup.sh` again to get them.
- **MoMoE on Windows**: installing it stopped with an error, updating it did not work, the Models page said "failed" while a
  model was loading, and its setup could move the model files of another MoMoE on the machine into Studio's.
- Chat: a table whose links had a "|" in their text (common in video and page titles) lost its last columns.
- Opening Chat from the Images page with an image to attach failed.
- "Users may add their own models" now says it is for online API services, not models on this machine.

### Requirements

- **Rampart 0.8.1 or newer.** With older versions a rampart-sql helper process kept the browser's connections
  open, so the chat page could stop getting answers after memory (or the Rampart docs tool) was used. Upgrade
  0.8.x with `rampart --upgrade`; older ones with the install script, or let the upgrade install one for Rampart Studio alone.
