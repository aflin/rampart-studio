/* The LLM backends the chat can use.  Edit this file to point at your own.

   Fields per entry:
     label      – name shown in the model picker
     engine     – "llamaCpp", "ollama" or "openai" (any OpenAI-compatible server)
     server     – host of the LLM server (llamaCpp / ollama; default 127.0.0.1)
     port       – its port (default 8080 for llamaCpp, 11434 for ollama)
     baseURL    – for "openai": e.g. "http://host:8000/v1"
     apiKey     – for "openai": optional
     model      – model name sent in requests ("" = ask the server)
     sysPrompt  – system message for every conversation (users can add to it)
     params     – default sampling parameters
     vision     – true/false to override detection of image support
     efforts    – reasoning-effort levels the chat template accepts, if any
     thinking   – true if thinking can be switched on and off
     maxRounds  – most tool-calling rounds per question (default 12)

   Tool calling needs a server and chat template that support OpenAI-style
   tools (llama-server --jinja, vLLM, ollama).
*/

var chatPrompt = "You are a helpful assistant. Be clear and well organized. " +
    "Use markdown, with fenced code blocks naming their language, and write " +
    "formulas in LaTeX ($...$ inline, $$...$$ on their own lines). " +
    "When you have tools, use them for facts you are not sure of or that may " +
    "have changed, and cite the pages you relied on with their URLs.";

/* Rampart Studio: the chat's models are defined in the chat's settings (administrators: any
   OpenAI-compatible server, for administrators or for everyone; users their own, if allowed),
   and the Models page runs one with rampart's llama-server.  Fixed models can still be listed
   here, in `models', with the fields above; none are by default. */
module.exports = {
    models: {},
    defaultModel: null,
    chatPrompt: chatPrompt
};
