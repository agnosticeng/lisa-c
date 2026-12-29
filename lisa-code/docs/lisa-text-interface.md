# What lisa-code needs from lisa-text

lisa-code links lisa-text in-process. One process, one model loaded, no HTTP and no JSON. The whole
interface is [`src/lisa.h`](../src/lisa.h): lisa-code builds against a copy of it (implemented by
`src/stub.c`) until lisa-text ships the real one.

## Packaging

- `make lib` in lisa-text produces `build/liblisa-text.a` and `include/lisa.h`. lisa-code links it with
  `make LISA_TEXT=../lisa-text` (plus `-framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO`).
- The library has no `main`, never writes to stdout (the agent owns the terminal), and returns errors
  where it can instead of exiting: at least `lisa_load` (missing model, too little RAM).
- The Metal kernels must be found without a path relative to the working directory, because the agent
  runs in the user's repository. Embed the compiled `.metallib` or the kernel source in the library.
- One calling thread. Every call may block.

## Calls

| Call | Use in lisa-code | Notes for lisa-text |
| --- | --- | --- |
| `lisa_load(cfg)` | once at start | lisa-code always passes `sessions` (default −18: at most the system prompt, the agent and 16 sub-agents, fewer where the memory is short; `--sessions`), and reads the count back with `lisa_sessions()`. `ctx` 0 then means as large as the RAM budget allows (physical RAM − 8 GiB, at most what macOS lets the GPU hold) for that many sessions. `kv` selects the cache format. **Sessions of different sizes would help:** the system-prompt session holds about 1.5k tokens but takes a full-context slot, since every sub-agent forks it. Either a per-session capacity, or a pool of cache pages that sessions draw from (which also makes forks cheap), would free that memory. |
| `lisa_ctx()` | budget checks | Tokens per session. |
| `lisa_info()` | the whole chat format | A `lisa_chat` filled by the model's code: see below. |
| `lisa_session()` / `lisa_free(s)` | the shared system prompt; one session per agent | Sessions are created and freed many times in one run: `lisa_free` must reset the recurrent state, the cache rows and the MTP state. |
| `lisa_fork(s)` | each sub-agent starts from the system-prompt session | Copies the cache rows, the gated delta rule states, the hyper-connection and PLE history, and the MTP state at position `lisa_len(s)`. The prefix is about 1.5k tokens. A copy is fine for now; sharing prefix pages can come later. |
| `lisa_len(s)` | context accounting | |
| `lisa_tokenize(text, len, special, out, cap)` | every append | **`special = 0` must not match control tokens.** Today `tokenize` matches `<|im_end|>` and the rest anywhere in the text, so a file or command output that contains one would end the tool message early (prompt injection). Template text uses `special = 1`. |
| `lisa_piece(tok, buf, cap)` | streaming and tool-call parsing | Returns the raw bytes. The caller joins pieces, so a UTF-8 character split across tokens is fine. Replaces `detok`, which prints. |
| `lisa_eog(tok)` | end of a turn | True for `<|im_end|>` and `<|endoftext|>`. |
| `lisa_append(s, tok, n)` | the user message, tool results, the assistant header | **Incremental prefill at any position, without picking a token:** keep the last row's logits, and let the next `lisa_decode` sample from them with its sampler. Today the prefill picks greedily on the GPU, which would ignore the sampler. The agent appends to a live session after every turn (a tool result is a few to several thousand tokens), never re-sends the history. The chunking and matrix-unit path of the prompt prefill apply here, and so does the MTP catch-up pass over the new rows. Returns -1 when the context is full. |
| `lisa_decode(n, sess, smp, out, nout)` | the generation loop | One step for n sessions at once: one row per session with n > 1 (sub-agents in parallel), MTP drafts + verify with n = 1. Each session gains 1 to `LISA_STEP` tokens, which are also appended to it. **A step never goes past a turn-ending token:** accepted drafts after `<|im_end|>` are dropped and their state rolled back (`q4_restore`), because the agent appends the next message right after it. |

The agent stops a turn only on a turn-ending token, so the engine needs no stop strings. Tool calls
(`<tool_call>` ... `</tool_call>`) are parsed from the finished turn. Sessions only grow: there is no
truncate or rollback in the interface.

## The chat format comes from lisa-text

lisa-code knows no model. Everything model-specific comes from `lisa_info()`, a `lisa_chat` that
each model in lisa-text fills (in `src/models/qwen4` and `src/models/lfm3`, from each one's chat template). It is
data, not code: no Jinja on either side.

| Field | Qwen 4 (LFM3 where it differs) |
| --- | --- |
| `name`, `ctx_max` | display name, longest context |
| `start` | `""` (no BOS text); LFM3: `<\|startoftext\|>` |
| `open[role]`, `close[role]` for system, user, assistant, tool | `<|im_start|>user\n` ... `<|im_end|>\n`; the assistant close is `\n` (after the `<|im_end|>` token the model wrote); the tool close is `\n<|im_end|>\n` |
| `think_open`, `think_close` | `<think>`, `</think>` |
| `efforts` (default first), `effort` | `high`, `xhigh`, `low`, `off`; `Reasoning effort is set to %s.`; LFM3: `on`, `off`; no line |
| `image_open`, `image_close` | `<|vision_start|>`, `<|vision_end|>`, around an image's tokens (`lisa_image`); NULL for a model that reads no images |
| `tools_intro`, `tools_outro`, `tools_spaced` | the text around the `<tools>` block in the template; schemas with `json.dumps` spacing |
| `tools_bare` | 0; LFM3: 1, a schema is the function alone, without `{"type": "function", ...}` around it |
| `tool_style`, `tool_open`, `tool_close` | `LISA_TOOLS_XML`, `<tool_call>`, `</tool_call>` |
| `tool_between` | NULL: nothing between two calls of one turn; LFM3: an empty line |
| `sampler` | the model's recommended sampling |

lisa-code writes a conversation as: `start`, then `open[system]`, the effort line, `tools_intro`,
the schemas, `tools_outro`, `close[system]`, then its own instructions as a second system message,
then the messages. A model without an `effort` line (LFM3) has one system message instead: lisa-code's
instructions, then `tools_intro`, the schemas and `tools_outro`. A reply opens with `open[assistant]` and `think_open` (plus `think_close` when the
effort is `off`).

The one part that is not plain text is the tool-call syntax, so `tool_style` names it and lisa-code
has one parser per style. `LISA_TOOLS_XML` is Qwen 4's and LFM3's. A model with another syntax (JSON in
`<tool_call>`, for example) gets a new value and a parser of about 40 lines in lisa-code. A model
that reuses a known syntax needs nothing in lisa-code. `src/stub.c` shows the Qwen 4 values.

## Sampling

`lisa_sampler` has temperature, top-k, top-p, min-p and a seed. Temperature 0 means greedy, the lisa-code
default. A sampled session keeps its MTP drafts: the token at each position is drawn by inverse CDF from a
uniform hashed from the seed and the position, so it is a function of the distribution alone, and a draft is
kept when it equals that token (on average with the draft's probability, as speculative sampling would). The
same seed gives the same text whatever the batching or the draft depth. `lisa_sample` sets a session's
sampler; `lisa_min_len` keeps a turn open (min_tokens, ignore_eos). `lisa_exact` hands the picks to the caller
(constraints, logprobs, penalties): a token a step with `lisa_pick`, or with drafts when `lisa_choose` gives the
engine a function that picks what follows each token inside the step.

## Long contexts

An agent session grows with every file read and every command output. Small tasks stay under 32k
tokens. A long session reaches 100k to 250k. What matters most:

1. Contexts beyond 2048 tokens (QSA sparse attention), with a compact KV format by default (q8).
2. Fast incremental prefill of 1k to 10k tokens at deep positions: tool results come in after every
   step, so prefill speed at depth sets the agent's latency as much as decode speed does.
3. Decode speed at depth for one session (MTP).

When a session is full, lisa-code compacts it by itself: it starts a new session from a summary.
The engine needs nothing for that.

## Order of work

1. **Main agent:** a library build, `lisa_load`, `lisa_info` for Qwen 4, `lisa_session`, `lisa_free`, `lisa_tokenize` with
   `special`, `lisa_piece`, `lisa_eog`, incremental `lisa_append`, and `lisa_decode` with n = 1
   (greedy, MTP). Contexts of at least 32k.
2. **Sub-agents:** `lisa_fork` and `lisa_decode` with n > 1 over sessions at different lengths.
3. Sampling, contexts up to 256k, then an append for one session that overlaps decode steps of the
   others (now a sub-agent's tool result waits for the decode loop to pause).
