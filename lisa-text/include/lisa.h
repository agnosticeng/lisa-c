// lisa.h: the lisa-text engine as a library (build/liblisa-text.a): one model, sessions, prefill and decode.
// Used by lisa-code, whose docs/lisa-text-interface.md explains each call; lisa-code's stub engine implements it too.
// On iOS (LisaText.xcframework), the model is a path to a .gguf file. iOS refuses the GPU to an app in the background: make
// no call there that runs the model, and let the one under way return before the app leaves the foreground (give long
// prompts to lisa_append in pieces, so that none lasts). A GPU error makes the call return -1 and every later one fail,
// where elsewhere it ends the process: the app must then be started again.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *model; // GGUF path or Hugging Face cache id "org/name:QUANT"; NULL: LISA_DEFAULT_MODEL
    int ctx;           // tokens per session, reserved at load; 0: the model's choice, 131072 for Qwen 4, 32768 for LFM3 (fewer if the RAM budget allows less)
    int sessions;      // live sessions; 0: one; below 0: at most that many (-8: 8), fewer, but two, and then a shorter context
                       // than ctx where the memory holds less (lisa_sessions, lisa_ctx)
    int mtp;           // MTP drafts per verify (Qwen 4), 1 to 3 (fewer when many sessions decode together); 0: auto (none where the memory
                       // is short); -1: no MTP, whose weights are then not loaded
    const char *draft; // a DFlash2 draft (a .safetensors path, its directory or a Hugging Face cache id, such as
                       // incoai/Qwen4-35B-A3B-DFlash2) in place of MTP, whose weights are then not loaded: up to 8
                       // sessions decoded together gain up to 16 tokens a step each (more decode without drafts);
                       // NULL: none
    int vision;        // 1: the model reads images (lisa_image), with the mmproj*.gguf beside it; 0: none, and no memory for them
} lisa_config;

typedef struct {
    float temperature; // 0: greedy (top_k, top_p, min_p ignored)
    int top_k;         // 0: off
    float top_p;       // 1: off
    float min_p;       // 0: off
    uint64_t seed;
} lisa_sampler;

// How the model wants its conversation written, so that the client needs no model-specific knowledge. Every string is
// template text (tokenized with special = 1). lisa-text fills one per model from the model's chat template.
enum { LISA_SYSTEM, LISA_USER, LISA_ASSISTANT, LISA_TOOL };
enum { LISA_TOOLS_XML = 1 }; // tool-call syntax: <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...
                             // </function>\n</tool_call> (Qwen 4, LFM3). Other syntaxes get a value when a model needs one.
typedef struct {
    const char *name;            // model name, for display
    int ctx_max;                 // the model's longest context
    const char *start;           // text at the start of every session ("" for none)
    const char *open[4];         // opens a message of each role, e.g. "<|im_start|>user\n"
    const char *close[4];        // closes it, e.g. "<|im_end|>\n"; for the assistant, what follows the turn-ending token
    const char *think_open;      // after open[LISA_ASSISTANT] to start the reasoning; NULL: no reasoning
    const char *think_close;     // ends the reasoning; added right after think_open when the effort is "off"
    const char *const *efforts;  // reasoning efforts, NULL-terminated, the default first; NULL: none
    const char *effort;          // printf format (%s: the effort) at the start of the first system message; NULL: none
    const char *tools_intro;     // in the first system message, before the tool schemas (its leading line breaks only after other text)
    const char *tools_outro;     // after them
    int tools_spaced;            // schemas written with ", " and ": " separators (Python json.dumps)
    int tool_style;              // LISA_TOOLS_*
    const char *tool_open;       // marks a tool call in the reply, e.g. "<tool_call>"
    const char *tool_close;      // e.g. "</tool_call>"
    lisa_sampler sampler;        // the model's recommended sampling
    const char *image_open;      // before an image's tokens (lisa_image); NULL: the model reads no images
    const char *image_close;     // after them
    int tools_bare;              // a schema is the function alone, without {"type": "function", "function": ...} around it
    const char *tool_between;    // between two calls of one turn; NULL: nothing
} lisa_chat; // grows at its end only: programs built for an older engine read it

const lisa_chat *lisa_info(void); // after lisa_load

// The turn format as text, for programs that render and read turns themselves (after lisa_load).
enum { LISA_MAXARGS = 16 };
typedef struct {
    char *name;                                   // function name
    int n;                                        // arguments
    char *key[LISA_MAXARGS], *val[LISA_MAXARGS];  // argument names and values (raw text)
    int start, end;                               // byte range of the call's markup in the parsed text
} lisa_call;
const char *lisa_visible(const char *t); // the text after the reasoning; t when it holds no reasoning close
// The complete tool calls of t, at most max, parsed in place: names, keys and values become NUL-terminated strings
// inside t, and the text outside [start, end) of the calls is left as it was.
int lisa_calls(char *t, lisa_call *calls, int max);
// The same, knowing the tools' JSON schemas (the text given to the prompt): a value then ends only before a parameter
// its tool declares, so a value that holds other tools' calls stays whole.
int lisa_calls_for(char *t, lisa_call *calls, int max, const char *schemas);
const char *lisa_reply(int think_off); // the start of an assistant turn, reasoning opened (and closed with think_off)

enum { LISA_STEP = 16 }; // most tokens one session gains in one lisa_decode (accepted drafts + 1)
enum { LISA_PROMPT_ROWS = 2048 }; // most rows of one prompt forward: lisa_append runs longer prompts in pieces (lisa_prompt_rows)

#ifdef __linux__ // the experts of this one fit a card of 16 GB
#define LISA_DEFAULT_MODEL "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS"
#else
#define LISA_DEFAULT_MODEL "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
#endif
int lisa_load(const lisa_config *c); // map the model and allocate sessions; 0 on success. One model at a time.
// The model gone and its memory given back: GPU buffers, mapped files, sessions; then lisa_load may load another (or the
// same). Every session and cached state (lisa_stash) goes with it: free those first. After a failed lisa_load, it lets
// a load be tried again. Not while another call of this interface runs.
void lisa_unload(void);
const char *lisa_error(void);        // message for the last failure
int lisa_ctx(void);                  // tokens per session
int lisa_sessions(void);             // sessions, after lisa_load
int lisa_prompt_rows(void);          // rows of one prompt forward: LISA_PROMPT_ROWS, or fewer where the memory is short
size_t lisa_room(void);              // bytes of its memory budget the load left: what lisa_cache_pages may add

int lisa_session(void);              // new empty session id, -1 if none is free
int lisa_fork(int s);                // new session holding a copy of s (cache and recurrent state), -1 if none is free
void lisa_free(int s);
int lisa_len(int s);                 // tokens in session s

// Session snapshots on disk: session s up to its length (its tokens, recurrent states as int8 codes and caches;
// about 20 MiB plus 12 KiB a token), for lisa_restore in this or a later process with the same model and cache format. Restoring into a
// session replaces its content; its sampler and flags stay. 0 on success, -1 otherwise (lisa_error says why).
int lisa_save(int s, const char *path);
int lisa_restore(int s, const char *path);
int lisa_peek(const char *path, int *tok, int cap); // a snapshot's tokens (up to cap) and its length, -1 if not one
// The same snapshot in memory (malloc'd, the caller frees it): a cached state, whose bytes are also a snapshot file's.
// lisa_stash_tokens: its tokens (pointing into data) and their count in *n; NULL if data is not one.
int lisa_stash(int s, void **data, size_t *bytes);
int lisa_unstash(int s, const void *data, size_t bytes);
const int *lisa_stash_tokens(const void *data, size_t bytes, int *n);
// A cached state holds the session's KV pages by reference (Splash's KvCache: its blocks shared, full pages of the same
// tokens after the same parent one page): lisa_stash_free releases them and the bytes; lisa_stash_save writes it as a
// snapshot file (lisa_restore's), its pages' bytes in place of the references.
void lisa_stash_free(void *data, size_t bytes);
int lisa_stash_save(const void *data, size_t bytes, const char *path);
// The memory a cached state holds: its bytes and its recurrent states, which stay in GPU memory (Splash's StateCache).
size_t lisa_stash_size(const void *data, size_t bytes);
// The KV pool grows by extents past the sessions' contexts up to `bytes` more; past that a new page first asks
// reclaim to let go of one cached state (lisa_stash_free, after lisa_stash_save for a disk tier): 1 if it did, 0 if
// none is left. It runs inside lisa_append, lisa_decode and lisa_restore, so it may not call them.
void lisa_cache_pages(size_t bytes, int (*reclaim)(void));
const int *lisa_tokens(int s, int *n); // session s's tokens (its length in *n)
// lisa_append, and the state after its first `at` tokens (0 < at < n) as lisa_stash makes it, captured inside the
// prompt's forward where it can be (Splash's capture of a cached state inside a prefill chunk). *data NULL on failure.
// With data NULL, the state stays captured and lisa_take_capture serializes it later, so a prompt's first token need not
// wait for it; the next lisa_append_at drops an untaken capture.
int lisa_append_at(int s, const int *tok, int n, int at, void **data, size_t *bytes);
int lisa_take_capture(int s, void **data, size_t *bytes);
// Several sessions' prompts in one forward, as Splash joins the prompts that wait: at most 8, lisa_prompt_rows() tokens in
// all. at > 0: the session's state after its first `at` tokens stays captured for lisa_take_capture, until the next
// prompt forward that captures. lisa_joins: whether n tokens of session s can (a DFlash2 draft, more than 16 tokens, a
// context of at most 2048, not an exact session or one still short of its least length).
typedef struct { int s; const int *tok; int n, at; } LisaPrompt;
int lisa_joins(int s, int n, int at);
int lisa_append_joined(int n, const LisaPrompt *p);

// Text to tokens. special: match control tokens such as <|im_end|> (1, for template text) or treat them as plain
// text (0, for file contents and command output). Returns the token count, which may exceed cap (nothing past cap
// is written).
int lisa_tokenize(const char *text, int len, int special, int *out, int cap);
int lisa_piece(int tok, char *buf, int cap); // bytes of one token (UTF-8 may split across tokens); returns the length
int lisa_eog(int tok);                       // 1 for tokens that end a turn: <|im_end|>, <|endoftext|>

// An image (PNG, JPEG, WebP, GIF, HEIC..., on Linux PNG, JPEG and GIF: the encoded file's bytes) as tokens of a prompt, written to tok; their count,
// or -1 (lisa_error). They go between the template's image_open and image_close, and through every call as text tokens do:
// they are ids below 0, the same for the same file, different for any other, so a prefix of equal tokens holds equal
// images. The engine keeps the picture until lisa_image_free(tok), and for some time after for reuse: a lisa_append that
// reaches rows of an image it no longer has fails. The model's vision file (mmproj-*.gguf, in the model file's directory
// or the one above) is read at the first call. Fails after a load without lisa_config.vision.
enum { LISA_IMAGE_ROWS = 4096 }; // most tokens of an image
int lisa_image(const void *data, size_t bytes, int tok[LISA_IMAGE_ROWS]);
void lisa_image_free(const int *tok);

// Prefill: append tokens to session s and run them through the model. Picks no token: the next lisa_decode samples the
// one after them from the kept logits, with its sampler. 0 on success, -1 if the context is full.
int lisa_append(int s, const int *tok, int n);

// One decode step for n sessions together: session sess[i] gains nout[i] tokens (1 to LISA_STEP; more than one when
// speculative drafts are accepted), written to out[i * LISA_STEP ...] and appended to the session. A step never goes
// past a turn-ending token. smp may be NULL (greedy); it applies, as lisa_sample, to sessions without a sampler of their
// own. 0 on success, -1 if a session's context is full.
int lisa_decode(int n, const int *sess, const lisa_sampler *smp, int *out, int *nout);

// The token the next lisa_decode of s returns first (its pending pick, as a lisa_decode with smp NULL makes it), once the
// GPU has made it: a stream can send it right after the prompt, before the step that drafts past it. -1 if s holds none.
int lisa_next(int s);

// Exact control of a session's tokens, for constrained or sampled decoding by the caller. An exact session decodes
// without drafts (but see lisa_choose), one token per lisa_decode, and keeps the logits its pending pick (the greedy next token) was taken
// from: lisa_logits reads them, and lisa_pick replaces the pick before the next lisa_decode. Decode exact sessions in
// their own lisa_decode calls of at most 8 sessions: a call that mixes in other sessions runs them without drafts.
int lisa_vocab(void);           // logits per row
void lisa_exact(int s, int on); // 1: session s is exact until lisa_free; 0: speculative again (the default)
// The logits behind exact session s's pending pick, lisa_vocab floats, after a lisa_append or lisa_decode of s. Valid
// until the next lisa_append, lisa_decode or lisa_fork; NULL when they are not available (not exact, or overwritten).
const float *lisa_logits(int s);
void lisa_pick(int s, int tok); // the next lisa_decode of s returns tok as its first token and runs it
// The same with drafts: exact session s's picks are made inside lisa_decode, by next, called once for each token the step
// returns, in their order: it takes tok, the token that ran, and returns the one that follows, or -1 to end the step there
// (tok was then the session's last: what follows is the caller's next lisa_append, if any). lisa_logits(s) gives next the
// logits after tok; pick is their greedy token. A draft is kept where next returns it, so the tokens do not depend on the
// drafts. next makes no other call on the engine's sessions. The pick after a lisa_append is still lisa_pick's. NULL:
// lisa_pick alone, a token a step. Lasts until lisa_free.
typedef int lisa_next_fn(void *ctx, int s, int tok, int pick);
void lisa_choose(int s, lisa_next_fn *next, void *ctx);

// Session s samples with smp (temperature > 0) inside lisa_decode, drafts and all. Without a DFlash draft a draft is
// kept when it is the token the sampler picks, and the pick at each position is a function of its distribution, the
// seed and the position alone (inverse CDF from a uniform hashed from both). With a DFlash draft a verify row tests the
// children its draft drew by recursive rejection sampling (Splash's vocabulary_draw): still a draw from the target's
// distribution, but the text then depends on the draft too. Temperature 0: greedy again.
// Set it before the session's last append. Overrides lisa_decode's smp for this session.
void lisa_sample(int s, const lisa_sampler *smp);

// No turn end before session s holds len tokens (min_tokens, ignore_eos): where the model would end, its best other
// token is taken instead. Drafts still run. Set it before the session's last append; 0 lifts it. A step of more than
// 8 sessions without drafts keeps the logits of its last 8 only: the others may still end.
void lisa_min_len(int s, int len);
// Session s stops at len tokens (its client's max_tokens): no decode step verifies more rows than it may still keep,
// nor runs ahead past it. Only speed depends on it: steps past len still run. 0 lifts it.
void lisa_max_len(int s, int len);
