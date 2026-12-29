// A stand-in for the lisa-text engine: byte tokens plus the three control tokens, and a "model" that replays scripted
// assistant replies. lisa_config.model names the script: replies separated by lines holding only "----", each one the
// text the model writes after "<think>". Without a script every reply is a fixed answer. An exact session (lisa_exact)
// ranks the script's next token first in its logits; a lisa_pick of another token jumps to where that token next
// appears in the script, so that a caller's constraint can skip text it does not allow.
#include <stdio.h>
#include <lisa.h>
#include "util.h"
#include <stdlib.h>
#include <string.h>

static const char *special[] = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
enum { NSPEC = 3, IM_END = 257, CTX = 1 << 20, MAXS = 64 };

enum { NV = 259 };
typedef struct { int live, *tok, n, cap, *reply, nreply, at, exact, forced, until; float lg[NV]; lisa_next_fn *next; void *ctx; } Sess; // forced: picked + 1
static Sess S[MAXS];
static char **replies;
static int nreplies, next_reply;
static const char *err = "";

// The stub replays replies written for Qwen 4, so it describes Qwen 4's chat format.
static const char *efforts[] = {"high", "xhigh", "low", "off", NULL};
static const lisa_chat chat = {
    .name = "stub (Qwen 4 format)",
    .ctx_max = CTX,
    .start = "",
    .open = {"<|im_start|>system\n", "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_start|>tool\n"},
    .close = {"<|im_end|>\n", "<|im_end|>\n", "\n", "\n<|im_end|>\n"},
    .think_open = "<think>",
    .think_close = "</think>",
    .efforts = efforts,
    .effort = "Reasoning effort is set to %s.",
    .tools_intro = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided "
                   "with function signatures within <tools></tools> XML tags:\n<tools>\n",
    .tools_outro = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function="
                   "{function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    .tools_spaced = 1,
    .tool_style = LISA_TOOLS_XML,
    .tool_open = "<tool_call>",
    .tool_close = "</tool_call>",
    .sampler = {.temperature = 0, .top_p = 1},
    .image_open = "<",
    .image_close = ">",
};

const lisa_chat *lisa_info(void) { return &chat; }
const char *lisa_error(void) { return err; }
static int ctx = CTX;
int lisa_ctx(void) { return ctx; }
int lisa_sessions(void) { return MAXS; }
int lisa_prompt_rows(void) { return LISA_PROMPT_ROWS; }
size_t lisa_room(void) { return (size_t)64 << 30; }

int lisa_load(const lisa_config *c) {
    if (c->ctx > 0 && c->ctx < CTX) ctx = c->ctx;
    if (!c->model) return 0;
    char *s = slurp(c->model, NULL);
    if (!s) { err = "cannot read the stub script"; return -1; }
    for (char *p = s;;) {
        char *e = strstr(p, "\n----\n");
        replies = realloc(replies, sizeof *replies * (nreplies + 1));
        replies[nreplies++] = p;
        if (!e) break;
        *e = 0; p = e + 6;
    }
    return 0;
}

void lisa_unload(void) {
    for (int s = 0; s < MAXS; s++) if (S[s].live) lisa_free(s);
    if (nreplies) free(replies[0]); // the script, which the replies point into
    free(replies); replies = NULL; nreplies = next_reply = 0; ctx = CTX;
}

int lisa_session(void) {
    for (int s = 0; s < MAXS; s++) if (!S[s].live) { S[s] = (Sess){.live = 1}; return s; }
    err = "no free session";
    return -1;
}

void lisa_free(int s) { free(S[s].tok); free(S[s].reply); S[s] = (Sess){0}; }
int lisa_len(int s) { return S[s].n; }
const int *lisa_tokens(int s, int *n) { *n = S[s].n; return S[s].tok; }

static void push(Sess *x, int t) {
    if (x->n == x->cap) x->tok = realloc(x->tok, sizeof(int) * (x->cap = x->cap ? x->cap * 2 : 4096));
    x->tok[x->n++] = t;
}

int lisa_fork(int s) {
    int d = lisa_session();
    if (d >= 0) for (int i = 0; i < S[s].n; i++) push(&S[d], S[s].tok[i]);
    return d;
}

// Images: any bytes, 64 tokens that differ for other bytes.
int lisa_image(const void *data, size_t bytes, int tok[LISA_IMAGE_ROWS]) {
    unsigned h = 5381;
    if (!bytes) { err = "could not process image"; return -1; }
    for (size_t i = 0; i < bytes; i++) h = h * 33 + ((const unsigned char *)data)[i];
    for (int i = 0; i < 64; i++) tok[i] = (int)(h + (unsigned)i) | (int)(1u << 31);
    return 64;
}
void lisa_image_free(const int *tok) { (void)tok; }

// Snapshots: the tokens alone.
int lisa_save(int s, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) { err = "cannot write"; return -1; }
    fwrite("STUBSNAP", 1, 8, f); fwrite(&S[s].n, sizeof(int), 1, f); fwrite(S[s].tok, sizeof(int), (size_t)S[s].n, f);
    return fclose(f) ? -1 : 0;
}
int lisa_peek(const char *path, int *tok, int cap) {
    FILE *f = fopen(path, "rb"); char m[8]; int n = -1;
    if (!f) return -1;
    if (fread(m, 1, 8, f) == 8 && !memcmp(m, "STUBSNAP", 8) && fread(&n, sizeof(int), 1, f) == 1) {
        int k = n < cap ? n : cap;
        if (fread(tok, sizeof(int), (size_t)k, f) != (size_t)k) n = -1;
    }
    fclose(f);
    return n;
}
int lisa_restore(int s, const char *path) {
    int n = lisa_peek(path, NULL, 0);
    if (n < 0) { err = "not a snapshot"; return -1; }
    int *t = malloc(sizeof(int) * (size_t)(n + 1));
    lisa_peek(path, t, n);
    S[s].n = 0;
    for (int i = 0; i < n; i++) push(&S[s], t[i]);
    free(t);
    return 0;
}

// Cached states: a snapshot file's bytes, in memory.
int lisa_stash(int s, void **data, size_t *bytes) {
    size_t n = 8 + sizeof(int) * (size_t)(S[s].n + 1);
    char *p = malloc(n);
    memcpy(p, "STUBSNAP", 8); memcpy(p + 8, &S[s].n, sizeof(int)); memcpy(p + 8 + sizeof(int), S[s].tok, sizeof(int) * (size_t)S[s].n);
    *data = p; *bytes = n;
    return 0;
}
const int *lisa_stash_tokens(const void *data, size_t bytes, int *n) {
    if (bytes < 8 + sizeof(int) || memcmp(data, "STUBSNAP", 8)) return NULL;
    memcpy(n, (const char *)data + 8, sizeof(int));
    return (const int *)((const char *)data + 8 + sizeof(int));
}
void lisa_stash_free(void *data, size_t bytes) { (void)bytes; free(data); }
int lisa_stash_save(const void *data, size_t bytes, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) { err = "cannot write"; return -1; }
    int bad = fwrite(data, 1, bytes, f) != bytes;
    return fclose(f) || bad ? -1 : 0;
}
void lisa_cache_pages(size_t bytes, int (*reclaim)(void)) { (void)bytes; (void)reclaim; }
size_t lisa_stash_size(const void *data, size_t bytes) { (void)data; return bytes; }
int lisa_unstash(int s, const void *data, size_t bytes) {
    int n; const int *t = lisa_stash_tokens(data, bytes, &n);
    if (!t) { err = "not a cached state"; return -1; }
    S[s].n = 0;
    for (int i = 0; i < n; i++) push(&S[s], t[i]);
    return 0;
}

static int cap_s = -1; static void *cap_d; static size_t cap_b; // a capture left for lisa_take_capture
int lisa_append_at(int s, const int *tok, int n, int at, void **data, size_t *bytes) {
    if (data) *data = NULL;
    if (cap_s >= 0) { free(cap_d); cap_d = NULL; cap_s = -1; }
    if (at <= 0 || at >= n) { err = "no capture row"; return -1; }
    if (lisa_append(s, tok, at) || (data ? lisa_stash(s, data, bytes) : lisa_stash(s, &cap_d, &cap_b))) return -1;
    if (!data) cap_s = s;
    return lisa_append(s, tok + at, n - at);
}
int lisa_take_capture(int s, void **data, size_t *bytes) {
    *data = NULL; *bytes = 0;
    if (cap_s != s) { err = "no capture pending"; return -1; }
    *data = cap_d; *bytes = cap_b; cap_d = NULL; cap_s = -1;
    return 0;
}
int lisa_joins(int s, int n, int at) { (void)s; (void)n; (void)at; return 0; } // its prompts run one by one
int lisa_append_joined(int n, const LisaPrompt *p) { (void)n; (void)p; return -1; }

int lisa_tokenize(const char *text, int len, int sp, int *out, int cap) {
    int n = 0;
    for (int i = 0; i < len;) {
        int t = (unsigned char)text[i], w = 1;
        for (int k = 0; sp && k < NSPEC; k++) {
            int l = strlen(special[k]);
            if (len - i >= l && !memcmp(text + i, special[k], l)) { t = 256 + k; w = l; break; }
        }
        if (n < cap) out[n] = t;
        n++; i += w;
    }
    return n;
}

int lisa_piece(int tok, char *buf, int cap) {
    if (tok >= 256) { int l = strlen(special[tok - 256]); if (l > cap) l = cap; memcpy(buf, special[tok - 256], l); return l; }
    if (cap < 1) return 0;
    buf[0] = (char)tok;
    return 1;
}

int lisa_eog(int tok) { return tok == IM_END || tok == 258; }

int lisa_append(int s, const int *tok, int n) {
    Sess *x = &S[s];
    if (x->n + n > ctx) { err = "context full"; return -1; }
    for (int i = 0; i < n; i++) push(x, tok[i]);
    // text written into a reply in progress (a forced call): the script goes on after it when it says the same
    if (x->at < x->nreply && x->nreply - x->at >= n && !memcmp(x->reply + x->at, tok, sizeof(int) * n)) x->at += n;
    x->forced = 0;
    return 0;
}

static void next_reply_if_done(Sess *x) {
    if (x->at == x->nreply) { // start the next scripted reply
        const char *r = next_reply < nreplies ? replies[next_reply++]
                      : "No script left.</think>I am the stub model: build with LISA_TEXT=../lisa-text for the real one.";
        int l = strlen(r);
        x->reply = realloc(x->reply, sizeof(int) * (l + 1));
        x->nreply = lisa_tokenize(r, l, 1, x->reply, l);
        x->reply[x->nreply++] = IM_END;
        x->at = 0;
    }
}

static int step(int n, const int *sess, int *out, int *nout) {
    for (int i = 0; i < n; i++) {
        Sess *x = &S[sess[i]];
        next_reply_if_done(x);
        nout[i] = 0;
        if (x->forced) { // a picked token: it replaces the script's, which resumes after its next occurrence
            int t = x->forced - 1, k = x->at;
            while (k < x->nreply && x->reply[k] != t) k++;
            if (k < x->nreply) x->at = k + 1;
            x->forced = 0;
            push(x, t);
            out[i * LISA_STEP] = t; nout[i] = 1;
            continue;
        }
        while (nout[i] < (x->exact ? 1 : LISA_STEP) && x->at < x->nreply) { // several per step, like accepted MTP drafts
            int t = x->reply[x->at++];
            if (lisa_eog(t) && x->n < x->until) t = '.', x->at--; // not the end yet: the script waits at it
            if (x->n >= ctx) { err = "context full"; return -1; }
            push(x, t);
            out[i * LISA_STEP + nout[i]++] = t;
            if (lisa_eog(t)) break;
        }
    }
    return 0;
}

int lisa_next(int s) { // the first token of the next lisa_decode
    Sess *x = &S[s];
    if (x->forced) return x->forced - 1;
    next_reply_if_done(x);
    if (x->at >= x->nreply) return -1;
    int t = x->reply[x->at];
    return lisa_eog(t) && x->n < x->until ? '.' : t;
}
int lisa_decode(int n, const int *sess, const lisa_sampler *smp, int *out, int *nout) {
    (void)smp;
    for (int i = 0; i < n; i++) {
        Sess *x = &S[sess[i]];
        int *to = out + i * LISA_STEP, one, t;
        if (step(1, sess + i, to, nout + i)) return -1;
        if (!x->next || !nout[i]) continue;
        for (;;) { // the client's picks: those that are the script's are kept drafts
            const int pick = x->at < x->nreply ? lisa_next(sess[i]) : 0;
            if ((t = x->next(x->ctx, sess[i], to[nout[i] - 1], pick)) < 0) break;
            x->forced = t + 1;
            if (t != pick || nout[i] == LISA_STEP) break;
            int next[LISA_STEP];
            if (step(1, sess + i, next, &one)) return -1;
            to[nout[i]++] = next[0];
        }
    }
    return 0;
}
int lisa_vocab(void) { return NV; }
void lisa_exact(int s, int on) { S[s].exact = on; }
void lisa_choose(int s, lisa_next_fn *next, void *ctx) { S[s].next = next; S[s].ctx = ctx; }
void lisa_min_len(int s, int len) { S[s].until = len; }
void lisa_max_len(int s, int len) { (void)s; (void)len; } // only speed depends on it
void lisa_sample(int s, const lisa_sampler *smp) { (void)s; (void)smp; } // the script is the sample
const float *lisa_logits(int s) {
    Sess *x = &S[s];
    if (!x->exact) return NULL;
    next_reply_if_done(x);
    // the script's next token first, then the others by how soon the script uses them: a constraint that refuses the
    // next one falls on what the script was about to write
    for (int t = 0; t < NV; t++) x->lg[t] = -10;
    for (int k = x->nreply - 1; k >= x->at; k--) x->lg[x->reply[k]] = 10 - 0.01f * (k - x->at);
    return x->lg;
}
void lisa_pick(int s, int tok) {
    Sess *x = &S[s];
    if (x->at < x->nreply && x->reply[x->at] == tok) return; // the script's own token
    x->forced = tok + 1;
}
