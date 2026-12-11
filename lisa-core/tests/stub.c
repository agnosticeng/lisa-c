// A stand-in for the lisa-core engine: byte tokens plus the three control tokens, and a "model" that replays scripted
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
typedef struct { int live, *tok, n, cap, *reply, nreply, at, exact, forced, until; float lg[NV]; } Sess; // forced: picked + 1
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
};

const lisa_chat *lisa_info(void) { return &chat; }
const char *lisa_error(void) { return err; }
int lisa_ctx(void) { return CTX; }

int lisa_load(const lisa_config *c) {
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

int lisa_session(void) {
    for (int s = 0; s < MAXS; s++) if (!S[s].live) { S[s] = (Sess){.live = 1}; return s; }
    err = "no free session";
    return -1;
}

void lisa_free(int s) { free(S[s].tok); free(S[s].reply); S[s] = (Sess){0}; }
int lisa_len(int s) { return S[s].n; }

static void push(Sess *x, int t) {
    if (x->n == x->cap) x->tok = realloc(x->tok, sizeof(int) * (x->cap = x->cap ? x->cap * 2 : 4096));
    x->tok[x->n++] = t;
}

int lisa_fork(int s) {
    int d = lisa_session();
    if (d >= 0) for (int i = 0; i < S[s].n; i++) push(&S[d], S[s].tok[i]);
    return d;
}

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
    if (x->n + n > CTX) { err = "context full"; return -1; }
    for (int i = 0; i < n; i++) push(x, tok[i]);
    // text written into a reply in progress (a forced call): the script goes on after it when it says the same
    if (x->at < x->nreply && x->nreply - x->at >= n && !memcmp(x->reply + x->at, tok, sizeof(int) * n)) x->at += n;
    x->forced = 0;
    return 0;
}

static void next_reply_if_done(Sess *x) {
    if (x->at == x->nreply) { // start the next scripted reply
        const char *r = next_reply < nreplies ? replies[next_reply++]
                      : "No script left.</think>I am the stub model: build with LISA_CORE=../lisa-core for the real one.";
        int l = strlen(r);
        x->reply = realloc(x->reply, sizeof(int) * (l + 1));
        x->nreply = lisa_tokenize(r, l, 1, x->reply, l);
        x->reply[x->nreply++] = IM_END;
        x->at = 0;
    }
}

int lisa_decode(int n, const int *sess, const lisa_sampler *smp, int *out, int *nout) {
    (void)smp;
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
            if (x->n >= CTX) { err = "context full"; return -1; }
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
int lisa_vocab(void) { return NV; }
void lisa_exact(int s, int on) { S[s].exact = on; }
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
