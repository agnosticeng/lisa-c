// lisa-core as a library (include/lisa.h): the model's load and the sessions' settings. src/engine holds the rest:
// prompt.c (the prompts' forwards), decode.c (lisa_decode: plain and MTP steps), dflash.c (the DFlash2 draft's cycles),
// accept.c and steps.c (what a cycle's rows are worth, and cost), sample.c (picks on the host), snapshot.c.
// Every session keeps its pending draft, the drafts of all sessions are made together, and all their verify rows go
// through one target forward. Greedy or sampled (lisa_sample), drafts either way; nothing is printed.
#include "engine/engine.h"
#include "tokenizer/tokenizer.h"
#include <limits.h>

struct Session S[MAXS];
int lg_ticket = -1; // the submission that writes the logits rows
int ns, mtp; // mtp: drafts per verify, 0 auto
static char err[256];

int fail(const char *f, ...) { va_list v; va_start(v, f); vsnprintf(err, sizeof err, f, v); va_end(v); return -1; }
struct Held nx;
void drop(void) { if (nx.on) gpu_release(0), q4_unhold(), nx.on = 0; } // a held step that never runs leaves the states as they were
void lg_none(void) { for (int s = 0; s < MAXS; s++) S[s].lg = -1; }
void settle(void) { drop(); gpu_idle(); } // the queue runs in order: the last submission done, everything is
// A new session's state is cleared at its first forward, not when it starts: a restore or fork overwrites it (Splash
// clears a lane only at a cold start, QwenState.cpp).
void unfresh(int s) { if (S[s].fresh) { S[s].fresh = 0; q4_clear(s); } }

const lisa_chat *lisa_info(void) { return &q4_chat; }
const char *lisa_error(void) { return err; }
int lisa_ctx(void) { return q4_ctx; }

int lisa_session(void) {
    for (int s = 0; s < ns; s++) if (!S[s].live) {
        S[s].live = 1; S[s].len = 0; S[s].draft = 0; S[s].exact = 0; S[s].lg = -1; S[s].until = 0; S[s].upto = INT_MAX; S[s].gpick = 0; S[s].ver++;
        S[s].smp = (lisa_sampler){0};
        for (int i = 0; i < DEPTH; i++) S[s].acc[i] = 0.7f * 4, S[s].tries[i] = 4; // prior: 70 % per index
        S[s].fresh = 1;
        return s;
    }
    return fail("no free session (%d allocated)", ns);
}
void lisa_free(int s) { if (s >= 0 && s < ns) S[s].live = 0; }
int lisa_len(int s) { return S[s].len; }
const int *lisa_tokens(int s, int *n) { *n = S[s].len; return q4_tokens(s); }

// The whole session block: tokens, recurrent states, PLE history, QSA keys, key/value caches.
int lisa_fork(int s) {
    int d = lisa_session();
    if (d < 0) return -1;
    settle(); // the GPU may still be writing the source's draft
    lg_none();
    S[d].fresh = 0;
    q4_copy(d, s, S[s].len); // what its length uses: a long context's empty cells stay behind
    S[d].len = S[s].len; S[d].draft = S[s].draft;
    memcpy(S[d].acc, S[s].acc, sizeof S[d].acc); memcpy(S[d].tries, S[s].tries, sizeof S[d].tries);
    return d;
}

int lisa_tokenize(const char *text, int len, int special, int *out, int cap) {
    int *t = malloc(sizeof(int) * ((size_t)len + 1)), n = tokenize(text, len, special, t);
    memcpy(out, t, sizeof(int) * (size_t)(n < cap ? n : cap));
    free(t);
    return n;
}
int lisa_piece(int tok, char *buf, int cap) { return tok_piece(tok, buf, cap); }
int lisa_eog(int tok) { return tok == Q4_EOS || tok == Q4_EOT; }

// Splash's start-up warmups (engine/Bootstrap.mm): the prefill of the most rows, one prefill of each class of rows
// that selects other kernels (ExecutionPlans::prefillRowClasses: lisa's decode tiles at 1, 2, 3 and 9 rows, its
// short prompt tiles from 17, its prefill tile from 65), a decode step of each width, and a state restore: no request
// then waits for a pipeline to be created or for its first-touch pages.
static int warmup_steps(void) {
    static const int classes[] = {1, 2, 3, 9, 17, 65};
    static int tok[Q4_ROWS];
    int rows = Q4_ROWS < q4_ctx / 2 ? Q4_ROWS : q4_ctx / 2;
    for (int c = -1; c < (int)(sizeof classes / sizeof *classes); c++) {
        const int s = lisa_session();
        if (s < 0 || lisa_append(s, tok, c < 0 ? rows : classes[c])) return -1;
        lisa_logits(s);
        lisa_free(s);
    }
    int ss[MAXS], out[MAXS * LISA_STEP], nout[MAXS], n = 0;
    ss[0] = lisa_session();
    if (ss[0] < 0 || lisa_append(ss[0], tok, 1)) return -1;
    void *d; size_t b; // a state restore
    if (lisa_stash(ss[0], &d, &b)) return -1;
    lisa_free(ss[0]); // the restored session takes its place
    ss[0] = lisa_session();
    const int bad = ss[0] < 0 || lisa_unstash(ss[0], d, b);
    lisa_stash_free(d, b);
    if (bad) return -1;
    for (n = 1; n <= ns; n++) { // a decode step of n sessions
        if (n > 1 && ((ss[n - 1] = lisa_session()) < 0 || lisa_append(ss[n - 1], tok, 1))) return -1;
        if (lisa_decode(n, ss, NULL, out, nout)) return -1;
    }
    for (int i = 0; i < ns; i++) lisa_free(ss[i]);
    dstat_clear(); // the warmups' steps are no statistics
    return 0;
}
static int warmup(void) { sc_warm = 1; const int r = warmup_steps(); sc_warm = 0; return r; }

int lisa_load(const lisa_config *c) {
    checks_read();
    static int loaded;
    if (loaded) return fail("a model is already loaded");
    ns = c->sessions > 0 ? c->sessions : 1;
    if (ns > MAXS) return fail("at most %d sessions", MAXS);
    if (c->kv && c->kv != 16 && c->kv != 8 && c->kv != 4) return fail("kv is 16, 8 or 4 bits");
    if (c->kv) q4_kv = c->kv;
    if (c->mtp < -1 || c->mtp > DEPTH) return fail("mtp is -1 to %d", DEPTH);
    mtp = c->mtp < 0 ? -1 : c->mtp;
    jmp_buf jb;
    if (setjmp(jb)) { die_jmp = NULL; return fail("%s", die_msg); } // the process should exit: the load is half done
    die_jmp = &jb;
    q4_load(c->model ? c->model : "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", ns, c->ctx, c->draft);
    die_jmp = NULL;
    loaded = 1;
    return sc_measure(c->model ? c->model : "", c->draft ? c->draft : "") || warmup(); // the decode step costs, as Splash's start measures them; then its warmups
}

int lisa_vocab(void) { return q4_vocab(); }
void lisa_exact(int s, int on) { if (s >= 0 && s < ns) S[s].exact = on, S[s].ver++; }
void lisa_min_len(int s, int len) { if (s >= 0 && s < ns) S[s].until = len, S[s].ver++; }
void lisa_max_len(int s, int len) { if (s >= 0 && s < ns) S[s].upto = len > 0 ? len : INT_MAX; }
void lisa_sample(int s, const lisa_sampler *smp) { if (s >= 0 && s < ns) S[s].smp = smp ? *smp : (lisa_sampler){0}, S[s].ver++; }
const float *lisa_logits(int s) {
    if (s < 0 || s >= ns || !S[s].exact || S[s].lg < 0) return NULL;
    if (lg_ticket >= 0) gpu_wait(lg_ticket); // unified memory: the rows are readable once their submission is done
    return q4_logits(S[s].lg);
}

// The pick sits at tokens[len]; the GPU wrote it before lisa_logits returned. A held next step reads it when it runs.
void lisa_pick(int s, int tok) { if (s >= 0 && s < ns) q4_tokens(s)[S[s].len] = tok, S[s].draft = 0, S[s].gpick = 0; }
