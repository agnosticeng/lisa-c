// lisa-text as a library (include/lisa.h): the model's load and the sessions' settings. src/engine holds the rest:
// prompt.c (the prompts' forwards), decode.c (lisa_decode: plain and MTP steps), cycle.c (the DFlash2 draft's cycles),
// accept.c and steps.c (what a cycle's rows are worth, and cost), snapshot.c.
// Every session keeps its pending draft, the drafts of all sessions are made together, and all their verify rows go
// through one target forward. Greedy or sampled (lisa_sample), drafts either way; nothing is printed.
#include "engine/engine.h"
#include "../../lisa-core/src/tokenizer/tokenizer.h"
#include <limits.h>

struct Session S[MAXS];
int lg_ticket = -1; // the submission that writes the logits rows
int ns, mtp, sight; // mtp: drafts per verify, 0 auto
const Model *model;
int sess_ctx, prompt_rows = PROWS, cap_at[8];
size_t ram_left;
static char err[256];

int fail(const char *f, ...) { va_list v; va_start(v, f); vsnprintf(err, sizeof err, f, v); va_end(v); return -1; }
#if TARGET_OS_IPHONE
static char death[256];
int dead(void) { return *death ? fail("%s", death), 1 : 0; }
void died(void) { snprintf(death, sizeof death, "%s", fatal_msg); dead(); }
#endif
static int valid(int s) { return s >= 0 && s < ns; }
int session_ok(int s) { return (valid(s) && S[s].live) || (fail("no session %d", s), 0); }
void drop(void) { if (nx.on) { gpu_release(0); if (model->unhold) model->unhold(); nx.on = 0; } } // a held step that never runs leaves the states as they were
void lg_none(void) { for (int s = 0; s < MAXS; s++) S[s].lg = -1; }
void settle(void) { drop(); gpu_idle(); } // the queue runs in order: the last submission done, everything is
// A new session's state is cleared at its first forward, not when it starts: a restore or fork overwrites it (Splash
// clears a lane only at a cold start, QwenState.cpp).
void unfresh(int s) { if (S[s].fresh) { S[s].fresh = 0; model->clear(s); } }
int sampled(int s) { return S[s].smp.temperature > 0 && !S[s].exact; }
// The session's sampler and least length into the GPU's table, before a forward that picks for it
void sampler(int s) {
    const lisa_sampler off = {0}, *p = sampled(s) ? &S[s].smp : &off;
    head_sampler(s, p->temperature, p->top_k, p->top_p, p->min_p, p->seed, S[s].until);
    S[s].gver = S[s].ver;
}

const lisa_chat *lisa_info(void) { return model ? model->chat : qwen4.chat; }
const char *lisa_error(void) { return err; }
int lisa_ctx(void) { return sess_ctx; }
int lisa_sessions(void) { return ns; }
int lisa_prompt_rows(void) { return prompt_rows; }
size_t lisa_room(void) { return ram_left; }

int lisa_session(void) {
    for (int s = 0; s < ns; s++) if (!S[s].live) {
        S[s] = (struct Session){.live = 1, .fresh = 1, .lg = -1, .upto = INT_MAX, .ver = S[s].ver + 1, .gver = S[s].gver};
        for (int i = 0; i < DEPTH; i++) S[s].acc[i] = 0.7f * 4, S[s].tries[i] = 4; // prior: 70 % per index
        return s;
    }
    return fail("no free session (%d allocated)", ns);
}
void lisa_free(int s) { if (valid(s)) S[s].live = 0; }
int lisa_len(int s) { return S[s].len; }
const int *lisa_tokens(int s, int *n) { *n = S[s].len; return sess_tokens(s); }

// The whole session block: tokens, recurrent states, PLE history, QSA keys, key/value caches.
int lisa_fork(int s) {
    ENTRY(-1)
    int d = lisa_session();
    if (d < 0) return -1;
    settle(); // the GPU may still be writing the source's draft
    lg_none();
    S[d].fresh = 0;
    model->copy(d, s, S[s].len); // what its length uses: a long context's empty cells stay behind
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
int lisa_image(const void *data, size_t bytes, int tok[LISA_IMAGE_ROWS]) {
    const char *why;
    if (model && model->image && !sight) return fail("images are off: start with --vision (lisa_config.vision)");
    jmp_buf jb;
    if (setjmp(jb)) { fatal_jmp = NULL; return fail("%s", fatal_msg); }
    fatal_jmp = &jb;
    const int n = model->image ? model->image(data, bytes, tok, &why) : (why = "the model reads no images", -1);
    fatal_jmp = NULL;
    return n < 0 ? fail("%s", why) : n;
}
void lisa_image_free(const int *tok) { if (model->image) model->image_free(tok); }
int lisa_piece(int tok, char *buf, int cap) { return tok_piece(tok, buf, cap); }
int lisa_eog(int tok) { return tok == model->eos || tok == model->eot; }

// Splash's start-up warmups (engine/Bootstrap.mm): the prefill of the most rows, one prefill of each class of rows
// that selects other kernels (ExecutionPlans::prefillRowClasses: lisa's decode tiles at 1, 2, 3 and 9 rows, its
// short prompt tiles from 17, its prefill tile from 65), a decode step of each width, and a state restore: no request
// then waits for a pipeline to be created or for its first-touch pages.
static int warmup(void) {
    static const short classes[] = {0, 1, 2, 3, 9, 17, 65}; // 0: the most
    static int tok[PROWS];
    int ss[MAXS], out[MAXS * LISA_STEP], nout[MAXS];
    void *d; size_t b;
    for (unsigned c = 0; c < sizeof classes / sizeof *classes; c++) {
        const int s = lisa_session(), most = sess_ctx / 2, n = classes[c] ? classes[c] : prompt_rows;
        if (s < 0 || lisa_append(s, tok, n < most ? n : most)) return -1;
        gpu_idle();
        lisa_free(s);
    }
    for (int n = 1; n <= ns; n++) { // a decode step of n sessions, the first of them restored
        if ((ss[n - 1] = lisa_session()) < 0 || lisa_append(ss[n - 1], tok, 1)) return -1;
        if (n == 1) {
            if (lisa_stash(*ss, &d, &b)) return -1;
            const int bad = lisa_unstash(*ss, d, b);
            lisa_stash_free(d, b);
            if (bad) return -1;
        }
        if (lisa_decode(n, ss, NULL, out, nout)) return -1;
    }
    for (int i = 0; i < ns; i++) lisa_free(ss[i]);
    cycle_clear(); // the warmups' steps are no statistics
    return 0;
}

// The model that runs the open GGUF's architecture
static const Model *model_of(void) {
    static const Model *const models[] = {&qwen4, &lfm3};
    const uint8_t *a = kv("general.architecture"); uint64_t n; memcpy(&n, a, 8);
    for (size_t i = 0; i < sizeof models / sizeof *models; i++) if (strlen(models[i]->arch) == n && !memcmp(models[i]->arch, a + 8, n)) return models[i];
    fatal("unsupported model architecture %.*s", (int)n, (const char *)a + 8);
}
static int loaded, begun;
int lisa_load(const lisa_config *c) {
    checks_read();
    if (loaded) return fail("a model is already loaded: lisa_unload it first");
    if (begun) return fail("the last load failed half way: lisa_unload, then load again");
    ns = c->sessions > 0 ? c->sessions : c->sessions < 0 ? -c->sessions : 1;
    if (ns > MAXS) return fail("at most %d sessions", MAXS);
    if (c->mtp < -1 || c->mtp > DEPTH) return fail("mtp is -1 to %d", DEPTH);
    mtp = c->mtp < 0 ? -1 : c->mtp;
    jmp_buf jb;
    if (setjmp(jb)) { fatal_jmp = NULL; return fail("%s", fatal_msg); } // the process should exit: the load is half done
    fatal_jmp = &jb;
    const int files = gguf_open(c->model ? c->model : qwen4.id);
    begun = 1;
    model = model_of();
    if ((sight = c->vision) && !model->image) fatal("%s reads no images", model->chat->name);
    if (sight && !gguf_sees()) fatal("no vision file (mmproj-*.gguf) beside the model: it cannot read images");
    q4_block = mtp < 0 || c->draft ? 0 : mtp ? 1 : 2; // a DFlash2 draft takes the place of the MTP block at every number of sessions
    ns = model->load(files, ns, c->sessions < 0 && ns > 2 ? 2 : ns, c->ctx, c->draft);
    tok_init();
    fatal_jmp = NULL;
    loaded = 1;
    // the decode step costs, as Splash's start measures them; then its warmups
    if (measure_steps(c->model ? c->model : "", c->draft ? c->draft : "")) return -1;
    forced.warm = 1;
    const int r = warmup();
    forced.warm = 0;
    return r;
}

// Everything a load took, given back: the GPU's buffers, the mapped files, the tables of the model, its pages and its
// sessions. The kernels compiled stay: another load of any model needs only those it has not used.
void lisa_unload(void) {
    if (!begun) return;
    jmp_buf jb;
    if (!setjmp(jb)) { fatal_jmp = &jb; if (loaded) settle(), prompt_reset(); } // a GPU that failed: what it held is lost anyway
    fatal_jmp = NULL;
    gpu_reset();
    if (model && model->unload) model->unload();
    pages_reset(); tok_free(); gguf_close();
    steps_reset(); accept_reset(); decode_reset(); cycle_clear();
    memset(S, 0, sizeof S); memset(&nx, 0, sizeof nx); memset(&H, 0, sizeof H); memset(cap_at, 0, sizeof cap_at);
    lg_ticket = -1; ns = mtp = sight = decoding = 0; model = NULL; sess_ctx = 0; prompt_rows = PROWS; ram_left = 0;
#if TARGET_OS_IPHONE
    *death = 0;
#endif
    loaded = begun = 0;
}

int lisa_vocab(void) { return H.nv; }
void lisa_exact(int s, int on) { if (valid(s)) S[s].exact = on, S[s].ver++; }
void lisa_min_len(int s, int len) { if (valid(s)) S[s].until = len, S[s].ver++; }
void lisa_max_len(int s, int len) { if (valid(s)) S[s].upto = len > 0 ? len : INT_MAX; }
void lisa_sample(int s, const lisa_sampler *smp) { if (valid(s)) S[s].smp = smp ? *smp : (lisa_sampler){0}, S[s].ver++; }
const float *lisa_logits(int s) {
    ENTRY(NULL)
    if (!valid(s) || !S[s].exact || S[s].lg < 0) return NULL;
    if (lg_ticket >= 0) gpu_wait(lg_ticket); // unified memory: the rows are readable once their submission is done
    return head_logits(S[s].lg);
}

// The pick sits at tokens[len]; the GPU wrote it before lisa_logits returned. A held next step reads it when it runs.
void lisa_pick(int s, int tok) { if (valid(s)) sess_tokens(s)[S[s].len] = tok, S[s].draft = 0, S[s].gpick = 0; }
void lisa_choose(int s, lisa_next_fn *next, void *ctx) { if (valid(s)) S[s].next = next, S[s].ctx = ctx; }
