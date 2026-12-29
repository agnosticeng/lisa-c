// lisa-text: prompts into sessions, alone or joined, and the states captured on the way.
#include "engine.h"
#include "snapshot.h"

// The captures the last prompt forward left for lisa_take_capture: slot k's session (-1: none) and its state's tokens,
// in the capture buffers, or already serialized (data) where the prompt was split at the point.
static struct { int s, len; void *data; size_t bytes; } caps[LANES] = {[0 ... LANES - 1] = {.s = -1}};
static void drop_captures(void) {
    for (int k = 0; k < LANES; k++) { if (caps[k].data) lisa_stash_free(caps[k].data, caps[k].bytes); caps[k].data = NULL; caps[k].s = -1; }
}
void prompt_reset(void) { drop_captures(); }
// The prompts' rows (one prompt's in chunks), as tokens after their sessions'. After a prompt's last row the target's
// pick waits after its tokens, and after it, without a DFlash2 draft, the MTP block's draft: the block reads every row
// too. No wait at the end: the GPU runs the queue in order, and every step or append starts with a sync.
static int run_prompts(int n, const LisaPrompt *p) {
    ENTRY(-1)
    static int rs[PROWS], rp[PROWS];
    for (int k = 0; k < n; k++)
        if (S[p[k].s].len + p[k].n + DEPTH + 4 > sess_ctx) return fail("context full (%d + %d of %d tokens)", S[p[k].s].len, p[k].n, sess_ctx);
    for (int k = 0; k < n; k++)
        if (model->image && !model->images_known(p[k].s, S[p[k].s].len, p[k].tok, p[k].n)) return fail("session %d's prompt holds an image lisa_image did not make", p[k].s);
    settle(); // the GPU may still be writing these sessions' drafts
    untimed();
    lg_none();
    for (int k = 0; k < n; k++) {
        const int s = p[k].s;
        chances_reset(s); unfresh(s); sampler(s);
        memcpy(sess_tokens(s) + S[s].len, p[k].tok, sizeof(int) * (size_t)p[k].n);
        if (model->image) model->images_scan(s, S[s].len + p[k].n);
    }
    const int s0 = p->s, keep = S[s0].exact; // an exact session keeps the target's logits: the MTP head would overwrite them
    for (int at = 0, last = 0, prev = -1; !last; at += prompt_rows) {
        int T = 0;
        for (int k = 0; k < n; k++) for (int t = at; t < p[k].n && T < prompt_rows; t++) rs[T] = p[k].s, rp[T++] = S[p[k].s].len + t;
        last = n > 1 || at + T == p->n;
        for (int k = 0; k < n; k++) cap_at[k] = p[k].at;
        for (int k = 0; k < n && model->image; k++) // the MTP block reads a row ahead
            if (!model->images_encode(p[k].s, S[p[k].s].len + at, S[p[k].s].len + (n > 1 ? p[k].n : at + T + 1), !k)) k = -1;
        gpu_begin();
        rows(T, rs, rp); model->forward(T, last);
        memset(cap_at, 0, sizeof cap_at);
        if (q4_dflash) { // the draft's context, the prompt's last Q4_DRING rows, cut where a ring is captured
            int from = n == 1 && p->n - Q4_DRING > at ? p->n - Q4_DRING - at : 0;
            for (int k = 0, first = 0; k < n; first += p[k++].n) {
                if (!p[k].at) continue;
                q4_commit(first + p[k].at, from); q4_cap_ring(p[k].s, k);
                from = first + p[k].at; caps[k].s = p[k].s; caps[k].len = S[p[k].s].len + p[k].at;
            }
            q4_commit(T, from);
        } else {
            if (p->at) caps[0].s = s0, caps[0].len = S[s0].len + p->at;
            if (drafts()) rows_seq(T, s0, S[s0].len + at + 1), q4_mtp(T, q4_h(0, 0), last && !keep);
            if (drafts() && last && !keep) { const int r = T - 1; rows_seq(1, s0, 0); q4_hcopy(1, 1, q4_h(1, 0), q4_hm(), &r); }
        }
        lg_ticket = gpu_submit();
        if (prev >= 0) gpu_wait(prev);
        prev = lg_ticket;
    }
    for (int k = 0; k < n; k++) {
        struct Session *s = &S[p[k].s];
        s->len += p[k].n; s->gpick = 1; s->draft = drafts() && !s->exact && !q4_dflash;
        s->lg = n == 1 && !s->draft ? 0 : -1; // the head ran on the last row alone
    }
    return 0;
}
int lisa_append(int s, const int *tok, int n) { return n <= 0 ? 0 : run_prompts(1, &(LisaPrompt){s, tok, n, 0}); }

int lisa_take_capture(int s, void **data, size_t *bytes) {
    *data = NULL; *bytes = 0;
    ENTRY(-1)
    for (int k = 0; k < LANES; k++) {
        if (caps[k].s != s) continue;
        caps[k].s = -1;
        if (!caps[k].data) return stash(s, k + 1, caps[k].len, data, bytes);
        *data = caps[k].data; *bytes = caps[k].bytes; caps[k].data = NULL;
        return 0;
    }
    return fail("no capture pending for session %d", s);
}
// A state is captured inside the forward, as Splash's prefill captures a replay point, a head or a checkpoint inside its
// chunk, where the forward is one of a prompt's (more than Q4_VROWS rows, at most prompt_rows), at least 3 rows in, its
// position a whole block of the indexer. Otherwise lisa_append_at takes two appends with the state kept between them.
static int inside(int s, int n, int at) { return n > Q4_VROWS && n <= prompt_rows && at >= 3 && (S[s].len + at) % 4 == 0; }
int lisa_append_at(int s, const int *tok, int n, int at, void **data, size_t *bytes) {
    if (data) *data = NULL, *bytes = 0;
    drop_captures(); // an untaken capture is gone
    if (at <= 0 || at >= n) return fail("no capture row %d in %d tokens", at, n);
    if (inside(s, n, at)) { if (run_prompts(1, &(LisaPrompt){s, tok, n, at})) return -1; }
    else {
        if (lisa_append(s, tok, at) || lisa_stash(s, &caps[0].data, &caps[0].bytes)) return -1;
        caps[0].s = s;
        if (lisa_append(s, tok + at, n - at)) return -1;
    }
    return data ? lisa_take_capture(s, data, bytes) : 0;
}
int lisa_joins(int s, int n, int at) {
    const int len = S[s].len;
    return q4_dflash && !S[s].exact && S[s].until <= len + n && n > Q4_VROWS && n <= prompt_rows && len + n <= 2048 && (!at || inside(s, n, at));
}
int lisa_append_joined(int n, const LisaPrompt *p) {
    int T = 0;
    if (n < 1 || n > LANES) return fail("%d prompts in one forward (%d at most)", n, LANES);
    for (int k = 0; k < n; k++) {
        if (!lisa_joins(p[k].s, p[k].n, p[k].at) || p[k].at < 0 || p[k].at >= p[k].n || (T += p[k].n) > prompt_rows) return fail("session %d's prompt does not join others", p[k].s);
        for (int i = 0; i < k; i++) if (p[i].s == p[k].s) return fail("session %d twice in one forward", p[k].s);
    }
    drop_captures();
    return run_prompts(n, p);
}
