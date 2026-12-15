// lisa-core: prompts into sessions, alone or joined, and the states captured on the way.
#include "engine.h"

// Rows [len, len + n) of session s in chunks; the MTP block reads every row too. After the last row the target's
// pick waits at tokens[len + n] and the MTP block's draft at tokens[len + n + 1].
int lisa_append(int s, const int *tok, int n) {
    dch_reset(s);
    int len = S[s].len, *tk = q4_tokens(s), prev = -1, T = 0;
    if (n <= 0) return 0;
    if (len + n + DEPTH + 4 > q4_ctx) return fail("context full (%d + %d of %d tokens)", len, n, q4_ctx);
    settle(); // the GPU may still be writing this session's draft
    lg_none();
    unfresh(s);
    memcpy(tk + len, tok, sizeof(int) * (size_t)n);
    smp_gpu(s);
    for (int i = 0; i < n; i += Q4_ROWS) {
        T = n - i < Q4_ROWS ? n - i : Q4_ROWS;
        int last = i + T == n;
        gpu_begin();
        rows_seq(T, s, len + i); q4_forward(T, last);
        if (q4_dflash) { // the draft's context: the prompt's last Q4_DRING rows
            int r0 = len + n - Q4_DRING - (len + i);
            q4_commit(T, r0 > 0 ? r0 : 0);
        } else {
            // an exact session keeps the target's logits, for the pick its client makes: the MTP block catches up but
            // drafts nothing (its head would overwrite them)
            int keep = S[s].exact;
            rows_seq(T, s, len + i + 1); q4_mtp(T, q4_h(0, 0), last && !keep);
            if (last && !keep) { int r = T - 1; rows_seq(1, s, 0); q4_hcopy(1, 1, q4_h(1, 0), q4_hm(), &r); }
        }
        int cb = gpu_submit();
        if (prev >= 0) gpu_wait(prev);
        prev = cb;
    }
    // no wait at the end: the GPU runs the queue in order, and every step or append starts with a sync
    // the head ran on the last row alone; with a DFlash2 draft, the first step drafts
    S[s].len = len + n; S[s].draft = !S[s].exact && !q4_dflash; S[s].lg = S[s].exact || q4_dflash ? 0 : -1; S[s].gpick = 1; lg_ticket = prev;
    return 0;
}

// lisa_append, and session s's state after the first `at` of the tokens as a cached state (lisa_stash's form): captured
// inside the forward, as Splash's prefill captures a replay point, a head or a checkpoint inside its chunk, where the
// forward is one of a prompt's (more than Q4_VROWS rows, at most Q4_ROWS), at is at least 3 and its position a whole
// block of the indexer (a multiple of 4). Otherwise two appends with the state kept between them.
// The captures the last prompt forward left for lisa_take_capture: slot k's session (-1: none) and its state's tokens,
// in the capture buffers, or already serialized (d) where the prompt was split at the point.
static struct { int s, len; void *d; size_t b; } caps[8] = {{-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}};
static void cap_drop(void) { for (int k = 0; k < 8; k++) { if (caps[k].d) lisa_stash_free(caps[k].d, caps[k].b); caps[k].d = NULL; caps[k].s = -1; } }
static int cap_serialize(int s, int k, int at_len, void **data, size_t *bytes) {
    settle(); // its state quantizes on the GPU
    char *p = NULL; size_t m = 0;
    FILE *f = open_memstream(&p, &m);
    if (!f) return fail("no memory for a cached state");
    Snap h = {.magic = "LISASNP1", .len = at_len, .draft = 0}; // the captured state holds no pending draft
    snprintf(h.id, sizeof h.id, "%s", q4_identity());
    memcpy(h.acc, S[s].acc, sizeof h.acc); memcpy(h.tries, S[s].tries, sizeof h.tries);
    int bad = fwrite(&h, sizeof h, 1, f) != 1 || q4_cap_snapshot(s, k, at_len, f);
    bad |= fclose(f) != 0;
    if (bad) { free(p); return fail("no memory for a cached state"); }
    *data = p; *bytes = m;
    return 0;
}
int lisa_take_capture(int s, void **data, size_t *bytes) {
    *data = NULL; *bytes = 0;
    for (int k = 0; k < 8; k++) {
        if (caps[k].s != s) continue;
        caps[k].s = -1;
        if (caps[k].d) { *data = caps[k].d; *bytes = caps[k].b; caps[k].d = NULL; return 0; }
        return cap_serialize(s, k, caps[k].len, data, bytes);
    }
    return fail("no capture pending for session %d", s);
}
// A capture row inside a forward: at least 3 rows in, its position a whole block of the indexer
static int cap_inside(int len, int at) { return at >= 3 && (len + at) % 4 == 0; }
int lisa_append_at(int s, const int *tok, int n, int at, void **data, size_t *bytes) {
    if (data) { *data = NULL; *bytes = 0; }
    cap_drop(); // an untaken capture is gone
    if (at <= 0 || at >= n) return fail("no capture row %d in %d tokens", at, n);
    const int len = S[s].len;
    if (n <= Q4_VROWS || n > Q4_ROWS || !cap_inside(len, at) || q4_tree) {
        if (lisa_append(s, tok, at)) return -1;
        if (data ? lisa_stash(s, data, bytes) : lisa_stash(s, &caps[0].d, &caps[0].b)) return -1;
        if (!data) caps[0].s = s;
        return lisa_append(s, tok + at, n - at);
    }
    dch_reset(s);
    int *tk = q4_tokens(s);
    if (len + n + DEPTH + 4 > q4_ctx) return fail("context full (%d + %d of %d tokens)", len, n, q4_ctx);
    settle();
    lg_none();
    unfresh(s);
    memcpy(tk + len, tok, sizeof(int) * (size_t)n);
    smp_gpu(s);
    gpu_begin();
    rows_seq(n, s, len);
    q4_cap[0] = at; q4_forward(n, 1); q4_cap[0] = 0;
    if (q4_dflash) { q4_commit(at, 0); q4_cap_ring(s, 0); q4_commit(n, at); } // the ring between the rows before and after
    else {
        int keep = S[s].exact;
        rows_seq(n, s, len + 1); q4_mtp(n, q4_h(0, 0), !keep);
        if (!keep) { int r = n - 1; rows_seq(1, s, 0); q4_hcopy(1, 1, q4_h(1, 0), q4_hm(), &r); }
    }
    gpu_wait(gpu_submit());
    S[s].len = len + n; S[s].draft = !S[s].exact && !q4_dflash; S[s].lg = S[s].exact || q4_dflash ? 0 : -1; S[s].gpick = 1; lg_ticket = -1;
    if (!data) { caps[0].s = s; caps[0].len = len + at; return 0; }
    return cap_serialize(s, 0, len + at, data, bytes);
}
int lisa_joins(int s, int n, int at) {
    const int len = S[s].len;
    return q4_dflash && !S[s].exact && S[s].until <= len + n && n > Q4_VROWS && n <= Q4_ROWS && len + n <= 2048 && (!at || cap_inside(len, at));
}
int lisa_append_joined(int n, const LisaPrompt *p) {
    int T = 0, rs[Q4_ROWS], rp[Q4_ROWS];
    if (n < 1 || n > 8) return fail("%d prompts in one forward (8 at most)", n);
    for (int k = 0; k < n; k++) {
        const int len = S[p[k].s].len;
        if (!lisa_joins(p[k].s, p[k].n, p[k].at) || p[k].at < 0 || p[k].at >= p[k].n || T + p[k].n > Q4_ROWS) return fail("session %d's prompt does not join others", p[k].s);
        if (len + p[k].n + DEPTH + 4 > q4_ctx) return fail("context full (%d + %d of %d tokens)", len, p[k].n, q4_ctx);
        for (int i = 0; i < k; i++) if (p[i].s == p[k].s) return fail("session %d twice in one forward", p[k].s);
        for (int t = 0; t < p[k].n; t++, T++) rs[T] = p[k].s, rp[T] = len + t;
    }
    cap_drop();
    settle();
    lg_none();
    for (int k = 0; k < n; k++) {
        dch_reset(p[k].s); unfresh(p[k].s); smp_gpu(p[k].s);
        memcpy(q4_tokens(p[k].s) + S[p[k].s].len, p[k].tok, sizeof(int) * (size_t)p[k].n);
        q4_cap[k] = p[k].at;
    }
    gpu_begin();
    rows(T, rs, rp);
    q4_forward(T, 1);
    for (int k = 0, f = 0, from = 0; k < n; f += p[k++].n) { // the draft's context, cut where a ring is captured
        q4_cap[k] = 0;
        if (p[k].at) { q4_commit(f + p[k].at, from); q4_cap_ring(p[k].s, k); from = f + p[k].at; caps[k].s = p[k].s; caps[k].len = S[p[k].s].len + p[k].at; }
        if (k == n - 1) q4_commit(T, from);
    }
    gpu_wait(gpu_submit());
    for (int k = 0; k < n; k++) { const int s = p[k].s; S[s].len += p[k].n; S[s].draft = 0; S[s].lg = -1; S[s].gpick = 1; }
    lg_ticket = -1;
    return 0;
}
