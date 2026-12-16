// lisa-text: Qwen 4's forwards: the trunk, the head and the MTP block (qwen4.h).
#include "model.h"

// The head on T rows of a residual, over the first nv tokens: the final mix, the output projection 64 rows at a time,
// the picks. The target's follow their sessions' samplers, the drafts' (nv below NV) are greedy. out 3: into q4_picks;
// else a pick goes after its row (row0 + t) in its session.
static int children; // a DFlash2 verify: its rows' children are rejection-tested (pick's p3)
static void head(uint64_t res, const Ten *n, const Ten *d, const Ten *u, int T, int out, int row0, int nv) {
    const uint64_t to = out == 3 ? G.vout : G.tok;
    const int after = out != 3;
    Ten w = *W.tout; w.ne[1] = nv;
    mix(res, n, d, u, T, 1);
    for (int r = 0; r < T; r += 64) proj('f', &w, T - r < 64 ? T - r : 64, G.mixb + (uint64_t)r * D * 2, G.lg + (uint64_t)r * NV * 4, 0, NV, 0);
    int greedy = T <= QS;
    for (int s = 0; s < GSES; s++) greedy &= ((const float *)host(G.smp))[s * 8] <= 0;
    if (nv < NV) RUN("argmax", T, 1, 1024, .p = {G.lg, to}, .i = {nv, after, row0, NV});
    else if (greedy) { // the pick sharded over the GPU, as Splash's greedy lanes
        RUN("pickg", 16, T, 256, .p = {G.lg, 0, G.smp, G.pkv, G.pki}, .i = {nv, 0, row0, NV, Q4_EOS, Q4_EOT});
        RUN("pickr", T, 1, 32, .p = {0, to, G.smp, G.pkv, G.pki}, .i = {nv, after, row0, NV});
    } else RUN("pick", T, 1, 1024, .p = {G.lg, to, G.smp, !after && children ? G.ttr + MAXL * TTR_L * 4 : 0}, .i = {nv, after, row0, NV, Q4_EOS, Q4_EOT});
}
#define RESIDUAL(res, row) ((res) + (uint64_t)(row) * 4 * D * 4)
static void embed(int T, uint64_t to) {
    RUN(key("embed %d", W.temb->ty), T, 1, 64, .p = {ga(W.temb), G.tok, to}, .i = {0, rowb(W.temb)});
    image_rows(T, to);
}

void q4_forward(int T, int out) {
    lanes_of(T);
    if (!decoding && q4_verifying) fatal("a verify forward of %d rows", T);
    gdn_start();
    kv_start(0, T);
    embed(T, G.res);
    for (int l = 0; l < NL; l++) layer(l, T);
    kv_end(0);
    gdn_end();
    if (!out || (out == 1 && T > 1)) mix_flush(G.res, T); // the last block's output, where no head's norm adds it to the streams
    for (int k = decoding ? nlane - 1 : 0; out == 1 && k < nlane; k++) { // each session's last row alone (a decode step's: the last)
        const int t = lane[k].first + lane[k].n - 1;
        head(RESIDUAL(G.res, t), W.hn, W.hd, W.hu, 1, 1, t, NV);
    }
    if (out >= 2) head(G.res, W.hn, W.hd, W.hu, T, out, 0, NV);
}
void q4_verify(int T) { children = q4_tree; q4_verifying = 1; q4_forward(T, 3); q4_verifying = 0; children = 0; }

static void mtp_head(int T, uint64_t res, int out, int row0) { head(res, W.mhn, W.mhd, W.mhu, T, out, row0, NVD); }
void q4_mtp_head(int T, uint64_t res) { mtp_head(T, res, 2, 0); }
void q4_mtp(int T, uint64_t h, int out) {
    embed(T, G.xn);
    RUN("rms", T * 4, 1, 128, .p = {h, G.cat + D * 4, ga(W.mhnorm)}, .i = {D, 4, 2 * D}, .f = {eps});
    RUN("rms", T * 4, 1, 128, .p = {G.xn, G.cat, ga(W.menorm)}, .i = {D, 1, 2 * D}, .f = {eps});
    for (int r = 0; r < T * 4; r += 64) { // the paired rows in bf16, 64 at a time
        const int n = T * 4 - r < 64 ? T * 4 - r : 64;
        RUN("tobf", (n + 15) & ~15, 1, 256, .p = {G.cat + (uint64_t)r * 2 * D * 4, G.catb}, .i = {2 * D, 2 * D, n});
        proj('f', W.meh, n, G.catb, G.mres + (uint64_t)r * D * 4, 0, D, 0);
    }
    const uint64_t trunk = G.res;
    lanes_of(T);
    kv_start(1, T);
    mix_flush(trunk, T);
    G.res = G.mres; layer(NL, T); G.res = trunk;
    kv_end(1);
    if (!out || (out == 1 && T > 1)) mix_flush(G.mres, T);
    if (out == 1) mtp_head(1, RESIDUAL(G.mres, T - 1), 1, T - 1);
    if (out == 2) mtp_head(T, G.mres, 2, 0);
}

uint64_t q4_rowbuf(int k) { return RESIDUAL(G.hrow, k * QD); }
uint64_t q4_hm(void) { return G.hm; }
uint64_t q4_h(int mtp, int row) { return RESIDUAL(mtp ? G.mres : G.res, row); }
void q4_hcopy(int T, int mode, uint64_t x, uint64_t y, const int *ids) {
    static int slot;
    const uint64_t b = G.hids + (uint64_t)(slot++ & 15) * 64 * 4; // a submission uses a few
    if (ids) memcpy(host(b), ids, sizeof(int) * T);
    RUN("hcopy", T, 1, 256, .p = {x, y, b}, .i = {mode});
}
void q4_sampler(int s, float temp, int top_k, float top_p, float min_p, uint64_t seed, int until) {
    const struct { float temp; int top_k; float top_p, min_p; uint32_t seed[2]; int until, zero; } p = {temp, top_k, top_p, min_p, {(uint32_t)seed, (uint32_t)(seed >> 32)}, until, 0};
    memcpy((char *)host(G.smp) + s * sizeof p, &p, sizeof p);
}
void q4_pick(int s, int p, int row) {
    rows_seq(1, s, p - 1);
    RUN("pick", 1, 1, 1024, .p = {G.lg + (uint64_t)row * NV * 4, G.tok, G.smp}, .i = {NV, 1, 0, NV, Q4_EOS, Q4_EOT});
}
int *q4_picks(void) { return host(G.vout); }
float *q4_logits(int row) { return (float *)host(G.lg) + (size_t)row * NV; }
int *q4_tokens(int s) { return host(at_session(G.tok, s)); }
int q4_vocab(void) { return NV; }
