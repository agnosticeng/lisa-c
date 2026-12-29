// lisa-text: Qwen 4's forwards: the trunk, the head and the MTP block (qwen4.h).
#include "model.h"

// The head on T rows of a residual, over the first nv tokens: the final mix, the output projection 64 rows at a time,
// the picks. The target's follow their sessions' samplers, the drafts' (nv below NV) are greedy. out 3: into head_picks;
// else a pick goes after its row (row0 + t) in its session.
static int children; // a DFlash2 verify: its rows' children are rejection-tested (pick's p3)
void forward_reset(void) { children = 0; }
static void head(uint64_t res, const Ten *n, const Ten *d, const Ten *u, int T, int out, int row0, int nv) {
    Ten w = *W.tout; w.ne[1] = nv;
    mix(res, n, d, u, T, 1);
    for (int r = 0; r < T; r += 64) proj('f', &w, T - r < 64 ? T - r : 64, G.mixb + (uint64_t)r * D * 2, G.lg + (uint64_t)r * NV * 4, 0, NV, 0);
    if (nv < NV) RUN("argmax", T, 1, 1024, .p = {G.lg, out == 3 ? G.vout : G.tok}, .i = {nv, out != 3, row0, NV});
    else head_pick_rows(T, out, row0, children ? G.ttr + MAXL * TTR_L * 4 : 0);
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
    experts_start();
    kv_start(0, T);
    embed(T, G.res);
    for (int l = 0; l < NL; l++) layer(l, T);
    experts_end(T);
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

const Model qwen4 = {
    .arch = "qwen4exp", .id = LISA_DEFAULT_MODEL, .chat = &q4_chat, .eos = Q4_EOS, .eot = Q4_EOT, .mtp = 1,
    .load = q4_load, .unload = q4_unload, .clear = q4_clear, .copy = q4_copy, .forward = q4_forward, .hold = q4_hold, .unhold = q4_unhold,
    .stash = q4_stash, .unstash = q4_unstash, .state_free = q4_state_free, .state_bytes = q4_state_bytes, .state_save = q4_state_save, .identity = q4_identity,
    .image = q4_image, .image_free = q4_image_free, .images_known = q4_images_known, .images_scan = images_scan, .images_encode = q4_images_encode,
};
