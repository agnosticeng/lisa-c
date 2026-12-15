// lisa-core: Qwen 4's forwards: the trunk, the head and the MTP block (qwen4.h).
#include "model.h"

// The blocks on the residual G.res for the rows of the row table (layer 40 is the MTP block): Splash's decode step
// (layer_sp) up to QD rows, its prefill step (layer) above.
static void layer_sp(int l, int T) {
    Layer *L = &Ls[l];
    if (l == 1) { sp_flush(G.res, T); ple(T); }
    sp_mix(G.res, L->an, L->adi, L->au, T, 0);
    if (q4_dflash) for (int k = 0; k < DL; k++) // the draft's hidden rows: the mixer input of the layer after each of dtl
        if (l == dtl[k] + 1) RUN("dcap", 0, T, 1, 256, .p = {G.mixb, G.dcap}, .i = {k});
    if (L->rec) {
        Ten *fw[2] = {L->qkvz, L->ba}; const int fo[2] = {0, 12288};
        sp_fused(2, fw, T, G.mixb, G.qkvz, 12544, fo, 0); // Splash's packed rows (bf16, 12544 a row)
        gdn_decode(L->idx, ga(L->sn));
        sp_proj('a', L->so, T, G.goh, G.brb, 0, D, 0, 0);
        spb = 1;
    } else {
        // the indexer, then q|k|v in one dispatch (Splash's packed rows, bf16, 9216 a row), then the attention
        const int sparse = kv_dqsa(L, L->idx, T);
        Ten *fw[3] = {L->q, L->k, L->v}; const int fo[3] = {0, 8192, 8704};
        sp_fused(3, fw, T, G.mixb, G.qkvz, 9216, fo, 0);
        kv_datt(L, L->idx, T, sparse);
        sp_proj('a', L->o, T, G.goh, G.brb, 0, D, 0, 0);
        spb = 1;
    }
    sp_mix(G.res, L->fn, L->fdi, L->fu, T, 0);
    sp_moe(L, T);
}
// One block on the residual G.res: QD rows or fewer as Splash's decode step (layer_sp); a prompt chunk's as its
// prefill step (Qwen4ExpTarget::addPrefillLayer), on the same helpers, whose projections take the decode tiles up to 64
// rows and the prefill tile past them (sp_proj), with the mixers' prompt forms (GDN::addPrefill, the QSA indexer's
// and the attention's prompt kernels). A block output stays pending (spb) until the next hyper norm combines it.
static void layer(int l, int T) {
    if (DSTEP(T)) { layer_sp(l, T); return; }
    if (q4_tree || q4_verifying) die("a verify forward of %d rows (%d at most)", T, QD);
    Layer *L = &Ls[l];
    if (l == 1) { sp_flush(G.res, T); ple(T); } // the per-layer embeddings read the streams whole (defersCombine)
    sp_mix(G.res, L->an, L->adi, L->au, T, 0);
    if (q4_dflash) for (int k = 0; k < DL; k++) // the draft's hidden rows: the mixer input of the layer after each of dtl
        if (l == dtl[k] + 1) RUN("dcap", 0, T, 1, 256, .p = {G.mixb, G.dcap}, .i = {k});
    if (L->rec) {
        Ten *fw[2] = {L->qkvz, L->ba}; const int fo[2] = {0, 12288};
        sp_fused(2, fw, T, G.mixb, G.qkvz, 12544, fo, 0); // Splash's packed rows (bf16, 12544 a row)
        for (int k = 0; k < nlane; k++) gdn_prefill(lane_s[k], L->idx, ga(L->sn), lane_f[k], lane_n[k], q4_cap[k], G.cap + k * capb);
        sp_proj('a', L->so, T, G.goh, G.brb, 0, D, 0, 0);
    } else {
        // the indexer (encoded first, as Splash's prefill mixer takes it), then q|k|v as Splash's packed rows (bf16, 9216
        // a row), then the attention into G.goh
        const int sparse = kv_pqsa(L, L->idx, T);
        Ten *fw[3] = {L->q, L->k, L->v}; const int fo[3] = {0, 8192, 8704};
        sp_fused(3, fw, T, G.mixb, G.qkvz, 9216, fo, 0);
        kv_patt(L, L->idx, T, sparse);
        sp_proj('a', L->o, T, G.goh, G.brb, 0, D, 0, 0);
    }
    spb = 1;
    sp_mix(G.res, L->fn, L->fdi, L->fu, T, 0);
    sp_moe(L, T);
}
// Head on rows of a residual over the first nv tokens: final mix, output projection, picks (i1: into tokens after table
// row t + i2): the target's by its sessions' samplers (pick), the drafts' greedy (argmax). Logits rows keep the stride NV.
static void head(uint64_t res, Ten *n, Ten *d, Ten *u, int T, int out, int row0, int nv) {
    Ten w = *tout; w.ne[1] = nv; // the first nv rows of the output projection
    sp_mix(res, n, d, u, T, 1); // Splash's head (addHead): the final mix, then the vocabulary projection on the decode
    for (int r = 0; r < T; r += 64) // tiles, 64 rows at a time
        sp_proj('f', &w, T - r < 64 ? T - r : 64, G.mixb + (uint64_t)r * D * 2, G.lg + (uint64_t)r * NV * 4, 0, NV, 0, 0);
    // greedy sessions alone: the pick sharded over the GPU, as Splash's greedy lanes (pickg, pickr)
    int greedy = T <= QS;
    for (int i = 0; i < 64 && greedy; i++) greedy = ((const float *)host(G.smp))[i * 8] <= 0;
    if (nv == NV && greedy) {
        RUN("pickg", 0, 16, T, 256, .p = {G.lg, 0, G.smp, G.pkv, G.pki}, .i = {nv, 0, row0, NV, Q4_EOS, Q4_EOT});
        RUN("pickr", 0, T, 1, 32, .p = {0, out == 3 ? G.vout : G.tok, G.smp, G.pkv, G.pki}, .i = {nv, out != 3, row0, NV});
    } else if (nv == NV) RUN("pick", 0, T, 1, 1024, .p = {G.lg, out == 3 ? G.vout : G.tok, G.smp, out == 3 && q4_dchild ? G.ttr + 8 * TTR_L * 4 : 0}, .i = {nv, out != 3, row0, NV, Q4_EOS, Q4_EOT});
    else RUN("argmax", 0, T, 1, 1024, .p = {G.lg, out == 3 ? G.vout : G.tok}, .i = {nv, out != 3, row0, NV}); // drafts: greedy
}
void q4_forward(int T, int out) {
    sp_step = DSTEP(T);
    if (DSTEP(T)) gdn_lanes(T, 1);
    else { // a prompt, or several sessions' joined, each one's rows in a run: their whole states first
        const int *r = host(rows_addr());
        nlane = 0;
        for (int t = 0; t < T; t++) {
            if (!t || r[2 * t] != r[2 * t - 2]) {
                if (nlane == 8) die("a prompt forward of more than 8 sessions");
                lane_s[nlane] = r[2 * t]; lane_f[nlane] = t; lane_n[nlane++] = 0;
            }
            lane_n[nlane - 1]++;
        }
        for (int k = 0; k < nlane; k++) gdn_fold(lane_s[k]);
    }
    kv_start(0, T);
    RUN("embed", temb->ty, T, 1, 64, .p = {ga(temb), G.tok, G.res}, .i = {0, rowb(temb)});
    chk("hc_init", G.res, T * 4 * D);
    for (int l = 0; l < NL; l++) layer(l, T);
    kv_end(0, T);
    for (int k = 0; k < nlane; k++) { // the cells the forward wrote; a decode step's rows on the tape, their path pending
        const int s = lane_s[k];
        gph[s] ^= 1; glf[s] = lane_f[k];
        if (!DSTEP(T)) { gpend[s] = 0; continue; }
        gtp[s] ^= 1;
        if (vn) gtree[s] = 1, glane[s] = (uint8_t)k; else gpend[s] = (2u << (lane_n[k] - 1)) - 1;
    }
    if (!out || (out == 1 && T > 1)) sp_flush(G.res, T); // the last block's output into the streams where no head's norm adds it
    // each session's last row alone (a decode step's: the last row)
    for (int k = DSTEP(T) ? nlane - 1 : 0; out == 1 && k < nlane; k++) {
        const int t = lane_f[k] + lane_n[k] - 1;
        head(G.res + (uint64_t)t * 4 * D * 4, hn, hd, hu, 1, 1, t, NV);
    }
    if (out >= 2) head(G.res, hn, hd, hu, T, out, 0, NV);
}
void q4_mtp(int T, uint64_t h, int out) {
    RUN("embed", temb->ty, T, 1, 64, .p = {ga(temb), G.tok, G.xn}, .i = {0, rowb(temb)});
    RUN("rms", 0, T * 4, 1, 128, .p = {h, G.cat + D * 4, ga(mhnorm)}, .i = {D, 4, 2 * D}, .f = {eps});
    RUN("rms", 0, T * 4, 1, 128, .p = {G.xn, G.cat, ga(menorm)}, .i = {D, 1, 2 * D}, .f = {eps});
    for (int r = 0; r < T * 4; r += 64) { // its bf16 rows on Splash's decode tiles, 64 at a time
        const int n = T * 4 - r < 64 ? T * 4 - r : 64;
        RUN("tobf", 0, (n + 15) & ~15, 1, 256, .p = {G.cat + (uint64_t)r * 2 * D * 4, G.catb}, .i = {2 * D, 2 * D, n});
        sp_proj('f', meh, n, G.catb, G.mres + (uint64_t)r * D * 4, 0, D, 0, 0);
    }
    uint64_t r = G.res; G.res = G.mres;
    sp_step = DSTEP(T);
    kv_start(1, T);
    sp_flush(r, T); layer(NL, T);
    kv_end(1, T);
    if (!out || (out == 1 && T > 1)) sp_flush(G.mres, T);
    G.res = r;
    if (out == 1) head(G.mres + (T - 1) * 4 * D * 4ull, mhn, mhd, mhu, 1, 1, T - 1, NVD);
    if (out == 2) head(G.mres, mhn, mhd, mhu, T, 2, 0, NVD);
}
void q4_mtp_head(int T, uint64_t res) { head(res, mhn, mhd, mhu, T, 2, 0, NVD); }

uint64_t q4_rowbuf(int k) { return G.hrow[k]; }
uint64_t q4_hm(void) { return G.hm; }
void q4_hcopy(int T, int mode, uint64_t x, uint64_t y, const int *ids) {
    static int slot;
    uint64_t b = G.hids + (uint64_t)(slot++ & 15) * 64 * 4; // ids regions rotate: a submission uses a few
    if (ids) memcpy(host(b), ids, sizeof(int) * T);
    RUN("hcopy", 0, T, 1, 256, .p = {x, y, b}, .i = {mode});
}
uint64_t q4_h(int mtp, int row) { return (mtp ? G.mres : G.res) + (uint64_t)row * 4 * D * 4; }
int *q4_picks(void) { return host(G.vout); }
void q4_sampler(int s, float temp, int top_k, float top_p, float min_p, uint64_t seed, int until) {
    float *e = (float *)host(G.smp) + s * 8;
    e[0] = temp; memcpy(&e[1], &top_k, 4); e[2] = top_p; e[3] = min_p;
    uint32_t lo = (uint32_t)seed, hi = (uint32_t)(seed >> 32); memcpy(&e[4], &lo, 4); memcpy(&e[5], &hi, 4); memcpy(&e[6], &until, 4); e[7] = 0;
}
float *q4_logits(int row) { return (float *)host(G.lg) + (size_t)row * NV; }
int q4_vocab(void) { return NV; }
int *q4_tokens(int s) { return host(G.tok + (uint64_t)s * sess_stride); }
