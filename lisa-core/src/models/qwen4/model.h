// lisa-core: what the Qwen 4 graph's files share: its weights, its buffers and the forward's lanes
// (each documented where it is defined).
#pragma once
#include "qwen4.h"

enum { D = 2048, NL = 40, NV = 248320, TM = Q4_ROWS }; // width, trunk blocks, vocabulary, rows per forward
// MTP drafts pick among the first NVD tokens only: half the head's weights. The byte-level BPE ids are in merge order, so
// these are the common ones (99.97% of English and code tokens, all common CJK); the target verifies every draft anyway.
enum { NVD = 131072 };
enum { QD = Q4_VROWS, QS = Q4_SROWS };
#define DSTEP(T) ((T) <= QD || q4_tree) // a decode step (layer_sp): up to QD rows, or a cycle's verify trees (up to QS)
// A block's weights
typedef struct {
    Ten *an, *adi, *au, *fn, *fdi, *fu, *qkvz, *ba, *cw, *dt, *ssa, *sn, *so, *q, *k, *v, *o, *qn, *kn;
    Ten *gi, *gsi, *ge, *ue, *de, *gs, *us, *ds, *ixq, *ixk, *ixqn, *ixkn;
    int rec, idx; // recurrent block, index among its kind
    uint64_t spck; // Splash's expert chunk table (sp_moe)
    uint64_t gib; // the router and the shared gate as BF16 rows, when exact (0 if not)
} Layer;
// DFlash2 draft (q4_load with a draft): DL layers on a block of DB rows (the anchor and DB - 1 mask rows) that read the
// target's hidden rows of DL layers (dtl: the mixer input of the layer after each), kept per session for the last
// DRING positions as each layer's keys and values (the ring).
enum { DL = 5, DB = 8, DRING = 2048, DCAP = DL * D };
typedef struct { Ten *ak, *q, *k, *v, *o, *mk, *g, *u, *d, *ab, *mb, *qn, *kn; uint64_t in, pn; } DLayer; // in, pn: F32 norms
extern struct Buffers {
    uint64_t psnap, vout, cat, catb, mres, u, xs, res, xn, qkvz, goh, pe, pkey, pval, pg, pn, lg, hc, ixr, ixq, score, qh, hrow[2], hids, gdp, smp, pkv, pki, prow;
    uint64_t dhh, dxh, dh, dn, ddy, dc, dq, dk, dat, dpo, dr, dmi, dnh, dch, dath, dmih, dqkv, dsel, dci, dcv, dlse, dtop, dprob, dcap, dedg, tpar, tmv, tid, ttr, tres, dinv, tcal, tlk, tlab, tforce, mid; // the draft's (q4_draft, q4_commit, q4_dverify, q4_dfinish)
    uint64_t tok, gst, gtape, ph, kpd, kpt, kit, kmi, hm, dK, dV, kmp; // gst: the GDN cells, gtape: their tape (gdn_*); kpd..kmi, kmp: the KV pages' (kv_*)
    uint64_t rcos, rsin, krpos, ropf, qsq, qsk, qsb, kmask, krm, klist, kcnt, apw, aps, kpath, krec, capp; // Splash's attention and indexer scratch (kv_*)
    uint64_t gcw, gssa, gdtb, gmask; // Splash's GDN mixer weights in its row order (gdn_weights), fold masks
    // Splash's decode step (sp_*): normalized streams, mix weights, low rank, mixed rows, block output, zeros (bf16 but hw);
    // routing scores, routes, their weights; expert tiles, tile count, grouped routes, route rows, expert slots, slot table,
    // expert scales, lane rows; expert intermediate and output rows (bf16)
    uint64_t nrm, hw, hpart, hcnt, low, mixb, brb, zb, sco, msel, rwt, tdesc, tcnt, grt, rrow, eslot, slots, escale, lrows, vlrows, inter, eout;
    uint64_t cap; // a state captured inside a prompt forward (q4_cap): a GDN cell, the PLE history, then the draft ring
} G;
enum { TCAL = 160 }; // dtree's estimates (q4_dverify's cal), two slots
enum { DW_KEPT = 0, DW_TOK = 1, DW_ROW = 20, DW_MOVES = 21, DW_LEN = 22, DW_PATH = 23 }; // dwalk's outcome

// a recurrent layer's bytes: convolution rows, state, tape (gdn_tape_layer_bytes); most sessions
enum { GC_LAYER = 3 * 8192 * 2, GR_LAYER = 32 * 16384 * 4, GT_LAYER = 461824, GSES = 64 };
enum { TTR_L = 256, TRES_L = 32, TLAB_L = 128 }; // a lane's tree, outcome and labels, in words
enum { PROWB = 16 * 72, PRING = 4 * TM + 64 * QD }; // a row's 16 table rows (IQ4_NL, 128 values); the ring's rows

// tokens a page; a page's bytes a layer, its index slice's; a layer's pending keys; workspace stride and slots
enum { KPT = 32, KPL = 33280, KPI = 2048, KPEND = 3 * 128 * 2, KSTRIDE = 8 * (512 + 1), KW = 1024 };
// The lanes of the last decode forward of the trunk (0) and of the MTP block (1), for their commits
extern struct KvCommit { int n, cap, s[8], f[8]; uint32_t anc[8], keep[8]; uint64_t rows; } kcv[2];
enum { DR = 8 * DB }; // most rows of a draft step: 8 lanes

// load.c
extern Layer Ls[NL + 1];
extern Ten *meh, *menorm, *mhnorm, *mhn, *mhd, *mhu;
extern Ten *temb, *tout, *hn, *hd, *hu, *pk, *pv, *pnk, *pnq, *pnc, *pcw, *ptab;
extern float eps, rbase;
extern int nrec;
extern int q4_dchild;
extern uint64_t capb;
extern DLayer Dl[DL];
extern Ten *dfc, *dhnw, *dfnw, *dinw[DL], *dpnw[DL], *dsp, *dpc, *dsc;
extern uint64_t dhn, dfn;
extern int dtl[DL], dslot;
extern float deps, dbase;
extern uint64_t lay[12];
extern int dgath;

// gdn.c
extern uint64_t gcell;
extern uint8_t gph[GSES], gtp[GSES], gtree[GSES];
extern uint32_t gpend[GSES];
extern int glf[GSES];
extern int nlane, lane_s[8], lane_f[8], lane_n[8];
extern int vn, vls[8], vlf[8], vlr[8], vla[8];
extern uint64_t vrows_;
extern int vmax, vT;
extern int vcap;
extern uint8_t glane[GSES];
uint32_t pend_of(int s);
uint64_t gcell_at(int s, int which);
extern uint8_t kpar[GSES][2];
void gdn_fold(int s);
void gdn_fold_now(int s);
void gdn_lanes(int T, int fold);
void gdn_decode(int idx, uint64_t norm);
void gdn_prefill(int s, int idx, uint64_t norm, int f, int T, int at, uint64_t cap);

// ple.c
extern int ple_after;
void ple(int T);

// blocks.c
extern int spb;
void sp(const char *fn, const uint64_t *b, int nb, const void *p, int plen, int gx, int gy, int th);
void sp_flush(uint64_t res, int T);
void sp_mix(uint64_t res, Ten *nw, Ten *down, Ten *up, int T, int head);
void sp_float2(int n, const uint64_t *w, int wf32, const int *N, const uint64_t *y, int T, int of32);
void sp_float(uint64_t w, int wf32, int K, int N, int T, uint64_t y, int of32);
void sp_moe(Layer *L, int T);

// kv.c
extern uint32_t kvE, kvN, kvR, kvTpp, kvMW, kvSS, kvSR;
extern uint64_t kvX, kvXa[257];
extern uint8_t *kvXh[257];
extern uint32_t kvNX, kvCapP;
extern int (*kv_reclaim)(void);
extern uint64_t *kvKey;
extern uint16_t *kvRef;
extern uint32_t *kvFree, kvNF, *kvPg[GSES];
extern int kvNp[GSES];
uint64_t kv_pend(int s, int r, int par);
int kv_grp(int r);
uint8_t *kv_ext(uint32_t g);
uint32_t kh_find(uint64_t k);
void kh_ins(uint64_t k, uint32_t g);
void kh_build(void);
uint64_t kv_key(uint64_t parent, const int *tok);
void kv_slices(uint32_t g, int r, size_t *off, size_t *len);
void kv_dup(uint32_t d, uint32_t g);
uint32_t kv_take(void);
void kv_unref(uint32_t g);
void kv_put(int s, int i, uint32_t g);
void kv_need(int s, int first, int end);
void kv_drop(int s);
int kv_pqsa(Layer *L, int r, int T);
void kv_patt(Layer *L, int r, int T, int sparse);
int kv_dqsa(Layer *L, int r, int T);
void kv_datt(Layer *L, int r, int T, int sparse);
void kv_commit(int g, uint64_t paths);
void kv_start(int g, int T);
void kv_end(int g, int T);
