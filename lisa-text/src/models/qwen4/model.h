// lisa-text: what the Qwen 4 graph's files share: its weights, its buffers and the forward's lanes
// (each documented where it is defined).
#pragma once
#include "qwen4.h"

enum { D = 2048, NL = 40, NV = 248320, TM = Q4_ROWS }; // width, trunk blocks, vocabulary, rows per forward
// MTP drafts pick among the first NVD tokens only: half the head's weights. The byte-level BPE ids are in merge order, so
// these are the common ones (99.97% of English and code tokens, all common CJK); the target verifies every draft anyway.
enum { NVD = 131072 };
enum { QD = Q4_VROWS, QS = Q4_SROWS, MAXL = 8 }; // a decode forward's rows, a cycle's verify step's; the kernels' lanes
#define DSTEP(T) ((T) <= QD || q4_tree) // a decode step: up to QD rows, or a cycle's verify trees (up to QS)
// DFlash2 draft (q4_load with a draft): DL layers on a block of DB rows (the anchor and DB - 1 mask rows) that read the
// target's hidden rows of DL layers (dtl: the mixer input of the layer after each), kept per session for the last
// DRING positions as each layer's keys and values (the ring).
enum { DL = 5, DB = 8, DRING = 2048, DCAP = DL * D, DR = MAXL * DB }; // DR: most rows of a draft step

// The weights, by name in the files. X(field, name): a block's ("blk.<l>."), the model's, a draft layer's
// ("df.layers.<l>.", with its shape and the type lisa reads it as: 40 af4g64, 0 F32, 30 as stored) and the draft's.
#define BLOCK_WEIGHTS(X) \
    X(an, "hc_attn_norm") X(adi, "hc_attn_down_inject") X(au, "hc_attn_up") X(fn, "hc_ffn_norm") X(fdi, "hc_ffn_down_inject") X(fu, "hc_ffn_up") \
    X(gi, "ffn_gate_inp") X(gsi, "ffn_gate_inp_shexp") X(ge, "ffn_gate_exps") X(ue, "ffn_up_exps") X(de, "ffn_down_exps") \
    X(gs, "ffn_gate_shexp") X(us, "ffn_up_shexp") X(ds, "ffn_down_shexp")
#define GDN_WEIGHTS(X) X(qkvz, "attn_qkv_gate") X(ba, "ssm_beta_alpha") X(cw, "ssm_conv1d") X(sn, "ssm_norm") X(so, "ssm_out")
#define ATT_WEIGHTS(X) X(q, "attn_q") X(k, "attn_k") X(v, "attn_v") X(o, "attn_output") X(qn, "attn_q_norm") X(kn, "attn_k_norm") \
    X(ixq, "indexer.q_proj") X(ixk, "indexer.k_proj") X(ixqn, "indexer.q_norm") X(ixkn, "indexer.k_norm")
#define MODEL_WEIGHTS(X) \
    X(temb, "token_embd") X(tout, "output") X(hn, "output_hc_norm") X(hd, "output_hc_down") X(hu, "output_hc_up") X(ptab, "per_layer_token_embd") \
    X(pk, "blk.1.ple_key") X(pv, "blk.1.ple_value") X(pnk, "blk.1.ple_norm_key") X(pnq, "blk.1.ple_norm_query") X(pnc, "blk.1.ple_norm_conv") X(pcw, "blk.1.ple_conv1d") \
    X(meh, "blk.40.nextn.eh_proj") X(menorm, "blk.40.nextn.enorm") X(mhnorm, "blk.40.nextn.hnorm") \
    X(mhn, "blk.40.nextn.hc_head_norm") X(mhd, "blk.40.nextn.hc_head_down") X(mhu, "blk.40.nextn.hc_head_up")
enum { FFN = 0 }; // in a shape: the draft's intermediate size
#define DRAFT_LAYER_WEIGHTS(X) \
    X(ak, "attention_conv.kernel_projection.weight", D, 512, 40) X(ab, "attention_conv.base_kernel", D, 2, 30) \
    X(mk, "mlp_conv.kernel_projection.weight", D, 512, 40) X(mb, "mlp_conv.base_kernel", D, 2, 30) \
    X(q, "self_attn.q_proj.weight", D, D, 40) X(k, "self_attn.k_proj.weight", D, 256, 40) X(v, "self_attn.v_proj.weight", D, 256, 40) \
    X(o, "self_attn.o_proj.weight", D, D, 40) X(qn, "self_attn.q_norm.weight", 128, 1, 30) X(kn, "self_attn.k_norm.weight", 128, 1, 30) \
    X(g, "mlp.gate_proj.weight", D, FFN, 40) X(u, "mlp.up_proj.weight", D, FFN, 40) X(d, "mlp.down_proj.weight", FFN, D, 40) \
    X(in, "input_layernorm.weight", D, 1, 0) X(pn, "post_attention_layernorm.weight", D, 1, 0)
#define DRAFT_WEIGHTS(X) \
    X(fc, "fc.weight", DCAP, D, 40) X(hidden_norm, "hidden_norm.weight", D, 1, 0) X(norm, "norm.weight", D, 1, 0) \
    X(sel, "candidate_selector.hidden_projection.weight", D, 256, 40) \
    X(pred, "candidate_selector.predecessor_codebook", 256, NV, 30) X(succ, "candidate_selector.successor_codebook", 256, NV, 30)
#define FIELD(f, ...) Ten *f;
typedef struct {
    BLOCK_WEIGHTS(FIELD) GDN_WEIGHTS(FIELD) ATT_WEIGHTS(FIELD)
    Ten *dt, *ssa;  // a recurrent block's "ssm_dt.bias" and "ssm_a"
    int rec, idx;   // recurrent block, index among its kind
    uint64_t chunk; // Splash's expert chunk table (moe)
    uint64_t gib;   // the router and the shared gate as BF16 rows, when exact (0 if not)
} Layer;
typedef struct { DRAFT_LAYER_WEIGHTS(FIELD) } DLayer;
extern Layer Ls[NL + 1];
extern DLayer Dl[DL];
extern struct Weights { MODEL_WEIGHTS(FIELD) } W;
extern struct DraftWeights { DRAFT_WEIGHTS(FIELD) } Dw;
extern int dtl[DL], dffn;        // the draft's target layers, its intermediate size (0: no draft)
extern float eps, rbase, deps, dbase; // the norms' epsilon and the RoPE's base, the model's and the draft's
extern int nrec, natt;           // recurrent layers, attention layers (the MTP block's the last)

// a recurrent layer's bytes: convolution rows, state, tape (gdn_tape_layer_bytes)
enum { GC_LAYER = 3 * 8192 * 2, GR_LAYER = 32 * 16384 * 4, GT_LAYER = 461824 };
enum { PH_BYTES = 9 * 8192 * 4, RING_BYTES = DL * 2 * DRING * 128 * 2 }; // a session's PLE history; its draft ring's keys or values
enum { TTR_L = 256, TRES_L = 32, TLAB_L = 128, TCAL = 160 }; // a lane's tree, outcome, labels and estimates (two slots), in words
enum { DW_KEPT = 0, DW_TOK = 1, DW_ROW = 20, DW_MOVES = 21, DW_LEN = 22, DW_PATH = 23 }; // dwalk's outcome
enum { PROWB = 16 * 256, PRING = 4 * TM + 64 * QD }; // a row's 16 PLE table rows at most (128 values: 72 bytes in IQ4_NL, 136 in Q8_0, 256 in bf16); the ring's rows
// tokens a page; a page's bytes a layer, its index slice's; a layer's pending keys; a list's stride, lists, records
enum { KPT = 32, KPL = 33280, KPI = 2048, KPEND = 3 * 128 * 2, KSTRIDE = 8 * (512 + 1), KLISTS = TM / 8 + 16, KRECS = TM / 4 + 2 };

// The buffers. X(name, bytes, unit): bytes a unit, a unit what the load counts (load.c): ONE; FWD a row of a
// prompt forward (prompt_rows), MTP one where the MTP block is loaded, RTE a route of it, QRY an attention query row, WORK an
// attention workspace slot (kv_slots); GDN, ATT a recurrent or
// attention layer; DFT when there is a draft (DFN times its intermediate size); SLOT a capture slot, SLOTB its state's
// bytes, SLOTA its attention layers; LROW a logits row; MASK a block mask's word, SCORE a score; PAGE a page of a session's context, CTX a
// token of it and 32 more; POOL the key/value pool's bytes. Half floats where the name says bf16.
enum { ONE, FWD, MTP, RTE, QRY, WORK, GDN, ATT, DFT, DFN, SLOT, SLOTB, SLOTA, LROW, MASK, SCORE, PAGE, CTX, POOL, UNITS };
enum { XJOB_BYTES = 16 * 64 * 9 * 24, XLOG_BYTES = 8 * 64 * NL * 8 }; // experts.c
#define BUFFERS(X) \
    /* the forward: residual streams of the trunk and of the MTP block, embedding streams, a block's mixed input, packed projections, mixer output, block output (bf16), zeros */ \
    X(res, 4 * D * 4, FWD) X(mres, 4 * D * 4, MTP) X(xn, 4 * D * 4, FWD) X(mixb, D * 2, FWD) X(qkvz, 12544 * 2, FWD) X(goh, 4096 * 2, FWD) X(brb, D * 2, FWD) X(zb, D * 2, FWD) \
    /* the hyper mix: normalized streams (bf16), injection weights, the split norm's partials and counters, low rank (bf16) */ \
    X(nrm, 4 * D * 2, FWD) X(hw, TM * 4 * 4, ONE) X(hpart, 64 * 16 * 4, ONE) X(hcnt, 64 * 4, ONE) X(low, 256 * 2, FWD) \
    /* the experts: scores, routes, their weights; expert tiles, tile count, grouped routes, route rows; expert slots, slot table, scales, lane rows, a verify's; gathered rows, intermediate and output rows (bf16) */ \
    X(sco, 256 * 4, FWD) X(msel, TM * 9 * 4, ONE) X(rwt, TM * 9 * 4, ONE) X(tdesc, 3 * (TM * 9 + 256) * 4, ONE) X(tcnt, (23 + 600 * 33) * 4, ONE) X(grt, (TM * 9 + 16) * 4, ONE) X(rrow, TM * 9 * 4, ONE) \
    X(eslot, 256 * 4, ONE) X(slots, 256 * 4, ONE) X(escale, 3 * 256 * 4, ONE) X(lrows, 2 * (TM + 1) * 4, ONE) X(vlrows, 2 * MAXL * 4, ONE) \
    /* the experts a card keeps (experts_*): a decode step's routes by layer, its forwards' logs, trades */ \
    X(xpick, NL * 64 * 36, ONE) X(xlog, XLOG_BYTES, ONE) X(xjob, XJOB_BYTES, ONE) \
    X(xs, D * 2, RTE) X(inter, 512 * 2, RTE) X(eout, D * 2, RTE) \
    /* the PLE: gathered table rows (a ring), in bf16, keys, values, gated values, convolution inputs (bf16), per-row histories of a verify, hash constants */ \
    X(prow, PRING * PROWB, ONE) X(pe, D * 2, FWD) X(pkey, 4 * D * 2, FWD) X(pval, D * 2, FWD) X(pg, 4 * D * 4, FWD) X(pn, 4 * D * 2, FWD) X(psnap, QD * PH_BYTES, ONE) X(hc, 35 * 8, ONE) \
    /* Splash's GDN mixer weights in its row order (gdn_load), fold masks, a prompt's runs */ \
    X(gcw, 8192 * 4 * 2, GDN) X(gssa, 32 * 4, GDN) X(gdtb, 32 * 2, GDN) X(gmask, 64 * 4, ONE) X(gdp, (2048 * 2 + 4096 + 64) * 4, FWD) \
    /* attention and its indexer (kv_*): RoPE tables, positions, frequencies; indexer queries and keys, normed queries, pending-block keys (bf16: prompts', a decode step's), pooled blocks, scores, masks, lists; workspace, partials */ \
    X(rcos, TM * 32 * 4, ONE) X(rsin, TM * 32 * 4, ONE) X(krpos, 64 * TM * 12, ONE) X(ropf, 32 * 4, ONE) X(qh, 16 * 256 * 2, QRY) \
    X(ixr, 128 * 4, FWD) X(ixq, 512 * 4, FWD) X(qsq, 512 * 2, FWD) X(qsp, 256, FWD) X(qsk, QS * 256, ATT) X(qsb, QS * 256, ATT) \
    X(score, 4, SCORE) X(kmask, TM * 4, MASK) X(krm, QS * 4, ONE) X(klist, KLISTS * KSTRIDE * 4, ONE) X(kcnt, KLISTS * 4, ONE) X(apw, 128 * 256 * 4, WORK) X(aps, 128 * 2 * 4, WORK) \
    X(kpath, 64 * 2 * 32, ONE) X(krec, 64 * KRECS * 16, ATT) X(pool, 1, POOL) \
    /* the heads: logits, picks, each session's sampler, the greedy pick's partials; MTP: paired inputs, in bf16, residual rows of two steps, copied rows' ids */ \
    X(lg, NV * 4, LROW) X(vout, QS * 4, ONE) X(smp, GSES * 8 * 4, ONE) X(pkp, QS * 32 * 4, ONE) X(cat, 4 * 2 * D * 4, MTP) X(catb, 64 * 2 * D * 2, ONE) X(hrow, 2 * QD * 4 * D * 4, ONE) X(hids, 16 * 64 * 4, ONE) \
    /* states captured inside a prompt forward (cap_at): a GDN cell, the PLE history, the draft ring; their pending keys */ \
    X(cap, 1, SLOTB) X(capp, KPEND, SLOTA) \
    /* the draft's context: captured hidden rows, in bf16, projected, normed, in bf16, keys and values; kept rows' ids */ \
    X(dcap, TM * DCAP * 4, DFT) X(dxh, 64 * DCAP * 2, DFT) X(dcx, QS * D * 4, DFT) X(dcn, QS * D * 4, DFT) X(dhh, 64 * D * 2, DFT) X(dckv, DL * QS * 512 * 2, DFT) X(mid, QS * 4, DFT) \
    /* its block: rows, normed, in bf16, dynamic weights, convolved, in bf16, packed q|k|v, queries, keys, attention, in bf16, projected, residual, gate, gated (bf16) */ \
    X(dh, DR * D * 4, DFT) X(dn, DR * D * 4, DFT) X(dnh, DR * D * 2, DFT) X(ddy, DR * 512 * 4, DFT) X(dc, DR * D * 4, DFT) X(dch, DR * D * 2, DFT) X(dqkv, DR * 2560 * 2, DFT) X(dq, DR * D * 4, DFT) X(dk, DR * 256 * 4, DFT) \
    X(dat, DR * D * 4, DFT) X(dath, DR * D * 2, DFT) X(dpo, DR * D * 4, DFT) X(dr, DR * D * 4, DFT) X(dmi, DR * 2, DFN) X(dmih, DR * 2, DFN) X(dinv, 64 * 4, DFT) \
    /* its proposals: selector rows, candidates, their logits, the rows' log-sum-exp, shards, probabilities, edges */ \
    X(dsel, DR * 256 * 4, DFT) X(dci, DR * 16 * 4, DFT) X(dcv, DR * 16 * 4, DFT) X(dlse, DR * 4, DFT) X(dtop, DR * 32 * 34 * 4, DFT) X(dedg, MAXL * 7 * 256 * 4, DFT) \
    /* the trees: parameters, trees and their rows' children, outcomes and kept paths, moves, kept ids, estimates, lookups, labels, forced picks */ \
    X(tpar, 2 * MAXL * 4 * 4, DFT) X(ttr, (MAXL * TTR_L + QS * 40) * 4, DFT) X(tres, (MAXL * TRES_L + MAXL) * 4, DFT) X(tmv, MAXL * 32 * 4, DFT) X(tid, MAXL * 16 * 4, DFT) X(tcal, MAXL * TCAL * 4, DFT) X(tlk, MAXL * 4, DFT) X(tlab, MAXL * TLAB_L * 4, DFT) X(tforce, 4, CTX)
// A session's, sess_stride bytes after the session before's: tokens; GDN cells and tape (gdn_*); PLE history; pending
// indexer keys (two copies), page and index tables, the MTP block's (kv_*); the MTP residual row of the pending draft;
// the draft ring's keys and values.
#define SESSION_BUFFERS(X) \
    X(tok, 4, CTX) X(gst, 2 * (GC_LAYER + GR_LAYER), GDN) X(gtape, 2 * GT_LAYER, GDN) X(ph, PH_BYTES, ONE) X(kpd, 2 * KPEND, ATT) \
    X(kpt, 8, PAGE) X(kit, 8, PAGE) X(kmi, 8, PAGE) X(kmp, 8, PAGE) X(hm, 4 * D * 4, ONE) X(dK, RING_BYTES, DFT) X(dV, RING_BYTES, DFT)
#define ADDRESS(f, ...) uint64_t f;
extern struct Buffers { BUFFERS(ADDRESS) SESSION_BUFFERS(ADDRESS) } G;
extern uint64_t gcell, capb; // a GDN cell's bytes, a capture slot's

// gdn.c. The lanes of a forward: runs of one session's rows (lanes_of)
typedef struct { int s, first, n; } Lane; // session, first row, rows
extern Lane lane[MAXL]; extern int nlane;
void lanes_of(int T);
extern struct Gdn { uint8_t cell, tape, tree, lane, par[2]; uint32_t pend; int first; } gdn[GSES];
uint64_t gdn_cell(int s, int other);
uint32_t gdn_pend(int s);
void gdn_fold(int s);
void gdn_fold_now(int s);
void gdn_start(void);
void gdn_end(void);
void gdn_load(const Layer *L);
void recurrent(Layer *L, int T);

// dflash.c. A cycle's lanes where a verify runs (n, 0 outside one), each a session's tree: its rows of the forward and
// its anchor's position; the forward's rows T; cap: the most rows a lane has when the GPU lays them (0: the host did);
// rows: their row table
extern struct Verify { int n, T, cap; Lane lane[MAXL]; int anchor[MAXL]; uint64_t rows; } ver;

// ple.c
extern int ple_after;
void ple(int T);
#ifdef __linux__
void ple_warm(void); // the table into the page cache, behind the load
#endif

// qwen4.c
extern int q4_verifying; // q4_verify's forward runs

// experts.c: the experts in the card's memory follow the routes (HSA); elsewhere the GPU's memory holds them all
#ifdef __linux__
enum { EXPERT_CHUNK = 1 }; // the slots of a chunk of the table
void experts_load(int layers);
void experts_reset(void);
void experts_report(void);
void experts_hold(void);
void experts_unhold(void);
void experts_start(void);
uint64_t experts_routes(int l, int T);
void experts_routed(int l, int T);
void experts_end(int T);
#else
enum { EXPERT_CHUNK = 256 };
#define experts_reset() (void)0
#define experts_hold() (void)0
#define experts_unhold() (void)0
#define experts_start() (void)0
#define experts_routes(l, T) G.msel
#define experts_routed(l, T) (void)0
#define experts_end(T) (void)0
#endif

// blocks.c
void mix(uint64_t res, const Ten *norm, const Ten *down, const Ten *up, int T, int head);
void mix_flush(uint64_t res, int T);
void float_proj(int n, const uint64_t *w, int f32, const int *N, const uint64_t *y, int T, int to_f32);
void layer(int l, int T);

// kv.c. A forward's lanes in the trunk (0) and the MTP block (1), kept for the commit of their paths: the rows a lane
// holds at most, its first position, its last kept row
extern struct KvCommit { int n, cap; Lane lane[MAXL]; uint32_t anchor[MAXL], bound[MAXL], keep[MAXL]; uint64_t rows; } kcv[2];
extern uint32_t kv_slots; // the attention workspace's slots: lanes that do not fit it together run apart
void kv_plan(int ctx, int nsess, size_t *unit); // the units its buffers count (PAGE, MASK, SCORE, POOL)
extern size_t kv_later; // and the bytes the pool may still grow by, extent by extent
void kv_init(int nsess, size_t pool);
void kv_start(int g, int T);
void attention(Layer *L, int T);
void kv_end(int g);
void kv_commit(int g, uint64_t paths);
uint64_t kv_pend(int s, int r, int other);

// vision.c. The sessions' images: forgotten; a token's RoPE position (time, row, column);
// the current forward's image rows (into the embeddings at `to`, or only whether there are any)
int q4_image(const void *data, size_t bytes, int *tok, const char **err);
void q4_image_free(const int *tok);
int q4_images_known(int s, int len, const int *tok, int n);
void images_scan(int s, int end);
int q4_images_encode(int s, int from, int to, int first);
void images_clear(int s);
size_t vision_bytes(void); // of the card, for the tower's scratch, taken by vision_reserve at the load (HSA alone)
void vision_reserve(void);
void position(int s, int p, uint32_t to[3]);
int image_rows(int T, uint64_t to);

// snapshot.c
void copy(uint64_t from, uint64_t to, size_t bytes); // a dispatch, 16 bytes at least
void q4_clear(int s);
void q4_copy(int d, int s, int n);
int q4_stash(int s, int cap, int n, FILE *f);
int q4_unstash(int s, int n, FILE *f, int ref);
void q4_state_free(int i);
size_t q4_state_bytes(void);
int q4_state_save(int i, FILE *f);
const char *q4_identity(void);

// gdn.c: a held step's cells, tape slots and pending paths
void q4_hold(void);
void q4_unhold(void);

// load.c
int q4_load(int files, int nsess, int least, int ctx, const char *draft);
void q4_unload(void);
// What each file keeps of a load, back as it was before it (q4_unload)
void kv_reset(void), state_reset(void), ple_reset(void), gdn_reset(void), dflash_reset(void), blocks_reset(void), vision_reset(void), forward_reset(void);
extern const lisa_chat q4_chat;
