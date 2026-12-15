// lisa-core: Qwen 4's weights, its draft's and every buffer, at the load.
#include "model.h"
#include "../../tokenizer/tokenizer.h"
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <dispatch/dispatch.h>

Layer Ls[NL + 1];
Ten *meh, *menorm, *mhnorm, *mhn, *mhd, *mhu; // MTP block (blk.40)
Ten *temb, *tout, *hn, *hd, *hu, *pk, *pv, *pnk, *pnq, *pnc, *pcw, *ptab;
float eps, rbase;
int nrec;
int q4_dchild; // a DFlash verify: its rows' children rejection-test (pick's p3)
int q4_ctx, q4_verifying, q4_kv = 8, q4_dflash, q4_tree, q4_cap[8];
uint64_t capb; static int ncap; // a capture slot's bytes (G.cap), the slots
DLayer Dl[DL];
Ten *dfc, *dhnw, *dfnw, *dinw[DL], *dpnw[DL], *dsp, *dpc, *dsc; // context projection, norms, selector
uint64_t dhn, dfn; int dtl[DL], dslot; float deps, dbase; // dslot: the draft's weight file
// Scratch (G.u .. G.score) and session 0's buffers (G.tok ..); session s is at + s * sess_stride.
uint64_t lay[12]; // a session's parts, by offset (q4_load)
struct Buffers G;

static int nattn; // attention layers (the MTP layer's too)
int dgath; // q4_commit reads the kept rows from G.xs (gathered there)
enum { DT_N = 0, DT_TOK = 1, DT_PAR = 17, DT_DEP = 33, DT_BASE = 50, DT_GAIN = 64 }; // dtree's tree (draft/tree.metal)

// Splash's GDN mixer weights (its GgufImage: alphaBeta, convolution, headVector) in its row order, where a key head's
// value heads sit adjacent (value head h at the GGUF's (h % 2) 16 + h / 2): the images of the q|k|v|z and beta|alpha
// rows (repack's gdn_row), the convolution weights as bf16 [8192][4] (v channels by head), A as F32 and the dt bias
// as bf16 by head. Splash loads them only when bf16 holds them exactly.
static int gdn_src(int h) { return (h % 2) * 16 + h / 2; }
static uint16_t bf16_exact(float v, const char *what) {
    uint32_t u; memcpy(&u, &v, 4);
    if (u & 0xffff) die("%s is not bf16-exact", what);
    return (uint16_t)(u >> 16);
}
static void gdn_weights(void) {
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        if (!L->rec) continue;
        if (L->cw->ty || L->cw->ne[0] != 4 || L->cw->ne[1] != 8192 || L->ssa->ty || L->dt->ty || L->sn->ty || L->qkvz->ne[1] != 12288 || L->ba->ne[1] != 64)
            die("layer %d: GDN tensors of an unexpected type or shape", l);
        L->qkvz->perm = 1; L->ba->perm = 2;
        const float *cw = (const float *)(fmap[L->cw->f] + fdat[L->cw->f] + L->cw->off), *a = (const float *)(fmap[L->ssa->f] + fdat[L->ssa->f] + L->ssa->off);
        const float *dt = (const float *)(fmap[L->dt->f] + fdat[L->dt->f] + L->dt->off);
        uint16_t *c = (uint16_t *)host(G.gcw) + (size_t)L->idx * 8192 * 4, *d = (uint16_t *)host(G.gdtb) + L->idx * 32;
        float *ao = (float *)host(G.gssa) + L->idx * 32;
        for (int ch = 0; ch < 8192; ch++) {
            const int m = ch - 4096, src = ch < 4096 ? ch : 4096 + gdn_src(m / 128) * 128 + m % 128;
            for (int k = 0; k < 4; k++) c[ch * 4 + k] = bf16_exact(cw[src * 4 + k], "ssm_conv1d");
        }
        for (int h = 0; h < 32; h++) { ao[h] = a[gdn_src(h)]; d[h] = bf16_exact(dt[gdn_src(h)], "ssm_dt.bias"); }
    }
}
// The first GGUF shard out of GPU memory. After the load the tiles read the big projections (the routed experts,
// 20.7 of its 22 GB, the output head and the widest dense ones) only through their images, so the shard's other
// tensors move to scratch (about 1 GB: the token embedding, the norms, the routers, the float projections and the small
// dense ones, which some kernels still read as stored) and the file leaves the residency set: its pages go back to
// the page cache. A tensor's bytes run to the next tensor's offset in its file. apply 0: the scratch bytes it takes.
static int img_only(const Ten *t) {
    static const char *const suf[] = {".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight", ".attn_qkv_gate.weight",
                                      ".ssm_out.weight", ".attn_q.weight", ".attn_output.weight"};
    const size_t n = strlen(t->name);
    if (!strcmp(t->name, "output.weight")) return 1;
    if (strncmp(t->name, "blk.", 4)) return 0;
    for (unsigned i = 0; i < sizeof suf / sizeof *suf; i++) { const size_t l = strlen(suf[i]); if (n > l && !strcmp(t->name + n - l, suf[i])) return 1; }
    return 0;
}
static size_t relocate(int apply) {
    static size_t len[2048];
    size_t total = 0;
    Ten *t, *u;
    for (int i = 0; (t = tn_at(i)) && i < 2048; i++) {
        len[i] = 0;
        if (t->f != 0) continue;
        if (img_only(t)) { if (!img_bytes(t)) die("%s has no image", t->name); continue; }
        if (t == ptab) continue; // read by the host alone (ple_gather)
        uint64_t end = fsz[0] - fdat[0];
        for (int j = 0; (u = tn_at(j)); j++) if (u->f == 0 && u->off > t->off && u->off < end) end = u->off;
        len[i] = (size_t)(end - t->off);
        total += (len[i] + 255) & ~255ull;
    }
    if (!apply) return total;
    for (int i = 0; (t = tn_at(i)) && i < 2048; i++) {
        if (!len[i]) continue;
        const uint64_t a = alloc(len[i]);
        memcpy(host(a), fmap[0] + fdat[0] + t->off, len[i]);
        t->off = a; t->f = -1;
    }
    gpu_idle(); gpu_file_drop(0);
    // the PLE table: gathered by the host from the page cache, which this warms without wiring it
    if (ptab->f > 0) gpu_file_drop(ptab->f);
    madvise((void *)(fmap[ptab->f] + ((fdat[ptab->f] + ptab->off) & ~16383ull)), (size_t)ptab->ne[1] * 72, MADV_WILLNEED);
    return total;
}
// The value after key in a config.json text (the first number after it), or -1.
static double cnum(const char *cfg, const char *key) {
    const char *p = strstr(cfg, key);
    if (!p) return -1;
    for (p += strlen(key); *p && !(*p >= '0' && *p <= '9') && *p != '-'; p++) {}
    return *p ? strtod(p, 0) : -1;
}
// A DFlash2 draft for this target as the weight file after the GGUF's (see qwen4.h).
static void draft_load(const char *id) {
    static char cfg[1 << 16];
    if (!st_open(dslot = fmap[1] ? 2 : 1, id, "df.", cfg, sizeof cfg)) die("draft %s: no tensors", id);
    if (!cfg[0]) die("draft %s: no config.json", id);
    if (cnum(cfg, "\"block_size\"") != DB || cnum(cfg, "\"mask_token_id\"") != 248077 || cnum(cfg, "\"hidden_size\"") != D ||
        cnum(cfg, "\"num_hidden_layers\"") != DL || cnum(cfg, "\"num_attention_heads\"") != 16 || cnum(cfg, "\"num_key_value_heads\"") != 2 ||
        cnum(cfg, "\"head_dim\"") != 128 || cnum(cfg, "\"conv_kernel_size\"") != 2 || cnum(cfg, "\"conv_group_size\"") != 16 ||
        cnum(cfg, "\"selector_rank\"") != 256 || cnum(cfg, "\"selector_top_k\"") != 16 || !strstr(cfg, "\"is_causal\": true"))
        die("draft %s: not a DFlash2 draft of this geometry (block 8, 5 layers, 16 over 2 heads of 128, selector 256)", id);
    if (strstr(cfg, "\"final_logit_softcapping\": null") == NULL) die("draft %s: logit softcapping is not supported", id);
    const char *t = strstr(cfg, "\"target_layer_ids\"");
    if (!t || !(t = strchr(t, '['))) die("draft %s: no target_layer_ids", id);
    for (int k = 0; k < DL; k++) {
        while (*t && !(*t >= '0' && *t <= '9')) t++;
        dtl[k] = (int)strtol(t, (char **)&t, 10);
        if (dtl[k] < 0 || dtl[k] >= NL - 1 || (k && dtl[k] <= dtl[k - 1])) die("draft %s: target layers must ascend below %d", id, NL - 1);
    }
    deps = (float)cnum(cfg, "\"rms_norm_eps\""); dbase = (float)cnum(cfg, "\"rope_theta\"");
    if (!(deps > 0) || !(dbase > 0)) die("draft %s: no rms_norm_eps or rope_theta", id);
    // every tensor BF16 of the expected shape
#define DT(var, k, n, ...) do { if (!(var = tn(__VA_ARGS__)) || var->ty != 30 || var->ne[0] != (k) || var->ne[1] != (n)) die("draft %s: tensor %s missing or not BF16 [%d, %d]", id, #var, (int)(n), (int)(k)); } while (0)
    int I = 0;
    for (int l = 0; l < DL; l++) {
        DLayer *L = &Dl[l];
        Ten *g = tn("df.layers.%d.mlp.gate_proj.weight", l);
        if (!I && g) I = (int)g->ne[1];
        DT(L->ak, D, 512, "df.layers.%d.attention_conv.kernel_projection.weight", l); DT(L->ab, D, 2, "df.layers.%d.attention_conv.base_kernel", l);
        DT(L->mk, D, 512, "df.layers.%d.mlp_conv.kernel_projection.weight", l); DT(L->mb, D, 2, "df.layers.%d.mlp_conv.base_kernel", l);
        if (L->ab->ne[2] != 2 || L->mb->ne[2] != 2) die("draft %s: convolution kernels are not [2, 2, %d]", id, D);
        DT(L->q, D, D, "df.layers.%d.self_attn.q_proj.weight", l); DT(L->k, D, 256, "df.layers.%d.self_attn.k_proj.weight", l);
        DT(L->v, D, 256, "df.layers.%d.self_attn.v_proj.weight", l); DT(L->o, D, D, "df.layers.%d.self_attn.o_proj.weight", l);
        DT(L->qn, 128, 1, "df.layers.%d.self_attn.q_norm.weight", l); DT(L->kn, 128, 1, "df.layers.%d.self_attn.k_norm.weight", l);
        DT(L->g, D, I, "df.layers.%d.mlp.gate_proj.weight", l); DT(L->u, D, I, "df.layers.%d.mlp.up_proj.weight", l);
        DT(L->d, I, D, "df.layers.%d.mlp.down_proj.weight", l);
        DT(dinw[l], D, 1, "df.layers.%d.input_layernorm.weight", l); DT(dpnw[l], D, 1, "df.layers.%d.post_attention_layernorm.weight", l);
    }
    if (I <= 0 || I % 256) die("draft %s: bad intermediate size", id);
    DT(dfc, DCAP, D, "df.fc.weight"); DT(dhnw, D, 1, "df.hidden_norm.weight"); DT(dfnw, D, 1, "df.norm.weight");
    DT(dsp, D, 256, "df.candidate_selector.hidden_projection.weight");
    DT(dpc, 256, NV, "df.candidate_selector.predecessor_codebook"); DT(dsc, 256, NV, "df.candidate_selector.successor_codebook");
#undef DT
    q4_dflash = 1;
}
// The draft's weights move to scratch and its file is unmapped: its projections quantized (see dquant), the rest as
// stored, its norms also as F32 (for rms).
static Ten *dproj(int i) { // its projections, i < 13 * DL + 2
    DLayer *L = &Dl[i / 13 < DL ? i / 13 : 0];
    Ten *c[13] = {L->ak, L->q, L->k, L->v, L->o, L->mk, L->g, L->u, L->d, L->ab, L->mb, L->qn, L->kn};
    return i < 13 * DL ? c[i % 13] : i == 13 * DL ? dfc : i == 13 * DL + 1 ? dsp : i == 13 * DL + 2 ? dpc : dsc;
}
enum { DTEN = 13 * DL + 4 };
// A projection, kept as af4g64, Splash's 4-bit draft (its GgufPreparation gives every block projection of its drafts, the
// context projection fc and k, v included); the rest stay BF16.
static int dquant(int i) { return i < 13 * DL ? i % 13 < 9 : i < 13 * DL + 2; }
static size_t dbytes(Ten *t, int q) { return ((size_t)(q ? t->ne[0] / 64 * 36 : t->ne[0] * 2) * t->ne[1] * t->ne[2] + 255) & ~255ull; }
// 32768 values of a BF16 tensor (ctx) as af4g64 blocks, as Splash's GgufPreparation quantizes its drafts (MLX's affine
// 4-bit rounding in groups of 64): the step of the group's range over 15 taken from the edge of larger magnitude (the
// maximum at least 0), adjusted so that edge is exact and is the bias; codes rounded (halves away from zero) against the
// unrounded step and bias; step and bias stored as bf16 (Splash's FmtAffine meta: s in the low half, z in the high).
static float bf16_round(float v) { uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7fffu + (u >> 16 & 1u)) & 0xffff0000u; memcpy(&v, &u, 4); return v; }
static void bf16_af4(void *ctx, size_t blk) {
    Ten *t = ctx;
    const uint16_t *x = (const uint16_t *)(fmap[dslot] + fdat[dslot] + t->src) + blk * 32768;
    uint8_t *o = (uint8_t *)host(t->off) + blk * 512 * 36;
    size_t n = (size_t)t->ne[0] * t->ne[1] - blk * 32768;
    for (size_t b = 0; b < (n < 32768 ? n : 32768) / 64; b++, x += 64, o += 36) {
        float v[64], lo, hi;
        for (int i = 0; i < 64; i++) { uint32_t u = (uint32_t)x[i] << 16; memcpy(&v[i], &u, 4); }
        lo = hi = v[0];
        for (int i = 1; i < 64; i++) { lo = fminf(lo, v[i]); hi = fmaxf(hi, v[i]); }
        hi = fmaxf(0.f, hi);
        const int minedge = fabsf(lo) > fabsf(hi);
        float step = fmaxf((hi - lo) / 15.f, 1e-7f);
        if (!minedge) step = -step;
        const float edge = minedge ? lo : hi, q0 = roundf(edge / step);
        float off = 0;
        if (q0 != 0.f) { step = edge / q0; off = edge; }
        uint8_t c[64];
        for (int i = 0; i < 64; i++) { const float q = roundf((v[i] - off) / step); c[i] = (uint8_t)(q < 0 ? 0 : q > 15 ? 15 : q); }
        const float sb = bf16_round(step), bb = bf16_round(off);
        uint32_t us, ub; memcpy(&us, &sb, 4); memcpy(&ub, &bb, 4);
        const uint16_t hs = (uint16_t)(us >> 16), hb = (uint16_t)(ub >> 16);
        memcpy(o, &hs, 2); memcpy(o + 2, &hb, 2);
        for (int l = 0; l < 32; l++) o[4 + l] = c[l] | c[32 + l] << 4;
    }
}
static void f32_of(uint64_t y, Ten *w) {
    const uint16_t *x = (const uint16_t *)(fmap[w->f] + fdat[w->f] + w->off);
    float *o = host(y);
    for (int i = 0; i < (int)w->ne[0]; i++) { uint32_t u = (uint32_t)x[i] << 16; memcpy(&o[i], &u, 4); }
}
static void draft_move(void) {
    for (int l = 0; l < DL; l++) { Dl[l].in = alloc(D * 4); f32_of(Dl[l].in, dinw[l]); Dl[l].pn = alloc(D * 4); f32_of(Dl[l].pn, dpnw[l]); }
    dhn = alloc(D * 4); f32_of(dhn, dhnw); dfn = alloc(D * 4); f32_of(dfn, dfnw);
    for (int i = 0; i < DTEN; i++) {
        Ten *t = dproj(i);
        const int q = dquant(i);
        const uint64_t src = t->off;
        t->off = alloc(dbytes(t, q)); t->f = -1;
        if (!q) { memcpy(host(t->off), fmap[dslot] + fdat[dslot] + src, (size_t)t->ne[0] * t->ne[1] * t->ne[2] * 2); continue; }
        t->src = src; // the source while converting
        dispatch_apply_f(((size_t)t->ne[0] * t->ne[1] + 32767) / 32768, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), t, bf16_af4);
        t->src = 0; t->ty = 40;
    }
    gpu_begin(); for (int i = 0; i < DTEN; i++) if (dquant(i)) img_make(dproj(i)); gpu_wait(gpu_submit()); // the decode tiles
    munmap(fmap[dslot], fsz[dslot]); fmap[dslot] = 0; fsz[dslot] = 0;
}

void q4_load(const char *model, int nsess, int ctx, const char *draft) {
    gguf_open(model);
    if (draft) draft_load(draft);
    if (kvi("qwen4exp.embedding_length") != D || kvi("qwen4exp.block_count") != NL + 1 || kvi("qwen4exp.expert_count") != 256 ||
        kvi("qwen4exp.hyper_connection.count") != 4 || kvi("qwen4exp.hyper_connection.low_rank") != 256 || kvi("qwen4exp.ssm.state_size") != 128)
        die("unsupported checkpoint geometry");
    eps = kvf("qwen4exp.attention.layer_norm_rms_epsilon"); rbase = kvf("qwen4exp.rope.freq_base");
    if (kvi("qwen4exp.attention.indexer.top_k") != 2048 || kvi("qwen4exp.attention.indexer.head_count") != 4 || kvi("qwen4exp.attention.indexer.key_length") != 128)
        die("unsupported QSA geometry");
    uint64_t n; const uint8_t *rec = kva("qwen4exp.attention.recurrent_layers", &n);
    int nr = 0, na = 0;
    for (int l = 0; l <= NL; l++) {
        Layer *L = &Ls[l];
        L->rec = l < NL && rec[l]; L->idx = L->rec ? nr++ : na++;
#define T_(f, name) L->f = tn("blk.%d." name, l)
        T_(an, "hc_attn_norm.weight"); T_(adi, "hc_attn_down_inject.weight"); T_(au, "hc_attn_up.weight");
        T_(fn, "hc_ffn_norm.weight"); T_(fdi, "hc_ffn_down_inject.weight"); T_(fu, "hc_ffn_up.weight");
        T_(qkvz, "attn_qkv_gate.weight"); T_(ba, "ssm_beta_alpha.weight"); T_(cw, "ssm_conv1d.weight"); T_(dt, "ssm_dt.bias");
        T_(ssa, "ssm_a"); T_(sn, "ssm_norm.weight"); T_(so, "ssm_out.weight");
        T_(q, "attn_q.weight"); T_(k, "attn_k.weight"); T_(v, "attn_v.weight"); T_(o, "attn_output.weight");
        T_(qn, "attn_q_norm.weight"); T_(kn, "attn_k_norm.weight");
        T_(gi, "ffn_gate_inp.weight"); T_(gsi, "ffn_gate_inp_shexp.weight"); T_(ge, "ffn_gate_exps.weight"); T_(ue, "ffn_up_exps.weight");
        T_(de, "ffn_down_exps.weight"); T_(gs, "ffn_gate_shexp.weight"); T_(us, "ffn_up_shexp.weight"); T_(ds, "ffn_down_shexp.weight");
        T_(ixq, "indexer.q_proj.weight"); T_(ixk, "indexer.k_proj.weight"); T_(ixqn, "indexer.q_norm.weight"); T_(ixkn, "indexer.k_norm.weight");
        if (!L->adi || !L->ge || (L->rec ? !L->qkvz : !L->q || !L->ixk)) die("layer %d: missing tensors", l);
    }
    meh = tn("blk.40.nextn.eh_proj.weight"); menorm = tn("blk.40.nextn.enorm.weight"); mhnorm = tn("blk.40.nextn.hnorm.weight");
    mhn = tn("blk.40.nextn.hc_head_norm.weight"); mhd = tn("blk.40.nextn.hc_head_down.weight"); mhu = tn("blk.40.nextn.hc_head_up.weight");
    if (!meh || !mhu) die("MTP block missing");
    temb = tn("token_embd.weight"); tout = tn("output.weight");
    hn = tn("output_hc_norm.weight"); hd = tn("output_hc_down.weight"); hu = tn("output_hc_up.weight");
    pk = tn("blk.1.ple_key.weight"); pv = tn("blk.1.ple_value.weight"); pnk = tn("blk.1.ple_norm_key.weight");
    pnq = tn("blk.1.ple_norm_query.weight"); pnc = tn("blk.1.ple_norm_conv.weight"); pcw = tn("blk.1.ple_conv1d.weight");
    ptab = tn("per_layer_token_embd.weight");
    if (!ptab || !pk) die("PLE tensors missing");

    nrec = nr;
    // Splash's GGUF image of every quantized projection, for the decode matrix tile
    Ten *imt[64 * 24]; int nim = 0; size_t imb = 0;
    for (int l = 0; l <= NL; l++) {
        Layer *L = &Ls[l];
        Ten *c[] = {L->adi, L->au, L->fdi, L->fu, L->qkvz, L->ba, L->so, L->q, L->k, L->v, L->o, L->ixq, L->ixk, L->gs, L->us, L->ds, L->ge, L->ue, L->de};
        for (int i = 0; i < (int)(sizeof c / sizeof *c); i++) if (c[i] && img_bytes(c[i])) { imt[nim++] = c[i]; imb += img_bytes(c[i]); }
    }
    Ten *ch[] = {tout, hd, hu, meh, mhd, mhu, pk, pv}; // and the PLE projections, BF16 (as Splash's image of them)
    for (int i = 0; i < 8; i++) if (ch[i] && img_bytes(ch[i])) { imt[nim++] = ch[i]; imb += img_bytes(ch[i]); }
    // memory: scratch, then the sessions, within the RAM budget (physical RAM - 8 GiB) less the mapped weights
    size_t F = 4, scratch = (size_t)QS * 9 * 8192 * F + (size_t)QS * 300000 * F + (size_t)8 * 64 * 16384 * 4 + (size_t)64 * 12288 * F + (size_t)nr * (8192 * 4 * 2 + 32 * 6) + 1024 + (size_t)TM * 140000 * F + 9 * (size_t)NV * F + (66 << 20) + (size_t)(TM + 8) * 16 * 256 * 2 + (size_t)(TM / 8 + 1) * (1 + 8 * 513) * 4 + (size_t)TM * 4 * F + imb;
    scratch += (size_t)PRING * PROWB + relocate(0);
    uint64_t mem; size_t ml = sizeof mem; sysctlbyname("hw.memsize", &mem, &ml, 0, 0);
    const size_t ringb = q4_dflash ? (size_t)DL * 2 * DRING * 128 * 2 : 0;
    size_t dscr = q4_dflash ? (size_t)TM * DCAP * F + (size_t)4 * DR * NV * F + 256 + (size_t)DR * 40000 * F + (size_t)(QS - QD) * NV * F + (2 * DL + 2) * (D * F + 256) + (64 << 10) : 0;
    for (int i = 0; q4_dflash && i < DTEN; i++) {
        dscr += dbytes(dproj(i), dquant(i));
        if (dquant(i)) { Ten t = *dproj(i); t.ty = 40; dscr += img_bytes(&t); } // and its image (draft_move)
    }
    scratch += dscr;
    double avail = (double)mem - 8.0 * (1 << 30) - (double)fsz[0] - (double)(dslot == 1 ? 0 : fsz[1]) - scratch;
    if (avail > (double)gpu_max_buffer() - scratch) avail = (double)gpu_max_buffer() - scratch; // one buffer holds all
    gcell = (uint64_t)nr * (GC_LAYER + GR_LAYER);
    size_t fixed = 2 * gcell + 2 * (size_t)nr * GT_LAYER + 9 * 8192 * F + 2 * (size_t)na * KPEND + 4 * D * F + (64 << 10) + 2 * ringb;
    size_t per_tok = 4 + (size_t)na * (KPL + KPI) / KPT + 4 * 8 / KPT + 64 * F / 4; // a token's pages, table entries
    int cmax = (int)kvi("qwen4exp.context_length");
    long fit = (long)((avail / nsess - fixed) / per_tok) & ~255l;
    if (!ctx) ctx = fit < 131072 ? (int)fit : 131072; // longer only when asked: every session reserves its whole context
    if (ctx < 256 || ctx > cmax || (long)ctx > fit) die("%d sessions of %d tokens do not fit the RAM budget (at most %ld each)", nsess, ctx, fit);
    q4_ctx = ctx = (ctx + 255) & ~255;
    size_t off = 0; uint64_t *o = lay;
#define AT(i, n) (o[i] = off, off += ((size_t)(n) + 255) & ~255ull)
    AT(0, (ctx + 16) * 4); AT(1, 2 * gcell); AT(2, 2 * (size_t)nr * GT_LAYER); AT(3, 9 * 8192 * F); // 1, 2: the GDN cells and tape (gdn_*)
    // the KV (kv_*): two copies of each attention layer's pending indexer keys, the page table, the index table, the
    // MTP block's index table (and its page table, 11)
    kvR = (uint32_t)na; kvTpp = (uint32_t)(ctx + 15 + KPT - 1) / KPT;
    AT(4, 2 * (size_t)na * KPEND); AT(5, kvTpp * 8); AT(6, kvTpp * 8); AT(7, kvTpp * 8);
    AT(8, 4 * D * F); // the MTP residual row of the session's pending draft
    AT(9, ringb); AT(10, ringb); // the DFlash2 draft's keys and values
    AT(11, kvTpp * 8);
    sess_stride = off; nattn = na;
    // Splash's KV pool: extents of a multiple of 256 pages nearest 128 MiB (PagedKv extent sizing), every session's
    // context and one more's
    const size_t pb = (size_t)kvR * (KPL + KPI);
    long ep = lround((double)(128 << 20) / (double)pb / 256.0); kvE = (uint32_t)(ep < 1 ? 1 : ep) * 256;
    kvX = (uint64_t)kvE * pb;
    const uint32_t next = (uint32_t)(((size_t)(nsess + 1) * kvTpp + kvE - 1) / kvE);
    kvN = next * kvE;
    // Splash's indexer geometry (Qwen4Steps): bitmap words of the window and its scratch slack, a prefill batch of
    // scores the native window's 256 rows' scratch holds
    kvMW = (uint32_t)((ctx + 15) / 4 + 1 + 2 + 31) / 32; kvSS = kvMW * 32;
    { const uint64_t nw = (uint64_t)((cmax + 15) / 4 + 1 + 2 + 31) / 32; kvSR = (uint32_t)(256 * nw * 32 / kvSS / 8 * 8); if (kvSR < 16) kvSR = 16; }
    scratch += (size_t)kvSR * kvSS * 4 + (size_t)TM * 32 * 4 * 2 + (size_t)64 * TM * 12 + 512 + (size_t)TM * 512 * 2 + ((size_t)kvR * 16 + TM) * 256 + (size_t)kvR * 16 * 256
             + (size_t)TM * kvMW * 4 + 256 + (size_t)(TM / 8 + 16) * KSTRIDE * 4 + (size_t)(TM / 8 + 16) * 4 + (size_t)KW * 128 * 256 * 4 + (size_t)KW * 128 * 2 * 4
             + 64 * 2 * 32 + (size_t)64 * (TM / 4 + 2) * 16 * kvR + (size_t)kvR * KPEND + 20 * 256 + (size_t)next * kvX + (64 << 10);
    scratch += (12 << 20) + (size_t)(NL + 1) * 256; // Splash's decode step: its buffers and split scratch (ops_init), chunk tables
    ncap = nsess < 8 ? nsess : 8;
    capb = (gcell + lay[4] - lay[3] + 2 * (lay[10] - lay[9]) + 255) & ~255ull;
    scratch += (size_t)ncap * (capb + (size_t)kvR * KPEND) + 256; // G.cap, G.capp
    void *files[2] = {fmap[0], fmap[1]}; size_t sizes[2] = {fsz[0], fsz[1]};
    uint64_t base = gpu_init(files, sizes, fmap[1] && dslot != 1 ? 2 : 1, scratch + (size_t)nsess * sess_stride); // not the draft's file
    ops_init(base, TM);
    if (q4_dflash) sp_part_reserve((size_t)4 * DR * NV); // the batched draft blocks' head rows (draft_body)
#define AL(x, n) G.x = alloc((size_t)(n) * 4)
    G.cap = alloc((size_t)ncap * capb);
    G.gcw = alloc((size_t)nr * 8192 * 4 * 2); G.gssa = alloc((size_t)nr * 32 * 4); G.gdtb = alloc((size_t)nr * 32 * 2); G.gmask = alloc(64 * 4);
    AL(u, TM * 4 * D); AL(xs, (TM * 9 + 32) * D);
    AL(res, TM * 4 * D); AL(xn, TM * 4 * D); AL(qkvz, TM * 12288);
   
    AL(goh, TM * 4096 / 2); AL(pe, TM * D);
    // Splash's decode step (QD rows at most; its scratch: ops::MoeScratch, the grouped rows of its routes and a tile's slack)
    AL(nrm, TM * 4 * D / 2); AL(hw, TM * 4); AL(hpart, 64 * 16); AL(hcnt, 64); AL(low, TM * 256 / 2); AL(mixb, TM * D / 2); AL(brb, TM * D / 2); AL(zb, TM * D / 2);
    AL(sco, TM * 256); AL(msel, TM * 9); AL(rwt, TM * 9); AL(tdesc, 3 * (TM * 9 + 256)); AL(tcnt, 23 + 600 * 33); AL(grt, TM * 9 + 16); AL(rrow, TM * 9);
    AL(eslot, 256); AL(slots, 256); AL(escale, 3 * 256); AL(lrows, 2 * (TM + 1)); AL(vlrows, 2 * 8); AL(inter, (TM * 9 + 32) * 512 / 2); AL(eout, (TM * 9 + 32) * D / 2);
    memset(host(G.zb), 0, (size_t)TM * D * 2);
    for (int i = 0; i < 256; i++) { ((uint32_t *)host(G.slots))[i] = i; ((float *)host(G.escale))[i] = ((float *)host(G.escale))[256 + i] = ((float *)host(G.escale))[512 + i] = 1.f; }
    for (int t = 0; t <= TM; t++) { ((uint32_t *)host(G.lrows))[2 * t] = 0; ((uint32_t *)host(G.lrows))[2 * t + 1] = t; } // a lane of t rows
    AL(pkey, TM * 4 * D); AL(pval, TM * D); AL(pg, TM * 4 * D); AL(pn, TM * 4 * D);
    AL(prow, (size_t)PRING * PROWB / 4); AL(lg, (q4_dflash ? QS : QD) * NV); AL(hc, 70); AL(psnap, QS * 9 * 8192); AL(vout, QS); AL(cat, TM * 4 * 2 * D); AL(catb, 64 * D);
    AL(mres, TM * 4 * D); AL(ixr, TM * 128); AL(ixq, TM * 512); AL(score, (size_t)kvSR * kvSS); AL(qh, (TM + 8) * 16 * 256 / 2);
    AL(hrow[0], QD * 4 * D); AL(hrow[1], QD * 4 * D); AL(hids, 16 * 64); AL(gdp, TM * (2048 * 2 + 4096 + 64)); AL(smp, 8 * 64); AL(pkv, QS * 16); AL(pki, QS * 16); // each session's sampler (q4_sampler), sessions 0 to 63
    // each hyper-connection mix's injection weights (its down weight's rows 256 to 259) in F32, as Splash keeps them
    for (int l = 0; l <= NL; l++) {
        Ten *hd[2] = {Ls[l].adi, Ls[l].fdi};
        for (int k = 0; k < 2; k++) {
            Ten *t = hd[k];
            if (!t || (t->ty != 8 && t->ty != 13) || t->ne[1] != 260 || t->ne[0] != 4 * D) continue;
            const uint8_t *b = fmap[t->f] + fdat[t->f] + t->off + 256L * rowb(t);
            float *o = host(t->inj = alloc(4L * 4 * D * 4));
            for (long i = 0; i < 4L * 4 * D; i++) {
                if (t->ty == 8) { // Q8_0: a half scale and 32 int8 a block of 32
                    const uint8_t *blk = b + i / 32 * 34;
                    uint16_t h; memcpy(&h, blk, 2);
                    o[i] = (float)*(const __fp16 *)&h * (float)(int8_t)blk[2 + i % 32];
                    continue;
                }
                // Q5_K (the MTP block's), as Splash's GgufEmbedQ5K decodes it: (d sc) q - dmin m in one fused multiply-add
                const uint8_t *blk = b + i / 256 * 176, *sc = blk + 4;
                const int j = (int)(i % 256) / 32, l = (int)(i % 32);
                uint16_t hd, hm; memcpy(&hd, blk, 2); memcpy(&hm, blk + 2, 2);
                const int sv = j < 4 ? sc[j] & 63 : (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                const int mv = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                const int q = ((blk[48 + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15) | (((blk[16 + l] >> j) & 1) << 4);
                o[i] = fmaf((float)*(const __fp16 *)&hd * (float)sv, (float)q, -((float)*(const __fp16 *)&hm * (float)mv));
            }
        }
    }
    gdn_weights();
    gpu_begin(); for (int i = 0; i < nim; i++) img_make(imt[i]); gpu_wait(gpu_submit());
    for (int l = 0; l <= NL; l++) { // Splash's expert chunk table of each block (moe_expert_chunk): one chunk, gate, up, down planes
        Layer *L = &Ls[l];
        if (!L->ge || !L->ge->img || !L->ue->img || !L->de->img) continue;
        L->spck = alloc(9 * 8);
        uint64_t *c = host(L->spck);
        sp_planes(L->ge, c); sp_planes(L->ue, c + 3); sp_planes(L->de, c + 6);
    }
    for (int l = 0; l < NL; l++) { // F32 routers of BF16 values as BF16 rows (Splash's NarrowToBfloat16)
        Layer *L = &Ls[l];
        if (L->gi->ty || L->gsi->ty || L->gi->ne[0] != D || L->gi->ne[1] != 256) continue;
        const uint32_t *g = (const uint32_t *)(fmap[L->gi->f] + fdat[L->gi->f] + L->gi->off), *gs = (const uint32_t *)(fmap[L->gsi->f] + fdat[L->gsi->f] + L->gsi->off);
        int exact = 1;
        for (long i = 0; i < 256L * D && exact; i++) exact = !(g[i] & 0xFFFF);
        for (long i = 0; i < D && exact; i++) exact = !(gs[i] & 0xFFFF);
        if (!exact) continue;
        L->gib = alloc(257 * (size_t)D * 2);
        uint16_t *o = host(L->gib);
        for (long i = 0; i < 256L * D; i++) o[i] = (uint16_t)(g[i] >> 16);
        for (long i = 0; i < D; i++) o[256L * D + i] = (uint16_t)(gs[i] >> 16);
    }
    if (q4_dflash) {
        AL(dh, DR * D); AL(dn, DR * D); AL(ddy, DR * 512); AL(dc, DR * D); AL(dq, DR * D); AL(dk, DR * 256);
        AL(dat, DR * D); AL(dpo, DR * D); AL(dr, DR * D); AL(dmi, DR * Dl[0].g->ne[1]); AL(dnh, DR * D / 2); AL(dch, DR * D / 2); AL(dhh, 64 * D / 2); AL(dxh, 64 * DCAP / 2); AL(dath, DR * D / 2); AL(dmih, DR * Dl[0].g->ne[1] / 2); AL(dqkv, DR * 2560 / 2); AL(dsel, DR * 256); AL(dci, DR * 16); AL(dcv, DR * 16); AL(dlse, DR); AL(dtop, DR * 32 * 34); AL(dprob, DR);
        AL(dcap, (size_t)TM * DCAP); AL(dedg, 8 * 7 * 256); AL(mid, QS); AL(tmv, 8 * 32); AL(tid, 8 * 16); AL(ttr, 8 * TTR_L + QS * 40); AL(tres, 8 * TRES_L + 8); AL(tcal, 8 * TCAL); AL(tlk, 8); AL(tpar, 2 * 8 * 4); AL(tlab, 8 * TLAB_L); AL(tforce, q4_ctx + 32); memset(host(G.tlk), 0, 16);
        // the draft's RoPE inverse frequencies, as Splash's host computes them (RopeScaling: powf(theta, -pair / 64))
        AL(dinv, 64); for (int i = 0; i < 64; i++) ((float *)host(G.dinv))[i] = powf(dbase, -(float)i / 64);
        draft_move();
    }
    uint64_t s0 = alloc((size_t)nsess * sess_stride);
    G.tok = s0 + o[0]; G.gst = s0 + o[1]; G.gtape = s0 + o[2]; G.ph = s0 + o[3]; G.kpd = s0 + o[4]; G.kpt = s0 + o[5]; G.kit = s0 + o[6]; G.kmi = s0 + o[7]; G.hm = s0 + o[8]; G.dK = s0 + o[9]; G.dV = s0 + o[10]; G.kmp = s0 + o[11];
    AL(rcos, TM * 32); AL(rsin, TM * 32); G.krpos = alloc((size_t)64 * TM * 12); AL(ropf, 32); G.qsq = alloc((size_t)TM * 512 * 2);
    G.qsk = alloc(((size_t)kvR * QS + TM) * 256); G.qsb = alloc((size_t)kvR * QS * 256); G.kmask = alloc((size_t)TM * kvMW * 4); AL(krm, QS);
    G.klist = alloc((size_t)(TM / 8 + 16) * KSTRIDE * 4); AL(kcnt, TM / 8 + 16); G.apw = alloc((size_t)KW * 128 * 256 * 4); G.aps = alloc((size_t)KW * 128 * 2 * 4);
    G.kpath = alloc(64 * 2 * 32); G.krec = alloc((size_t)64 * (TM / 4 + 2) * 16 * kvR); G.capp = alloc((size_t)ncap * kvR * KPEND);
    for (int i = 0; i < 32; i++) ((float *)host(G.ropf))[i] = powf(rbase, -(float)i / 32); // RopeScaling rotaryInverseFrequencies
    { const uint64_t k = alloc((size_t)next * kvX + (64 << 10)), b = (k + 0xffff) & ~(uint64_t)0xffff;
      for (uint32_t e = 0; e < next; e++) kvXa[e] = b + (uint64_t)e * kvX, kvXh[e] = host(kvXa[e]);
      kvNX = next; }
    kvRef = calloc(kvN, 2); kvKey = calloc(kvN, 8); kvFree = malloc((size_t)kvN * 4); kvNF = kvN; kvCapP = kvN; kh_build();
    for (uint32_t i = 0; i < kvN; i++) kvFree[i] = kvN - 1 - i;
    for (int i = 0; i < nsess && i < GSES; i++) { kvPg[i] = malloc((size_t)kvTpp * 4); kvNp[i] = 0; }
    if (q4_kv != 8) die("Splash's KV pages are int8 (kv %d)", q4_kv);
    relocate(1);
    uint64_t *hc = host(G.hc), m; const uint8_t *a;
    a = kva("qwen4exp.ple.layer_multipliers", &m); memcpy(hc, a, 3 * 8);
    a = kva("qwen4exp.ple.head_offsets", &m); memcpy(hc + 3, a, 16 * 8);
    a = kva("qwen4exp.ple.head_vocab_sizes", &m); memcpy(hc + 19, a, 16 * 8);
    tok_init();
    const size_t plan = scratch + (size_t)nsess * sess_stride; // alloc does not check: a buffer past the plan would
    if (dbg) fprintf(stderr, "scratch: %zu of %zu bytes\n", alloc_used(), plan);
    if (alloc_used() > plan) die("the scratch plan is %zu bytes short", alloc_used() - plan); // overwrite its neighbours
}

// The chat template of the Qwen 4 GGUF, as data (see include/lisa.h).
static const char *const q4_efforts[] = {"high", "xhigh", "low", "off", NULL};
const lisa_chat q4_chat = {
    .name = "Qwen 4 35B-A3B",
    .ctx_max = 1048576,
    .start = "",
    .open = {"<|im_start|>system\n", "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_start|>tool\n"},
    .close = {"<|im_end|>\n", "<|im_end|>\n", "\n", "\n<|im_end|>\n"},
    .think_open = "<think>",
    .think_close = "</think>",
    .efforts = q4_efforts,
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
