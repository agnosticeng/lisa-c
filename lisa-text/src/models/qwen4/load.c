// lisa-text: Qwen 4's weights, its draft's and every buffer, at the load.
#include "model.h"
#include <dispatch/dispatch.h>
#include <sys/mman.h>

Layer Ls[NL + 1]; DLayer Dl[DL]; struct Weights W; struct DraftWeights Dw; struct Buffers G;
float eps, rbase, deps, dbase;
int nrec, natt, dtl[DL], dffn, q4_verifying, q4_dflash, q4_tree, q4_block = 2;
uint64_t gcell, capb;

// The weights by name: each table's structure holds its tensors in the table's order.
#define NAME(f, name, ...) name,
#define SHAPE(f, name, k, n, ty) {name, k, n, ty},
static const char *const block_names[] = {BLOCK_WEIGHTS(NAME)}, *const gdn_names[] = {GDN_WEIGHTS(NAME)}, *const att_names[] = {ATT_WEIGHTS(NAME)}, *const model_names[] = {MODEL_WEIGHTS(NAME)};
typedef struct { const char *name; int k, n, ty; } Shape;
static const Shape draft_layer_shapes[] = {DRAFT_LAYER_WEIGHTS(SHAPE)}, draft_shapes[] = {DRAFT_WEIGHTS(SHAPE)};
#define COUNT(a) (int)(sizeof(a) / sizeof *(a))
static Ten *weight[2048]; static int weights; // every one lisa reads
static Ten *take(const char *prefix, const char *name, const char *suffix) {
    Ten *t = tn("%s%s%s", prefix, name, suffix);
    if (!t) fatal("missing tensor %s%s%s", prefix, name, suffix);
    return weight[weights++] = t;
}
static void take_all(Ten **to, const char *prefix, const char *const *names, int n) { while (n--) *to++ = take(prefix, *names++, ".weight"); }
static void block_drop(void) { // the MTP block's weights are not read
    int k = 0;
    for (int i = 0; i < weights; i++) if (strncmp(weight[i]->name, "blk.40.", 7)) weight[k++] = weight[i];
    weights = k;
}
static void model_weights(void) {
    static const struct { const char *key; int value; } geometry[] = {
        {"embedding_length", D}, {"block_count", NL + 1}, {"expert_count", 256}, {"hyper_connection.count", 4}, {"hyper_connection.low_rank", 256}, {"ssm.state_size", 128},
        {"attention.indexer.top_k", 2048}, {"attention.indexer.head_count", 4}, {"attention.indexer.key_length", 128}};
    for (int i = 0; i < COUNT(geometry); i++) if (kvi(key("qwen4exp.%s", geometry[i].key)) != geometry[i].value) fatal("unsupported checkpoint: its %s is not %d", geometry[i].key, geometry[i].value);
    eps = kvf("qwen4exp.attention.layer_norm_rms_epsilon"); rbase = kvf("qwen4exp.rope.freq_base");
    uint64_t n; const uint8_t *rec = kva("qwen4exp.attention.recurrent_layers", &n);
    for (int l = 0; l <= NL; l++) {
        Layer *L = &Ls[l];
        char prefix[16]; snprintf(prefix, sizeof prefix, "blk.%d.", l);
        L->rec = l < NL && rec[l]; L->idx = L->rec ? nrec++ : natt++;
        take_all(&L->an, prefix, block_names, COUNT(block_names));
        if (!L->rec) { take_all(&L->q, prefix, att_names, COUNT(att_names)); continue; }
        take_all(&L->qkvz, prefix, gdn_names, COUNT(gdn_names));
        L->dt = take(prefix, "ssm_dt", ".bias"); L->ssa = take(prefix, "ssm_a", "");
        L->qkvz->perm = 1; L->ba->perm = 2;
    }
    take_all(&W.temb, "", model_names, COUNT(model_names));
    if (!q4_block) block_drop();
}
// A DFlash2 draft for this target, as the weight file after the GGUF's: the value after a key of its config.json, and
// its tensors, BF16 of the expected shapes.
static const char *value(const char *cfg, const char *name) {
    const char *p = strstr(cfg, key("\"%s\":", name));
    if (!p) fatal("the draft's config.json has no %s", name);
    return p + strlen(name) + 3 + strspn(p + strlen(name) + 3, " [\n");
}
static void draft_take(Ten **to, const char *prefix, const Shape *s, int n) {
    for (; n--; s++) {
        Ten *t = *to++ = take(prefix, s->name, "");
        if (s->k != FFN && s->n == FFN && !dffn) dffn = (int)t->ne[1];
        if (t->ty != 30 || t->ne[0] != (s->k ? s->k : dffn) || t->ne[1] != (s->n ? s->n : dffn) || dffn % 256) fatal("the draft's %s has an unexpected type or shape", t->name);
        t->ty = s->ty; // as load stores it
    }
}
static int draft_file;
static void draft_weights(const char *id, int file) {
    static const struct { const char *key; int value; } geometry[] = {
        {"block_size", DB}, {"mask_token_id", 248077}, {"hidden_size", D}, {"num_hidden_layers", DL}, {"num_attention_heads", 16}, {"num_key_value_heads", 2},
        {"head_dim", 128}, {"conv_kernel_size", 2}, {"conv_group_size", 16}, {"selector_rank", 256}, {"selector_top_k", 16}};
    const char *cfg = st_open(draft_file = file, id);
    for (int i = 0; i < COUNT(geometry); i++) if (atoi(value(cfg, geometry[i].key)) != geometry[i].value) fatal("draft %s: its %s is not %d", id, geometry[i].key, geometry[i].value);
    if (*value(cfg, "is_causal") != 't' || *value(cfg, "final_logit_softcapping") != 'n') fatal("draft %s: not causal, or with softcapped logits", id);
    char *t = (char *)value(cfg, "target_layer_ids");
    for (int k = 0; k < DL; k++) {
        dtl[k] = (int)strtol(t, &t, 10); t += strspn(t, ", \n");
        if (dtl[k] < 0 || dtl[k] >= NL - 1 || (k && dtl[k] <= dtl[k - 1])) fatal("draft %s: target layers must ascend below %d", id, NL - 1);
    }
    deps = strtof(value(cfg, "rms_norm_eps"), NULL); dbase = strtof(value(cfg, "rope_theta"), NULL);
    for (int l = 0; l < DL; l++) {
        char prefix[24]; snprintf(prefix, sizeof prefix, "df.layers.%d.", l);
        draft_take(&Dl[l].ak, prefix, draft_layer_shapes, COUNT(draft_layer_shapes));
    }
    draft_take(&Dw.fc, "df.", draft_shapes, COUNT(draft_shapes));
    q4_dflash = 1;
}

// Where everything goes. The tiles read the quantized projections through their images alone; every other weight is
// read as stored, from a copy in the scratch, so that the weight files leave the GPU's memory after the load, but for
// the PLE table, which the host gathers from the page cache. Run first with no scratch, to size it.
#define ROW(f, bytes, unit) {bytes, unit},
static const struct { uint32_t bytes, unit; } buffers[] = {BUFFERS(ROW)}, session_buffers[] = {SESSION_BUFFERS(ROW)};
static size_t pool_bytes;
static size_t bytes_of(const Ten *t) { return (size_t)rowb(t) * t->ne[1] * t->ne[2] * t->ne[3]; }
static int as_stored(const Ten *t) { return t == W.temb || strstr(t->name, "indexer") || (t->f == draft_file && t->ty != 40) || !img_bytes(t); }
#ifdef __linux__
static int far(const Ten *t) { return t == W.temb; } // a row a token: from the machine's memory, which leaves its place to the experts
#else
static int far(const Ten *t) { (void)t; return 0; }
#endif
static size_t layout(uint64_t base, int ctx, int nsess) {
    const int slots = nsess < MAXL ? nsess : MAXL;
    gcell = (uint64_t)nrec * (GC_LAYER + GR_LAYER);
    capb = (gcell + PH_BYTES + (q4_dflash ? 2 * RING_BYTES : 0) + 255) & ~255ull;
    size_t unit[UNITS] = {[ONE] = 1, [FWD] = (size_t)prompt_rows, [MTP] = (size_t)(q4_block * prompt_rows), [RTE] = (size_t)prompt_rows * 9 + 32, [QRY] = (size_t)prompt_rows + 8, [GDN] = (size_t)nrec, [ATT] = (size_t)natt, [DFT] = (size_t)q4_dflash, [DFN] = (size_t)dffn, [SLOTB] = slots * capb,
                          [SLOTA] = (size_t)(slots * natt), [LROW] = q4_dflash ? QS : QD, [CTX] = (size_t)ctx + 32};
    kv_plan(ctx, nsess, unit);
    pool_bytes = unit[POOL];
    alloc_base(base);
    ops_init(TM, (size_t)(q4_dflash ? 4 * DR : 1) * NV); // the splits' partials: the batched draft blocks' head rows
    for (int i = 0; i < weights; i++) {
        Ten *t = weight[i];
        const int stored = as_stored(t);
        if (t != W.ptab && !far(t) && (stored || t->f == draft_file)) t->to = alloc(bytes_of(t));
    }
    for (int l = 0; l < NL + q4_block; l++) {
        Ls[l].adi->inj = alloc(4 * 4 * D * 4); Ls[l].fdi->inj = alloc(4 * 4 * D * 4);
        Ls[l].chunk = alloc(256 / EXPERT_CHUNK * 9 * 8);
        if (l < NL) Ls[l].gib = alloc(257 * D * 2);
    }
    uint64_t *at = (uint64_t *)&G;
    for (int i = 0; i < COUNT(buffers); i++) *at++ = alloc(buffers[i].bytes * unit[buffers[i].unit]);
    for (int i = 0; i < COUNT(session_buffers); i++) *at++ = alloc(session_buffers[i].bytes * unit[session_buffers[i].unit]);
    sess_stride = base + alloc_used() - G.tok;
    alloc((size_t)(nsess - 1) * sess_stride);
    return alloc_used();
}
// The images, in buffers of at most 4 GB (one for all would be past what Metal gives a Mac of 32 GB), each made from its
// part of the weight files, mapped for the GPU no longer than that: the load never holds the weights twice.
enum { WINDOW = 512 << 20 }; // the stored bytes mapped at a time
#ifdef __linux__
static const size_t PART = (size_t)160 << 20; // the parts past the card's memory go to the machine's: an expert tensor each
#else
static const size_t PART = (size_t)4 << 30;
#endif
static size_t image_of(const Ten *t) { return as_stored(t) ? 0 : (img_bytes(t) + 255) & ~255ull; }
static size_t image_bytes(void) { size_t n = 0; for (int i = 0; i < weights; i++) n += image_of(weight[i]); return n; }
// What every token reads first, then the MTP block's experts, a draft's each, then the trunk's, whose places experts.c trades: a card that cannot hold them all keeps the first
static int use_of(const Ten *t) {
    if (t->ne[2] < 2) return 0;
    for (int l = NL; l < NL + 1; l++) if (t == Ls[l].ge || t == Ls[l].ue || t == Ls[l].de) return 1;
    return 2;
}
static void by_use(void) {
    Ten *o[COUNT(weight)]; int n = 0;
    for (int u = 0; u < 3; u++) for (int i = 0; i < weights; i++) if (use_of(weight[i]) == u) o[n++] = weight[i];
    memcpy(weight, o, sizeof *o * (size_t)n);
}
static void images(void) {
    by_use();
    for (int i = 0, to; i < weights; i = to) {
        size_t n = 0; void *h;
        for (to = i; to < weights && (!n || n + image_of(weight[to]) <= PART); to++) n += image_of(weight[to]);
        uint64_t at = n ? gpu_extent(n, &h, 1) : 0;
        if (!at) fatal("cannot allocate %.1f GiB of GPU memory", (double)n / (1 << 30));
        for (; i < to; i++) if (image_of(weight[i])) weight[i]->img = at, at += image_of(weight[i]);
    }
    for (int i = 0, to; i < weights; i = to) {
        size_t n = 0;
        for (to = i; to < weights && n < WINDOW; to++) if (weight[to]->img) n += bytes_of(weight[to]);
        uint64_t window[64]; int k = 0;
        if (to - i > 64) to = i + 64;
        for (int j = i; j < to; j++) if (weight[j]->img && weight[j]->f >= 0 && !(window[k++] = gpu_mapped(data(weight[j]), bytes_of(weight[j])))) fatal("no GPU memory for %s", weight[j]->name);
        gpu_begin();
        for (int j = i, w = 0; j < to; j++) {
            Ten *t = weight[j], file = *t;
            if (!t->img) continue;
            if (t->f >= 0) t->f = -1, t->off = window[w++];
            img_make(t);
            t->f = file.f; t->off = file.off;
        }
        gpu_wait(gpu_submit());
        while (k) gpu_drop(window[--k]);
    }
}
// What the memory holds (ram_room). Each step saves more than the one before: prompts of 2048 rows a forward, of 1024, of
// 512 (2048 rows read the experts' weights once, narrower forwards more often), then no MTP block where that was left to
// the load. A step drops sessions first, down to `least` (the first step: to 4), then context, down to 32768 tokens (the
// last step: to 256). A given ctx is kept unless `least` leaves it open.
static double taken(int ctx, int nsess) { const double now = (double)layout(0, ctx, nsess); return now + (double)kv_later + (double)image_bytes() + (far(W.temb) ? (double)bytes_of(W.temb) : 0) + (double)vision_bytes(); }
static int plan(int nsess, int least, int ctx) {
    const int most = (int)kvi("qwen4exp.context_length"), want = ctx ? ctx : 131072, open = !ctx || least < nsess; // longer only when asked: every session reserves its whole context
    const int full = ((want < most ? want : most) + 255) & ~255, fair = full < 32768 ? full : 32768;
    const double room = (double)ram_room(0), one = (double)gpu_max_buffer();
    const int given = q4_block; // 2: the load's choice
    int fit = 0, n = nsess;
#define FITS(c, s) (taken(c, s) <= room && (double)layout(0, c, s) <= one)
    if (want < 256) fatal("a context of %d tokens is too short", want);
    for (int step = 0; step < 4 && !fit; step++) {
        if (step == 3 && given < 2) break;
        prompt_rows = step > 1 ? 512 : PROWS >> step; q4_block = step < 3 && given;
        if (step == 3) block_drop();
        const int few = step ? least : nsess < 4 ? nsess : least < 4 ? 4 : least;
        for (n = nsess; n >= few && !fit; n--) if (FITS(full, n)) fit = full;
        n = fit ? n + 1 : few;
        const int floor = step == 3 || (step == 2 && given < 2) ? 256 : fair;
        for (int c = full; open && !fit && c >= floor; c -= 256) if (FITS(c, n)) fit = c;
    }
    if (!fit) fatal("%d sessions of %d tokens do not fit the memory: %.1f GB, of the %.1f GB that may be used", nsess, full, taken(full, nsess) / 1e9, room / 1e9);
#ifdef __linux__ // sessions left to the load, past the eighth: only those that leave the experts their place in the card's memory
    for (const double card = (double)gpu_near_room() - (double)image_bytes() - (double)vision_bytes(); least < nsess && n > 8 && n > least && (double)layout(0, fit, n) > card; ) n--;
#endif
    sess_ctx = fit;
    ram_left = (size_t)(room - taken(fit, n)); // before the layout that counts, the last
    void *none[4] = {0}; // the files are never whole in the GPU's memory
    layout(gpu_init(none, fsz, fmap[1] && draft_file != 1 ? 2 : 1, layout(0, fit, n)), fit, n);
    return n;
}

// The draft's weights are stored as Splash prepares them: its norms in F32, its projections
// quantized as its GgufPreparation quantizes them, 32768 values a part, to af4g64 blocks (MLX's affine 4-bit rounding in
// groups of 64): the step of the group's range over 15 taken from the edge of larger magnitude (the
// maximum at least 0), adjusted so that edge is exact and is the bias; codes rounded (halves away from zero) against the
// unrounded step and bias; step and bias stored as bf16 (Splash's FmtAffine meta: s in the low half, z in the high).
static float bf16_round(float v) { uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7fffu + (u >> 16 & 1u)) & 0xffff0000u; memcpy(&v, &u, 4); return v; }
static void bf16_af4(void *ctx, size_t blk) {
    Ten *t = ctx;
    const uint16_t *x = (const uint16_t *)data(t) + blk * 32768;
    uint8_t *o = (uint8_t *)host(t->to) + blk * 512 * 36;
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
static void store(Ten *t) { // a weight into its place in the scratch
    if (t->f == draft_file && t->ty == 40) dispatch_apply_f(((size_t)t->ne[0] * t->ne[1] + 32767) / 32768, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), t, bf16_af4);
    else if (t->f == draft_file && !t->ty) for (int i = 0; i < t->ne[0]; i++) ((uint32_t *)host(t->to))[i] = (uint32_t)((const uint16_t *)data(t))[i] << 16;
    else memcpy(host(t->to), data(t), bytes_of(t));
    t->off = t->to; t->f = -1;
}
// A hyper mix's injection weights (its down weight's rows 256 to 259) in F32, as Splash keeps them
static void injection(const Ten *t) {
    const uint8_t *b = (const uint8_t *)data(t) + 256L * rowb(t);
    float *o = host(t->inj);
    if ((t->ty != 8 && t->ty != 12 && t->ty != 13) || t->ne[1] != 260 || t->ne[0] != 4 * D) fatal("%s: unexpected type or shape", t->name);
    for (int i = 0; i < 4 * 4 * D; i++) {
        if (t->ty == 8) { // Q8_0: a half scale and 32 int8 a block of 32
            const uint8_t *blk = b + i / 32 * 34;
            o[i] = (float)*(const __fp16 *)blk * (float)(int8_t)blk[2 + i % 32];
            continue;
        }
        // Q5_K or Q4_K (the MTP block's), as Splash's GgufEmbedQ5K decodes it: (d sc) q - dmin m in one fused multiply-add
        const int five = t->ty == 13;
        const uint8_t *blk = b + i / 256 * (five ? 176 : 144), *sc = blk + 4;
        const int j = i % 256 / 32, l = i % 32;
        const int sv = j < 4 ? sc[j] & 63 : (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        const int mv = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        const int q = ((blk[(five ? 48 : 16) + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15) | (five ? ((blk[16 + l] >> j) & 1) << 4 : 0);
        o[i] = fmaf((float)*(const __fp16 *)blk * (float)sv, (float)q, -((float)*(const __fp16 *)(blk + 2) * (float)mv));
    }
}
// An F32 router of BF16 values, then its shared gate, as BF16 rows (Splash's NarrowToBfloat16); gib 0 when not exact
static void narrow(Layer *L) {
    const uint32_t *from[2] = {data(L->gi), data(L->gsi)};
    uint16_t *to = host(L->gib);
    uint32_t lost = L->gi->ty || L->gsi->ty;
    for (int i = 0; i < 257 * D; i++) { const uint32_t u = from[i >= 256 * D][i % (256 * D)]; lost |= u & 0xffff; to[i] = (uint16_t)(u >> 16); }
    if (lost) L->gib = 0;
}
int q4_load(int files, int nsess, int least, int ctx, const char *draft) {
    draft_file = files;
    model_weights();
    if (W.ptab->ty != 20 && W.ptab->ty != 8 && W.ptab->ty != 30) fatal("%s: an n-gram table of type %d; lisa reads IQ4_NL, Q8_0 and BF16", W.ptab->name, W.ptab->ty);
    if (draft) draft_weights(draft, files);
    nsess = plan(nsess, least, ctx);
    for (int l = 0; l < NL + q4_block; l++) {
        Layer *L = &Ls[l];
        injection(L->adi); injection(L->fdi);
        if (L->rec) gdn_load(L);
        if (l < NL) narrow(L);
    }
#ifdef __linux__
    void *at; if (!(W.temb->to = gpu_far(bytes_of(W.temb), &at))) fatal("no memory for %s", W.temb->name);
    vision_reserve();
#endif
    for (int i = 0; i < weights; i++) if (weight[i]->to) store(weight[i]);
    images();
    if (draft) munmap(fmap[files], fsz[files]), fmap[files] = NULL, fsz[files] = 0;
    // warm the PLE table without wiring it, where the memory the engine leaves holds it
#ifdef __linux__
    madvise(fmap[0], fsz[0], MADV_COLD); // the weights' own file, now in the GPU's memory, leaves the page cache first
    if (ram_left > bytes_of(W.ptab)) ple_warm();
    else madvise((void *)((uintptr_t)data(W.ptab) & ~4095ull), bytes_of(W.ptab), MADV_RANDOM); // read from the disk a row at a time: its neighbours are never needed
#else
    if (ram_left > bytes_of(W.ptab)) madvise((void *)((uintptr_t)data(W.ptab) & ~16383ull), bytes_of(W.ptab), MADV_WILLNEED);
#endif

#ifdef __linux__
    experts_load(NL + q4_block);
#else
    for (int l = 0; l < NL + q4_block; l++) { // Splash's expert chunk table (moe_expert_chunk): one chunk, the gate's, up's and down's planes
        uint64_t *c = host(Ls[l].chunk);
        img_planes(Ls[l].ge, c); img_planes(Ls[l].ue, c + 3); img_planes(Ls[l].de, c + 6);
    }
#endif
    for (int i = 0; i < 256; i++) ((uint32_t *)host(G.slots))[i] = (uint32_t)i;
    for (int i = 0; i < 3 * 256; i++) ((float *)host(G.escale))[i] = 1.f;
    for (int t = 0; t <= TM; t++) ((uint32_t *)host(G.lrows))[2 * t + 1] = (uint32_t)t; // a lane of t rows
    for (int i = 0; i < 64 && draft; i++) ((float *)host(G.dinv))[i] = powf(dbase, -(float)i / 64); // as Splash's host computes them (RopeScaling)
    static const char *const hash[3] = {"layer_multipliers", "head_offsets", "head_vocab_sizes"}; // [3], [16], [16]
    uint64_t *h = host(G.hc), n;
    for (int i = 0; i < 3; i++) { const void *v = kva(key("qwen4exp.ple.%s", hash[i]), &n); memcpy(h, v, n * 8); h += n; }
    kv_init(nsess, pool_bytes);
    H = (struct Head){G.tok, G.smp, G.lg, G.vout, G.pkp, NV};
    return nsess;
}

void q4_unload(void) {
    memset(Ls, 0, sizeof Ls); memset(Dl, 0, sizeof Dl); memset(&W, 0, sizeof W); memset(&Dw, 0, sizeof Dw); memset(&G, 0, sizeof G);
    eps = rbase = deps = dbase = 0;
    nrec = natt = dffn = q4_verifying = q4_dflash = q4_tree = 0; q4_block = 2; memset(dtl, 0, sizeof dtl);
    gcell = capb = 0;
    memset(weight, 0, sizeof weight); weights = 0; draft_file = 0; pool_bytes = 0;
    kv_reset(); state_reset(); ple_reset(); gdn_reset(); dflash_reset(); blocks_reset(); experts_reset(); vision_reset(); forward_reset();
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
    .image_open = "<|vision_start|>",
    .image_close = "<|vision_end|>",
};
