// lisa-text: Qwen 4's weights, its draft's and every buffer, at the load.
#include "model.h"
#include "../../../../lisa-core/src/tokenizer/tokenizer.h"
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <sys/sysctl.h>

Layer Ls[NL + 1]; DLayer Dl[DL]; struct Weights W; struct DraftWeights Dw; struct Buffers G;
float eps, rbase, deps, dbase;
int nrec, natt, dtl[DL], dffn, q4_ctx, q4_verifying, q4_dflash, q4_tree, q4_cap[MAXL];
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
static size_t layout(uint64_t base, int ctx, int nsess) {
    const int slots = nsess < MAXL ? nsess : MAXL;
    gcell = (uint64_t)nrec * (GC_LAYER + GR_LAYER);
    capb = (gcell + PH_BYTES + (q4_dflash ? 2 * RING_BYTES : 0) + 255) & ~255ull;
    size_t unit[UNITS] = {[ONE] = 1, [GDN] = (size_t)nrec, [ATT] = (size_t)natt, [DFT] = (size_t)q4_dflash, [DFN] = (size_t)dffn, [SLOTB] = slots * capb,
                          [SLOTA] = (size_t)(slots * natt), [LROW] = q4_dflash ? QS : QD, [CTX] = (size_t)ctx + 32};
    kv_plan(ctx, nsess, unit);
    pool_bytes = unit[POOL];
    alloc_base(base);
    ops_init(TM, (size_t)(q4_dflash ? 4 * DR : 1) * NV); // the splits' partials: the batched draft blocks' head rows
    for (int i = 0; i < weights; i++) {
        Ten *t = weight[i];
        const int stored = as_stored(t);
        if (t != W.ptab && (stored || t->f == draft_file)) t->to = alloc(bytes_of(t));
        if (!stored) t->img = alloc(img_bytes(t));
    }
    for (int l = 0; l <= NL; l++) {
        Ls[l].adi->inj = alloc(4 * 4 * D * 4); Ls[l].fdi->inj = alloc(4 * 4 * D * 4);
        Ls[l].chunk = alloc(9 * 8);
        if (l < NL) Ls[l].gib = alloc(257 * D * 2);
    }
    uint64_t *at = (uint64_t *)&G;
    for (int i = 0; i < COUNT(buffers); i++) *at++ = alloc(buffers[i].bytes * unit[buffers[i].unit]);
    for (int i = 0; i < COUNT(session_buffers); i++) *at++ = alloc(session_buffers[i].bytes * unit[session_buffers[i].unit]);
    sess_stride = base + alloc_used() - G.tok;
    alloc((size_t)(nsess - 1) * sess_stride);
    return alloc_used();
}
static void plan(int nsess, int ctx) { // the context, within the RAM (physical - 8 GiB) the mapped weights leave and one buffer; then the scratch
    uint64_t mem; size_t ml = sizeof mem; sysctlbyname("hw.memsize", &mem, &ml, 0, 0);
    const int files = fmap[1] && draft_file != 1 ? 2 : 1, most = (int)kvi("qwen4exp.context_length"), want = ctx ? ctx : 131072; // longer only when asked: every session reserves its whole context
    double room = (double)mem - 8.0 * (1 << 30) - (double)fsz[0] - (files > 1 ? (double)fsz[1] : 0);
    if (room > (double)gpu_max_buffer()) room = (double)gpu_max_buffer();
    int fit = ((want < most ? want : most) + 255) & ~255;
    while (fit >= 256 && (double)layout(0, fit, nsess) > room) fit -= 256;
    if (want < 256 || fit < 256 || (ctx && fit < ctx)) fatal("%d sessions of %d tokens do not fit the memory (at most %d each)", nsess, want, fit);
    q4_ctx = fit;
    layout(gpu_init((void *const *)fmap, fsz, files, layout(0, fit, nsess)), fit, nsess);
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
    if ((t->ty != 8 && t->ty != 13) || t->ne[1] != 260 || t->ne[0] != 4 * D) fatal("%s: unexpected type or shape", t->name);
    for (int i = 0; i < 4 * 4 * D; i++) {
        if (t->ty == 8) { // Q8_0: a half scale and 32 int8 a block of 32
            const uint8_t *blk = b + i / 32 * 34;
            o[i] = (float)*(const __fp16 *)blk * (float)(int8_t)blk[2 + i % 32];
            continue;
        }
        // Q5_K (the MTP block's), as Splash's GgufEmbedQ5K decodes it: (d sc) q - dmin m in one fused multiply-add
        const uint8_t *blk = b + i / 256 * 176, *sc = blk + 4;
        const int j = i % 256 / 32, l = i % 32;
        const int sv = j < 4 ? sc[j] & 63 : (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        const int mv = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        const int q = ((blk[48 + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15) | (((blk[16 + l] >> j) & 1) << 4);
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
void q4_load(const char *model, int nsess, int ctx, const char *draft) {
    const int files = gguf_open(model);
    draft_file = files;
    model_weights();
    if (draft) draft_weights(draft, files);
    plan(nsess, ctx);
    for (int l = 0; l <= NL; l++) {
        Layer *L = &Ls[l];
        injection(L->adi); injection(L->fdi);
        if (L->rec) gdn_load(L);
        if (l < NL) narrow(L);
    }
    for (int i = 0; i < weights; i++) if (weight[i]->to) store(weight[i]);
    gpu_begin(); for (int i = 0; i < weights; i++) if (weight[i]->img) img_make(weight[i]); gpu_wait(gpu_submit());
    for (int f = 0; f < files; f++) gpu_file_drop(f);
    if (draft) munmap(fmap[files], fsz[files]), fmap[files] = NULL, fsz[files] = 0;
    madvise((void *)((uintptr_t)data(W.ptab) & ~16383ull), bytes_of(W.ptab), MADV_WILLNEED); // warm the PLE table without wiring it

    for (int l = 0; l <= NL; l++) { // Splash's expert chunk table (moe_expert_chunk): one chunk, the gate's, up's and down's planes
        uint64_t *c = host(Ls[l].chunk);
        img_planes(Ls[l].ge, c); img_planes(Ls[l].ue, c + 3); img_planes(Ls[l].de, c + 6);
    }
    for (int i = 0; i < 256; i++) ((uint32_t *)host(G.slots))[i] = (uint32_t)i;
    for (int i = 0; i < 3 * 256; i++) ((float *)host(G.escale))[i] = 1.f;
    for (int t = 0; t <= TM; t++) ((uint32_t *)host(G.lrows))[2 * t + 1] = (uint32_t)t; // a lane of t rows
    for (int i = 0; i < 64 && draft; i++) ((float *)host(G.dinv))[i] = powf(dbase, -(float)i / 64); // as Splash's host computes them (RopeScaling)
    static const char *const hash[3] = {"layer_multipliers", "head_offsets", "head_vocab_sizes"}; // [3], [16], [16]
    uint64_t *h = host(G.hc), n;
    for (int i = 0; i < 3; i++) { const void *v = kva(key("qwen4exp.ple.%s", hash[i]), &n); memcpy(h, v, n * 8); h += n; }
    kv_init(nsess, pool_bytes);
    tok_init();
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
