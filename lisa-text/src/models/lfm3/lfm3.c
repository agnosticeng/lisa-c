// lisa-text: LFM3 (GGUF lfm3): blocks of a gated short convolution, sliding attention or full attention, each followed
// by a SwiGLU, normalized before and after. The graph follows Liquid AI's and llama.cpp's (see NOTICE).
#include "../models.h"

enum { D = 2048, FF = 7680, NL = 24, NV = 128000, HEADS = 16, KVH = 4, WINDOW = 256, LC = 7, GATE = 64 }; // GATE: the gate's 16 columns, padded to a tile's
enum { NCONV = 13, NSLIDE = 5, NFULL = 6 };
enum { KPT = 128, KTILE = 2 * KVH * KPT * 128 * 2, RING = 19 }; // a tile of 128 positions: a layer's bytes; a sliding layer's tiles (lfm3.metal)
enum { CONV = (LC - 1) * D * 4, BLOCK = NSLIDE * 2 * KVH * WINDOW * 128 * 2, STATE = NCONV * CONV + BLOCK }; // a layer's state; the sliding layers' window; a snapshot's both

#define CONV_WEIGHTS(X) X(in, "shortconv.in_proj") X(out, "shortconv.out_proj") X(cw, "shortconv.conv")
#define ATT_WEIGHTS(X) X(q, "attn_q") X(k, "attn_k") X(v, "attn_v") X(gate, "attn_gate") X(o, "attn_output") X(qn, "attn_q_norm") X(kn, "attn_k_norm")
#define BLOCK_WEIGHTS(X) X(an, "attn_norm") X(apn, "post_attention_norm") X(fn, "ffn_norm") X(fpn, "post_ffw_norm") X(g, "ffn_gate") X(u, "ffn_up") X(d, "ffn_down")
#define FIELD(f, name) Ten *f;
#define NAME(f, name) name,
enum { SHORT, SLIDE, FULL }; // a layer's kind
static struct { BLOCK_WEIGHTS(FIELD) ATT_WEIGHTS(FIELD) CONV_WEIGHTS(FIELD) int kind, idx; } Ls[NL];
static Ten *temb, *onorm;
static float eps;

// The buffers. X(name, bytes): a forward's: residual, a part's input and output (bf16), its packed projections (bf16),
// queries and gates (bf16), the split sums of l3_step, turns, frequencies; logits, picks, samplers, the picks' partials;
// a captured state and one on its way. Then a session's, sess_stride bytes after the session before's: tokens,
// convolution states, the sliding layers' ring, the addresses of its pages.
enum { BLOCKS = 16 };
#define BUFFERS(X) \
    X(res, PROWS * D * 4) X(in, PROWS * D * 2) X(out, PROWS * D * 2) X(packed, PROWS * 2 * FF * 2) X(mid, PROWS * FF * 2) \
    X(qh, HEADS * PROWS * 128 * 2) X(gates, PROWS * GATE * 2) X(sums, DROWS * HEADS * BLOCKS * 132 * 4) X(turns, 2 * PROWS * 64 * 8) X(freq, 2 * 64 * 4) \
    X(lg, DROWS * NV * 4) X(picks, DROWS * 4) X(smp, GSES * 8 * 4) X(pkp, DROWS * 32 * 4) X(cap, STATE) X(moved, STATE)
#define SESSION_BUFFERS(X) X(tok, ((size_t)ctx + 32) * 4) X(conv, NCONV * CONV) X(ring, NSLIDE * RING * KTILE) X(pages, (size_t)pool.table * 8)
#define ADDRESS(f, bytes) uint64_t f;
static struct { BUFFERS(ADDRESS) SESSION_BUFFERS(ADDRESS) } G;

static Ten *weight[NL * 14 + 2]; static int weights;
static Ten *take(const char *prefix, const char *name) {
    Ten *t = tn("%s%s.weight", prefix, name);
    if (!t) fatal("missing tensor %s%s.weight", prefix, name);
    return weight[weights++] = t;
}
static void model_weights(void) {
    static const struct { const char *key; int value; } geometry[] = {
        {"embedding_length", D}, {"block_count", NL}, {"feed_forward_length", FF}, {"attention.head_count", HEADS}, {"attention.key_length", 128},
        {"attention.sliding_window", WINDOW}, {"shortconv.l_cache", LC}};
    for (size_t i = 0; i < sizeof geometry / sizeof *geometry; i++)
        if (kvi(key("lfm3.%s", geometry[i].key)) != geometry[i].value) fatal("unsupported checkpoint: its %s is not %d", geometry[i].key, geometry[i].value);
    static const char *const block[] = {BLOCK_WEIGHTS(NAME)}, *const att[] = {ATT_WEIGHTS(NAME)}, *const conv[] = {CONV_WEIGHTS(NAME)};
    uint64_t n;
    const int32_t *kvh = kva("lfm3.attention.head_count_kv", &n);
    const uint8_t *slides = kva("lfm3.attention.sliding_window_pattern", &n);
    int count[3] = {0};
    for (int l = 0; l < NL; l++) {
        char prefix[16]; snprintf(prefix, sizeof prefix, "blk.%d.", l);
        int32_t h; memcpy(&h, (const char *)kvh + 4 * l, 4);
        if (h && h != KVH) fatal("unsupported checkpoint: %d key/value heads", h);
        Ls[l].kind = !h ? SHORT : slides[l] ? SLIDE : FULL;
        Ls[l].idx = count[Ls[l].kind]++;
        Ten **to = &Ls[l].an;
        for (int i = 0; i < 7; i++) *to++ = take(prefix, block[i]);
        if (h) for (int i = 0; i < 7; i++) *to++ = take(prefix, att[i]);
        else { to = &Ls[l].in; for (int i = 0; i < 3; i++) *to++ = take(prefix, conv[i]); }
    }
    if (count[SHORT] != NCONV || count[SLIDE] != NSLIDE || count[FULL] != NFULL) fatal("unsupported checkpoint: %d, %d and %d layers of a kind", count[SHORT], count[SLIDE], count[FULL]);
    temb = take("", "token_embd"); onorm = take("", "output_norm");
    if (temb->ne[1] != NV) fatal("unsupported checkpoint: %d tokens", (int)temb->ne[1]);
    eps = kvf("lfm3.attention.layer_norm_rms_epsilon");
}

// A page of the full layers' cache: 128 positions, a tile a layer.
static Part page_part(uint32_t g, int i) { (void)i; return (Part){extent[g / pool.extent].host + (size_t)(g % pool.extent) * NFULL * KTILE, NFULL * KTILE}; }
static void page_put(int s, int i, uint32_t g) { ((uint64_t *)host(at_session(G.pages, s)))[i] = extent[g / pool.extent].at + (uint64_t)(g % pool.extent) * NFULL * KTILE; }

// Where everything goes: norms and convolutions as fp32, the projections as images. The embedding table is read in the file.
static int is_stored(const Ten *t) { return !img_bytes(t) || t->ty < 2; }
static size_t layout(uint64_t base, int ctx, int nsess) {
    pool = (struct Pool){.tokens = KPT, .parts = 1, .table = (uint32_t)(ctx + 15 + KPT - 1) / KPT, .part = page_part, .put = page_put};
    const uint32_t most = (uint32_t)(nsess + 1) * pool.table;
    pool.extent = most < 64 ? most : 64; pool.extent_bytes = (size_t)pool.extent * NFULL * KTILE;
    alloc_base(base);
    ops_init(PROWS, 0);
    for (int i = 0; i < weights; i++) {
        Ten *t = weight[i];
        if (is_stored(t)) t->to = alloc((size_t)rowb(t) * t->ne[1]);
        if (img_bytes(t) && t->ty > 1) t->img = alloc(img_bytes(t));
    }
    uint64_t *at = (uint64_t *)&G;
#define PLACE(f, bytes) *at++ = alloc(bytes);
    BUFFERS(PLACE) SESSION_BUFFERS(PLACE)
    sess_stride = base + alloc_used() - G.tok;
    alloc((size_t)(nsess - 1) * sess_stride);
    return alloc_used();
}
static void store(Ten *t) {
    float *to = host(t->to);
    if (strstr(t->name, "shortconv.conv")) { // [2048][7] to [7][2048]
        if (t->ty || t->ne[0] != LC || t->ne[1] != D) fatal("%s: unexpected type or shape", t->name);
        const float *x = data(t);
        for (int c = 0; c < D; c++) for (int k = 0; k < LC; k++) to[k * D + c] = x[c * LC + k];
    } else {
        if (t->ty) fatal("%s: not F32", t->name);
        memcpy(to, data(t), (size_t)rowb(t) * t->ne[1]);
    }
    t->off = t->to; t->f = -1;
}
static int l3_load(int files, int nsess, int least, int ctx, const char *draft) {
    if (draft) fatal("%s has no DFlash2 draft", lfm3.chat->name);
    model_weights();
    // the context: every session's pages are within the RAM the mapped weights leave, the pool growing to them as they fill
    const int most = (int)kvi("lfm3.context_length"), want = ctx ? ctx : 32768, full = ((want < most ? want : most) + 255) & ~255, open = !ctx || least < nsess;
    size_t mapped = 0, size = 0;
    for (int f = 0; f < files; f++) mapped += fsz[f];
    const size_t room = ram_room(mapped);
    int fit = full;
    for (;; fit -= 256) {
        const size_t scratch = layout(0, fit, nsess);
        size = scratch + (size_t)(nsess + 1) * pool.table * NFULL * KTILE;
        if (fit < 256 || (scratch <= gpu_max_buffer() && size <= room)) break;
        if (nsess > least) nsess--, fit = full + 256; // fewer sessions, then less context
    }
    if (want < 256 || fit < 256 || (!open && fit < full)) fatal("%d sessions of %d tokens do not fit the memory (at most %d each)", nsess, want, fit);
    ram_left = room - size;
    sess_ctx = fit;
    layout(gpu_init((void *const *)fmap, fsz, files, layout(0, fit, nsess)), fit, nsess);

    gpu_begin(); for (int i = 0; i < weights; i++) if (weight[i]->img) img_make(weight[i]); gpu_wait(gpu_submit());
    const float base[2] = {kvf("lfm3.rope.freq_base"), kvf("lfm3.rope.freq_base_swa")};
    const Ten *factors = tn("rope_freqs.weight"); // full attention turns its first pairs alone: the others' frequencies are divided away
    if (!factors || factors->ty || factors->ne[0] != 64) fatal("missing tensor rope_freqs.weight");
    for (int i = 0; i < 64; i++) for (int k = 0; k < 2; k++) ((float *)host(G.freq))[k * 64 + i] = powf(base[k], -(float)i / 64) / (k ? 1 : ((const float *)data(factors))[i]);
    for (int i = 0; i < weights; i++) if (weight[i]->to) store(weight[i]);
    for (int l = 0; l < NL; l++) if (Ls[l].kind) Ls[l].gate->ne[1] = GATE; // its image's padding rows are zeros
    const uint64_t table = gpu_mapped(data(temb), (size_t)rowb(temb) * NV);
    if (!table) fatal("no GPU memory for the embedding table");
    temb->off = table; temb->f = -1;
    for (int f = 0; f < files; f++) gpu_file_drop(f);
    H = (struct Head){G.tok, G.smp, G.lg, G.picks, G.pkp, NV};
    pages_init(nsess, 0, 0, ((uint32_t)(nsess + 1) * pool.table + pool.extent - 1) / pool.extent * pool.extent);
    return nsess;
}

// The forward's rows: one session's in order, or one of each of several
static int one;
static int at_most; // the last position
static void attention(int l, int T) {
    static const int off[3] = {0, D, D + KVH * 128};
    const int slide = Ls[l].kind == SLIDE, stride = (T + 31) & ~31, layer = slide ? 0 : Ls[l].idx * KTILE;
    const uint64_t turns = G.turns + (slide ? (uint64_t)T * 64 * 8 : 0), keys = slide ? G.ring + (uint64_t)Ls[l].idx * RING * KTILE : G.pages;
    proj_fused(3, (Ten *[]){Ls[l].q, Ls[l].k, Ls[l].v}, T, G.in, G.packed, D + 2 * KVH * 128, off);
    proj('a', Ls[l].gate, T, G.in, G.gates, 0, GATE, 0);
    RUN("l3_heads 0", T, HEADS, 32, .p = {G.packed, ga(Ls[l].qn), turns, 0, G.qh}, .i = {one, stride}, .f = {eps});
    RUN("l3_heads 1", T, KVH, 32, .p = {G.packed, ga(Ls[l].kn), turns, keys}, .i = {one, stride, slide, layer}, .f = {eps});
    if (T > DROWS) RUN("l3_prompt", (T + 31) / 32, HEADS, 128, .p = {G.qh, G.gates, G.packed, keys}, .i = {one, stride, slide, layer, 0, T});
    else {
        const int seen = slide && at_most >= WINDOW ? WINDOW : at_most + 1, want = (seen + 1023) / 1024, blocks = want < BLOCKS ? want : BLOCKS;
        const A a = {.p = {G.qh, G.gates, G.packed, keys, G.sums}, .i = {one, stride, slide, layer, blocks}};
        run("l3_step", a, (Grid){HEADS, T, blocks, 1024});
        if (blocks > 1) run("l3_merge", a, (Grid){HEADS, T, 1, 32});
    }
    proj('a', Ls[l].o, T, G.packed, G.out, 0, D, 0);
}
static void short_conv(int l, int T, int kept) {
    const uint64_t state = G.conv + (uint64_t)Ls[l].idx * CONV;
    proj('a', Ls[l].in, T, G.in, G.packed, 0, 3 * D, 0);
    RUN("l3_conv", T, 1, 128, .p = {G.packed, ga(Ls[l].cw), G.mid, state}, .i = {one});
    if (kept) RUN("l3_shift", 1, 1, 512, .p = {G.packed, 0, 0, state, G.cap + (uint64_t)Ls[l].idx * CONV}, .i = {1, kept - 1});
    RUN("l3_shift", one ? 1 : T, 1, 512, .p = {G.packed, 0, 0, state}, .i = {one, T - 1});
    proj('a', Ls[l].out, T, G.mid, G.out, 0, D, 0);
}
// The sliding layers' window of session s's first n tokens into the block at `to`, or back from it
static void window(int s, int n, uint64_t block, int back) { RUN(key("l3_window %d", back), WINDOW, NSLIDE * 2 * KVH, 32, .p = {block, at_session(G.ring, s)}, .i = {n}); }

static void l3_forward(int T, int out) {
    static const int off[2] = {0, FF};
    const int *r = host(row_table), kept = T > DROWS ? cap_at[0] : 0;
    one = T == 1 || r[0] == r[2]; at_most = 0;
    for (int t = 0; t < T; t++) { // a session's rows follow one another
        if (one ? r[2 * t] != r[0] : T > DROWS) fatal("a forward of several sessions' prompts");
        if (r[2 * t + 1] > at_most) at_most = r[2 * t + 1];
        if (!one) pages_need(r[2 * t], r[2 * t + 1], r[2 * t + 1] + 1);
    }
    if (one) pages_need(r[0], r[1], r[1] + T);
    RUN(key("l3_embed %d", temb->ty), T, 1, 64, .p = {ga(temb), G.tok, G.res}, .i = {one, rowb(temb)});
    RUN("l3_turns", T, 1, 128, .p = {G.freq, G.turns}, .i = {one, T});
    RUN("l3_join", T, 1, 128, .p = {G.res, 0, 0, ga(Ls[0].an), G.in}, .f = {eps});
    for (int l = 0; l < NL; l++) {
        if (Ls[l].kind) attention(l, T); else short_conv(l, T, kept);
        RUN("l3_join", T, 1, 128, .p = {G.res, G.out, ga(Ls[l].apn), ga(Ls[l].fn), G.in}, .f = {eps});
        proj_fused(2, (Ten *[]){Ls[l].g, Ls[l].u}, T, G.in, G.packed, 2 * FF, off);
        RUN("l3_swiglu", T, 1, 240, .p = {G.packed, G.mid});
        proj('a', Ls[l].d, T, G.mid, G.out, 0, D, 0);
        RUN("l3_join", T, 1, 128, .p = {G.res, G.out, ga(Ls[l].fpn), ga(l + 1 < NL ? Ls[l + 1].an : onorm), G.in}, .f = {eps});
    }
    if (kept) window(r[0], r[1] + kept, G.cap + NCONV * CONV, 0);
    if (!out) return;
    const int first = out == 1 ? T - 1 : 0, n = T - first;
    proj('f', temb, n, G.in + (uint64_t)first * D * 2, G.lg, 0, NV, 0);
    head_pick_rows(n, out, first, 0);
}

static void l3_unload(void) {
    memset(Ls, 0, sizeof Ls); memset(&G, 0, sizeof G); memset(weight, 0, sizeof weight);
    weights = 0; temb = onorm = NULL; eps = 0; one = at_most = 0;
}
static void l3_clear(int s) { pages_drop(s); memset(host(at_session(G.conv, s)), 0, NCONV * CONV); }
static void l3_copy(int d, int s, int n) {
    memcpy(sess_tokens(d), sess_tokens(s), ((size_t)n + 8) * 4);
    memcpy(host(at_session(G.conv, d)), host(at_session(G.conv, s)), NCONV * CONV);
    gpu_begin(); window(s, n, G.moved, 0); window(d, n, G.moved, 1); gpu_wait(gpu_submit());
    pages_copy(d, s, n);
}
// A snapshot: the tokens (the pending pick included), the convolution states and the sliding layers' window, the pages,
// then, in memory, a word the engine keeps for a state in GPU memory, which LFM3's is not.
static int state_io(int s, int cap, int n, FILE *f, int write, int ref) {
    const uint64_t block = write && cap ? G.cap : G.moved, conv = at_session(G.conv, s);
    int none = -1;
    if (part_io(sess_tokens(s), ((size_t)n + 8) * 4, f, write)) return -1;
    if (write && !cap) { memcpy(host(block), host(conv), NCONV * CONV); gpu_begin(); window(s, n, block + NCONV * CONV, 0); gpu_wait(gpu_submit()); }
    if (part_io(host(block), STATE, f, write)) return -1;
    if (!write) { memcpy(host(conv), host(block), NCONV * CONV); gpu_begin(); window(s, n, block + NCONV * CONV, 1); gpu_wait(gpu_submit()); }
    return pages_io(s, n, f, write, ref) || (ref && part_io(&none, 4, f, write)) ? -1 : 0;
}
static int l3_stash(int s, int cap, int n, FILE *f) { return state_io(s, cap, n, f, 1, 1); }
static int l3_unstash(int s, int n, FILE *f, int ref) { return state_io(s, 0, n, f, 0, ref); }
static void l3_state_free(int i) { (void)i; }
static size_t l3_state_bytes(void) { return 0; }
static int l3_state_save(int i, FILE *f) { (void)i; (void)f; return 0; }
static const char *l3_identity(void) {
    static char id[64];
    snprintf(id, sizeof id, "lfm3 %zu bf16 kv pages last, f32 states", fsz[0]);
    return id;
}

// The chat template of the GGUF, as data (see include/lisa.h).
static const char *const l3_efforts[] = {"on", "off", NULL};
static const lisa_chat l3_chat = {
    .name = "LFM3 1.7B",
    .ctx_max = 262144,
    .start = "<|startoftext|>",
    .open = {"<|im_start|>system\n", "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_start|>tool\n<tool_response>\n"},
    .close = {"<|im_end|>\n", "<|im_end|>\n", "\n", "\n</tool_response><|im_end|>\n"},
    .think_open = "<think>",
    .think_close = "</think>",
    .efforts = l3_efforts,
    .tools_intro = "\n\n<tools>\n",
    .tools_outro = "</tools>",
    .tools_spaced = 1,
    .tools_bare = 1,
    .tool_style = LISA_TOOLS_XML,
    .tool_open = "<tool_call>",
    .tool_close = "</tool_call>",
    .tool_between = "\n\n",
    .sampler = {.temperature = 0.1f, .top_k = 50, .top_p = 1},
};
const Model lfm3 = {
    .arch = "lfm3", .id = "LiquidAI/LFM3-1.7B-GGUF:Q4_K_M", .chat = &l3_chat, .eos = 124895, .eot = 124900,
    .load = l3_load, .unload = l3_unload, .clear = l3_clear, .copy = l3_copy, .forward = l3_forward, .stash = l3_stash, .unstash = l3_unstash,
    .state_free = l3_state_free, .state_bytes = l3_state_bytes, .state_save = l3_state_save, .identity = l3_identity,
};
