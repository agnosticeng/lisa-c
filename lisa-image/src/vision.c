// lisa-image: the text encoder's eyes, Qwen3-VL's vision tower: 27 blocks over 16-pixel patches, four patches merged into
// a row of the language model. It is Qwen 4's tower (lisa-text's vision.c) with three more mergers, whose rows the
// language model adds after its first blocks.
#include "image.h"

enum { BLOCKS = 27, VD = 1152, HEADS = 16, HD = 72, QK = 80, PATCH = 1536, FF = 4304, FFP = 4352, VM = 4 * VD }; // FFP: FF in whole tiles
static const int tapped[VISION_OUT - 1] = {8, 16, 24}; // the blocks after which the other mergers read
static struct { Gpu pixels, patches, cosine, sine, hidden, normed, qkv, inter, q, k, v, context, up[BLOCKS], up_bias[BLOCKS], down[BLOCKS]; } s;
void vision_alloc(int patches) { // the largest picture's
    const size_t P = (size_t)whole(patches, 128);
    for (int l = 0; l < BLOCKS; l++) { s.up[l] = alloc((size_t)FFP * VD * 2); s.up_bias[l] = alloc(FFP * 2); s.down[l] = alloc((size_t)VD * FFP * 2); }
    s.pixels = alloc(P * 768); s.patches = alloc(P * PATCH * 2); s.cosine = alloc(P * HD * 4); s.sine = alloc(P * HD * 4); s.hidden = alloc(P * VD * 4);
    s.normed = alloc(P * VD * 2); s.qkv = alloc(P * 3 * VD * 2); s.inter = alloc(P * FFP * 2); s.q = alloc(P * HEADS * QK * 2); s.k = alloc(P * HEADS * QK * 2);
    s.v = alloc(P * HEADS * HD * 2); s.context = alloc(P * VD * 2);
}
void vision_open(void) { // the feed-forward projections, the only ones not in whole tiles
    for (int l = 0; l < BLOCKS; l++) {
        const uint16_t *up = weight_host(weight("model.visual.blocks.%d.mlp.linear_fc1.weight", l)), *down = weight_host(weight("model.visual.blocks.%d.mlp.linear_fc2.weight", l));
        uint16_t *u = host(s.up[l]), *b = host(s.up_bias[l]), *d = host(s.down[l]);
        memcpy(u, up, (size_t)FF * VD * 2); memset(u + (size_t)FF * VD, 0, (size_t)(FFP - FF) * VD * 2);
        memcpy(b, weight_host(weight("model.visual.blocks.%d.mlp.linear_fc1.bias", l)), FF * 2); memset(b + FF, 0, (FFP - FF) * 2);
        for (int r = 0; r < VD; r++) { memcpy(d + (size_t)r * FFP, down + (size_t)r * FF, FF * 2); memset(d + (size_t)r * FFP + FF, 0, (FFP - FF) * 2); }
    }
}
static void layer_norm(const char *name, int rows, int width) {
    const struct { uint32_t width; float epsilon; } p = {(uint32_t)width, 1e-6f};
    SP("norm_layer", GRID(rows, 1, 1, 256), p, s.hidden, weight_of(width, "%s.weight", name), weight_of(width, "%s.bias", name), s.normed);
}
static void project(const char *name, int out, int in, Gpu x, Gpu y, int rows, const char *then) {
    affine(weight_of((int64_t)out * in, "%s.weight", name), weight_of(out, "%s.bias", name), out, in, x, y, rows, then);
}
static void merge(const char *name, int width, int patches, Gpu out) { // the norm's rows: single patches', or merged ones'
    char n[80];
    snprintf(n, sizeof n, "%s.norm", name); layer_norm(n, patches * VD / width, width);
    snprintf(n, sizeof n, "%s.linear_fc1", name); project(n, VM, VM, s.normed, s.qkv, patches / 4, "_gelu_erf");
    snprintf(n, sizeof n, "%s.linear_fc2", name); project(n, IM_D, VM, s.qkv, out, patches / 4, "");
}
void vision_run(const Picture *p, const Gpu out[VISION_OUT]) {
    const int gh = p->h / 16, gw = p->w / 16, T = gh * gw, keys = whole(T, 128);
    const uint32_t grid[2] = {(uint32_t)gh, (uint32_t)gw}, pad[2] = {(uint32_t)T, (uint32_t)keys}, K = (uint32_t)keys;
    const struct { uint32_t rows; float scale; uint32_t head[4], row[4]; } a = {(uint32_t)T, 1 / sqrtf(HD), {K * QK, K * QK, K * HD, HD}, {QK, QK, HD, VD}};
    char n[80];
    source_over_white(p, host(s.pixels));
    gpu_begin();
    SP("vision_patchify", GRID(T, 1, 1, 256), grid, s.pixels, s.patches);
    SP("vision_prepare_positions", GRID(T, 1, 1, 256), grid, weight_of(48 * 48 * VD, "model.visual.pos_embed.weight"), s.hidden, s.cosine, s.sine);
    project("model.visual.patch_embed.proj", VD, PATCH, s.patches, s.hidden, T, "_residual");
    for (int l = 0; l < BLOCKS; l++) {
#define NAME(part) (snprintf(n, sizeof n, "model.visual.blocks.%d." part, l), n)
        layer_norm(NAME("norm1"), T, VD);
        project(NAME("attn.qkv"), 3 * VD, VD, s.normed, s.qkv, T, "");
        SP("vision_qkv_prepare", GRID(keys, 1, 1, 256), pad, s.qkv, s.cosine, s.sine, s.q, s.k, s.v);
        SP("dense_attention_72", GRID((T + 31) / 32, HEADS, 1, 128), a, s.q, s.k, s.v, s.context);
        project(NAME("attn.proj"), VD, VD, s.context, s.hidden, T, "_residual");
        layer_norm(NAME("norm2"), T, VD);
        affine(s.up[l], s.up_bias[l], FFP, VD, s.normed, s.inter, T, "_gelu_tanh");
        affine(s.down[l], weight_of(VD, "%s.bias", NAME("mlp.linear_fc2")), VD, FFP, s.inter, s.hidden, T, "_residual");
        for (int i = 1; i < VISION_OUT; i++) if (tapped[i - 1] == l) { snprintf(n, sizeof n, "model.visual.deepstack_merger_list.%d", i - 1); merge(n, VM, T, out[i]); }
    }
    merge("model.visual.merger", VD, T, out[0]);
    gpu_submit(); gpu_idle();
}
