// lisa-image: FLUX.2's image decoder (AutoencoderKLFlux2), a convolutional net from h x w latents of 32 channels to 8 h x
// 8 w pixels: a middle of two residual blocks around an attention, then four levels of three residual blocks, the first
// three ending by doubling the sides. Its norms are GroupNorms of 32 groups. It runs on the kernels of Qwen-Image's
// decoder (src/kernels/metal/image/conv.metal), whose convolutions read channels in whole 48s: the residual stream is fp32
// [height][width][channels], what a convolution reads bf16 in whole 48s, the rest zeros, inside a border.
#include "klein.h"

enum { Z = 32, MID = 512, LEVELS = 4, CHUNK = 64 }; // CHUNK: the pixels of a partial sum of a group norm
static const int level_out[LEVELS] = {512, 512, 256, 128};
typedef struct { Gpu w, b; int in, out, taps; } Conv; // in: in whole 48s
typedef struct { Gpu norm1[2], norm2[2]; Conv conv1, conv2, shortcut; int in, out; } Res; // norms: weight, bias
static struct { Conv post, in, out, up[LEVELS - 1]; Res mid[2], level[LEVELS][3]; Gpu attention_norm[2], qkv, qkv_bias, proj, proj_bias, norm_out[2]; } net;
static struct { Gpu map[2], part, border, qkv, context, partial, stats; } s;
static Gpu weights_at, weights_end; static uint8_t *weights_to;
static int LH, LW;

#define MOST(a, b) if ((b) > a) a = (b)
void klein_decoder_alloc(int h, int w) {
    LH = h; LW = w;
    size_t map = (size_t)h * w * MID * 4, part = (size_t)h * w * MID * 4, border = (size_t)(h + 2) * (w + 2) * whole(MID, 48) * 2, pixels = (size_t)h * w;
    for (int l = 0, in = MID; l < LEVELS; in = level_out[l++]) { // a level's sides, its input and output maps
        const size_t H = (size_t)h << l, W = (size_t)w << l, out = (size_t)level_out[l];
        MOST(map, H * W * (size_t)in * 4); MOST(part, H * W * out * 4); MOST(border, (H + 2) * (W + 2) * (size_t)whole(in, 48) * 2); MOST(pixels, H * W);
        if (l + 1 < LEVELS) { MOST(map, 4 * H * W * out * 4); MOST(border, (2 * H + 2) * (2 * W + 2) * (size_t)whole((int)out, 48) * 2); MOST(pixels, 4 * H * W); }
    }
    const size_t beyond = 2 * 130 * (size_t)whole(MID, 48) * 2, T = (size_t)whole(h * w, 128); // what a tile reads past a map's end
    s.map[0] = alloc(map + beyond); s.map[1] = alloc(map + beyond); s.part = alloc(part + beyond); s.border = alloc(border + beyond);
    s.qkv = alloc(T * 3 * MID * 2); s.context = alloc(T * MID * 2);
    s.partial = alloc((pixels + CHUNK - 1) / CHUNK * 32 * 4); s.stats = alloc(64 * 4);
}

static Gpu place(size_t values, uint16_t **h) {
    const Gpu at = weights_end;
    *h = (uint16_t *)(weights_to + (at - weights_at));
    weights_end = (at + values * 2 + 255) & ~255ull;
    return at;
}
static Gpu vector(const char *name, int n) {
    const Weight *w = weight("%s", name); uint16_t *to;
    if (w->shape[0] != n) fatal("%s is of another shape", name);
    const Gpu at = place((size_t)n, &to);
    memcpy(to, weight_host(w), (size_t)n * 2);
    return at;
}
// From [out][in][taps] to [tap][out][in], outputs and inputs in whole 48s, zeros beyond
static Conv conv(const char *name) {
    char n[128]; snprintf(n, sizeof n, "%s.weight", name);
    const Weight *w = weight("%s", n);
    const int out = (int)w->shape[0], in = (int)w->shape[1], taps = (int)(w->shape[2] * w->shape[3]), O = whole(out, 48), I = whole(in, 48);
    if (taps != 1 && taps != 9) fatal("%s is neither 1 x 1 nor 3 x 3", name);
    const uint16_t *x = weight_host(w); uint16_t *to;
    snprintf(n, sizeof n, "%s.bias", name);
    Conv c = {place((size_t)taps * O * I, &to), 0, I, out, taps};
    memset(to, 0, (size_t)taps * O * I * 2);
    for (int t = 0; t < taps; t++) for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) to[((size_t)t * O + o) * I + i] = x[((size_t)o * in + i) * taps + t];
    c.b = vector(n, out);
    return c;
}
static Conv conv_of(const char *a, const char *b) { char n[128]; snprintf(n, sizeof n, "%s.%s", a, b); return conv(n); }
static void norm_of(Gpu to[2], const char *a, const char *b, int n) {
    char name[128];
    snprintf(name, sizeof name, "%s.%s.weight", a, b); to[0] = vector(name, n);
    snprintf(name, sizeof name, "%s.%s.bias", a, b); to[1] = vector(name, n);
}
static Res res(const char *name, int in, int out) {
    Res r = {.conv1 = conv_of(name, "conv1"), .conv2 = conv_of(name, "conv2"), .in = in, .out = out};
    norm_of(r.norm1, name, "norm1", in); norm_of(r.norm2, name, "norm2", out);
    if (in != out) r.shortcut = conv_of(name, "conv_shortcut");
    return r;
}
void klein_decoder_close(void) { weights_at = weights_end = 0; weights_to = NULL; memset(&net, 0, sizeof net); memset(&s, 0, sizeof s); LH = LW = 0; }
void klein_decoder_open(void) { // the weights stay once read
    char n[96];
    if (weights_at) return;
    weights_at = weights_end = gpu_extent(weights_size[K_VAE] + (64 << 20), (void **)&weights_to, 1);
    if (!weights_at) fatal("no GPU memory for the image decoder");
    net.post = conv("post_quant_conv"); net.in = conv("decoder.conv_in"); net.out = conv("decoder.conv_out");
    norm_of(net.norm_out, "decoder", "conv_norm_out", level_out[LEVELS - 1]);
    for (int i = 0; i < 2; i++) { snprintf(n, sizeof n, "decoder.mid_block.resnets.%d", i); net.mid[i] = res(n, MID, MID); }
    norm_of(net.attention_norm, "decoder.mid_block.attentions.0", "group_norm", MID);
    uint16_t *to; // the queries', keys' and values' projections as one
    net.qkv = place((size_t)3 * MID * MID, &to);
    for (int k = 0; k < 3; k++) memcpy(to + (size_t)k * MID * MID, weight_host(weight("decoder.mid_block.attentions.0.to_%c.weight", "qkv"[k])), (size_t)MID * MID * 2);
    net.qkv_bias = place((size_t)3 * MID, &to);
    for (int k = 0; k < 3; k++) memcpy(to + (size_t)k * MID, weight_host(weight("decoder.mid_block.attentions.0.to_%c.bias", "qkv"[k])), (size_t)MID * 2);
    net.proj = weight_of((int64_t)MID * MID, "decoder.mid_block.attentions.0.to_out.0.weight");
    net.proj_bias = vector("decoder.mid_block.attentions.0.to_out.0.bias", MID);
    for (int l = 0, in = MID; l < LEVELS; in = level_out[l++]) {
        for (int i = 0; i < 3; i++) { snprintf(n, sizeof n, "decoder.up_blocks.%d.resnets.%d", l, i); net.level[l][i] = res(n, i ? level_out[l] : in, level_out[l]); }
        if (l + 1 < LEVELS) { snprintf(n, sizeof n, "decoder.up_blocks.%d.upsamplers.0.conv", l); net.up[l] = conv(n); }
    }
}

static void clear_border(int h, int w, int channels) {
    const uint32_t p[3] = {(uint32_t)w, (uint32_t)h, (uint32_t)channels};
    SP("im_border", GRID((w > h ? w : h) + 2, 4, 1, 32), p, s.border);
}
static void convolve(const Conv *c, int h, int w, Gpu out, int add) { // of the map in s.border; h, w: the result's
    const uint32_t p[4] = {(uint32_t)w, (uint32_t)h, (uint32_t)c->in, (uint32_t)c->out};
    SP(key("im_conv %d %d 1", add, c->taps), GRID((w + 63) / 64, h, (c->out + 47) / 48, 128), p, s.border, c->w, c->b, out);
}
// x's map into s.border, `times` x `times` larger; h, w: the result's
static void enlarge(Gpu x, int times, int h, int w, int channels) {
    const uint32_t p[3] = {(uint32_t)w, (uint32_t)channels, (uint32_t)whole(channels, 48)};
    clear_border(h, w, whole(channels, 48));
    SP(key("kl_enlarge %d", times), GRID(w, h, 1, 32), p, x, s.border);
}
// GroupNorm of x's map into s.border: through SiLU and inside a border, or as rows of `channels` for the attention
static void group_norm(Gpu x, const Gpu weight[2], int h, int w, int channels, int silu) {
    const struct { uint32_t pixels, channels, chunk; float epsilon; } p = {(uint32_t)(h * w), (uint32_t)channels, CHUNK, 1e-6f};
    const int chunks = (h * w + CHUNK - 1) / CHUNK, stride = silu ? whole(channels, 48) : channels;
    for (int pass = 0; pass < 2; pass++) {
        SP(key("kl_group_sums %d", pass), GRID(chunks, 1, 1, channels), p, x, s.stats, s.partial);
        SP(key("kl_group_reduce %d", pass), GRID(32, 1, 1, 256), p, s.partial, s.stats);
    }
    if (silu) clear_border(h, w, stride);
    const uint32_t q[3] = {(uint32_t)w, (uint32_t)channels, (uint32_t)stride};
    SP(key("kl_group_norm %d", silu ? 3 : 0), GRID(w, h, 1, 32), q, x, s.stats, weight[0], weight[1], s.border);
}
// The block's output replaces its input in x; when its channels change, the shortcut reads a copy of it
static void residual(const Res *r, int h, int w, Gpu x) {
    group_norm(x, r->norm1, h, w, r->in, 1);
    convolve(&r->conv1, h, w, s.part, 0);
    if (r->shortcut.w) { enlarge(x, 1, h, w, r->in); convolve(&r->shortcut, h, w, x, 0); }
    group_norm(s.part, r->norm2, h, w, r->out, 1);
    convolve(&r->conv2, h, w, x, 1);
}
static void attention(int h, int w, Gpu x) { // one head over the pixels, its input group-normalized, added to x
    const int T = h * w;
    const uint32_t row = 3 * MID;
    const struct { uint32_t rows, keys, key_size, causal, share; float scale; uint32_t head[4], row[4], from, to, state_head, heads; } a = {
        (uint32_t)T, (uint32_t)T, MID, 0, 1, 1 / sqrtf((float)MID), {0}, {row, row, row, MID}, 0, (uint32_t)T, 0, 1};
    group_norm(x, net.attention_norm, h, w, MID, 0);
    affine(net.qkv, net.qkv_bias, 3 * MID, MID, s.border, s.qkv, T, "");
    SP("im_attention", GRID((T + 31) / 32, 1, MID / 128, 128), a, s.qkv, s.qkv + MID * 2, s.qkv + 2 * MID * 2, s.context, zeros);
    affine(net.proj, net.proj_bias, MID, MID, s.context, x, T, "_residual");
}
void klein_decoder_run(const float *latent, float *pixels) {
    int h = LH, w = LW;
    Gpu x = s.map[0], to = s.map[1];
    memset((char *)host(s.qkv) + (size_t)h * w * 3 * MID * 2, 0, (size_t)(whole(h * w, 128) - h * w) * 3 * MID * 2); // the attention's last tile of keys
    memcpy(host(to), latent, (size_t)h * w * Z * 4);
    gpu_begin();
    enlarge(to, 1, h, w, Z);
    convolve(&net.post, h, w, x, 0);
    enlarge(x, 1, h, w, Z);
    convolve(&net.in, h, w, x, 0);
    residual(&net.mid[0], h, w, x);
    attention(h, w, x);
    residual(&net.mid[1], h, w, x);
    gpu_submit();
    for (int l = 0; l < LEVELS; l++) {
        for (int i = 0; i < 3; i++) { gpu_begin(); residual(&net.level[l][i], h, w, x); gpu_submit(); }
        if (l + 1 < LEVELS) {
            gpu_begin();
            h *= 2; w *= 2;
            enlarge(x, 2, h, w, level_out[l]);
            convolve(&net.up[l], h, w, to, 0);
            const Gpu t = x; x = to; to = t;
            gpu_submit();
        }
    }
    gpu_begin();
    group_norm(x, net.norm_out, h, w, level_out[LEVELS - 1], 1);
    convolve(&net.out, h, w, s.part, 0);
    gpu_submit(); gpu_idle();
    const float *v = host(s.part);
    for (size_t i = 0; i < (size_t)h * w * 3; i++) pixels[i] = v[i] < -1 ? -1 : v[i] > 1 ? 1 : v[i];
}
