// lisa-image: the image decoder, the checkpoint's VAE at a single frame: a convolutional net from h x w latents to
// 16 h x 16 w pixels of red, green, blue and alpha. Five levels of three residual blocks, four of them doubling the
// sides. The residual stream is fp32; its maps are laid out in src/kernels/image/conv.metal.
#include "image.h"

enum { LEVELS = 5, MID = 1152, Z = 96 }; // Z: the latents' channels, in whole 48s
static const int dims[LEVELS + 1] = {MID, MID, MID, 576, 288, 144}; // a level's input channels, then its output's
typedef struct { Gpu w, b; int in, out, taps; } Conv;
typedef struct { Gpu norm1, norm2; Conv conv1, conv2, shortcut; } Res;
static struct { Conv in, out, post; Gpu norm_out, attn_norm, qkv, proj, qkv_bias, proj_bias; Res mid[2], level[LEVELS][3]; Conv up[LEVELS]; } net;
static Gpu weights_at, weights_end; static uint8_t *weights_to;
static struct { Gpu map[2], part, border, qkv, context; } s; // map: the residual streams of a level and of the next; part: inside a block
static int LH, LW;

void decoder_alloc(int h, int w) {
    LH = h; LW = w;
    size_t map = 0, part = 0, border = 0;
    for (int l = 0; l < LEVELS; l++) { // a level's sides, its input and output maps
        const size_t H = (size_t)h << l, W = (size_t)w << l, up = l + 1 < LEVELS ? 4 : 1, in = (size_t)dims[l], out = (size_t)dims[l + 1];
#define MOST(a, b) if ((b) > a) a = (b)
        MOST(map, H * W * in * 4); MOST(map, H * W * up * out * 4); MOST(part, H * W * out * 4);
        MOST(border, (H + 2) * (W + 2) * in * 2); if (up == 4) MOST(border, (2 * H + 2) * (2 * W + 2) * out * 2);
    }
    const size_t beyond = 130 * MID * 2, T = (size_t)whole(h * w, 128); // what a tile reads past a map's end
    s.map[0] = alloc(map + beyond); s.map[1] = alloc(map + beyond); s.part = alloc(part + beyond); s.border = alloc(border + beyond);
    s.qkv = alloc(T * 3 * MID * 2); s.context = alloc(T * MID * 2);
}

static Gpu place(size_t values, uint16_t **h) {
    const Gpu at = weights_end;
    *h = (uint16_t *)(weights_to + (at - weights_at));
    weights_end = (at + values * 2 + 255) & ~255ull;
    return at;
}
static Gpu bias(const char *name, int n) { // in whole 48s and 64s
    const Weight *w = weight("%s.bias", name); uint16_t *to;
    if (w->shape[0] != n) fatal("%s.bias is of another shape", name);
    const Gpu at = place((size_t)n + 64, &to);
    memcpy(to, weight_host(w), (size_t)n * 2);
    return at;
}
// From [out][in][taps] to [tap][out][in], outputs and inputs in whole 48s
static Conv conv(const char *name) {
    const Weight *w = weight("%s.weight", name);
    const int out = (int)w->shape[0], in = (int)w->shape[1], taps = (int)(w->shape[2] * w->shape[3]), O = whole(out, 48), I = whole(in, 48);
    if (taps != 1 && taps != 9) fatal("%s is neither 1 x 1 nor 3 x 3", name);
    const uint16_t *x = weight_host(w); uint16_t *to;
    const Conv c = {place((size_t)taps * O * I, &to), bias(name, out), I, out, taps};
    for (int t = 0; t < taps; t++) for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) to[((size_t)t * O + o) * I + i] = x[((size_t)o * in + i) * taps + t];
    return c;
}
static Conv named(const char *a, const char *b) { char n[128]; snprintf(n, sizeof n, "%s.%s", a, b); return conv(n); }
static Res res(const char *name, int in, int out) {
    Res r = {.norm1 = weight_of(in, "%s.norm1.gamma", name), .norm2 = weight_of(out, "%s.norm2.gamma", name), .conv1 = named(name, "conv1"), .conv2 = named(name, "conv2")};
    if (in != out) r.shortcut = named(name, "conv_shortcut");
    return r;
}
void decoder_open(void) {
    if (weights_at) return; // its weights stay
    weights_at = weights_end = gpu_extent(weights_size[FILE_VAE] + (64 << 20), (void **)&weights_to, 1);
    if (!weights_at) fatal("no GPU memory for the image decoder");
    net.post = conv("post_quant_conv"); net.in = conv("decoder.conv_in"); net.out = conv("decoder.conv_out");
    net.norm_out = weight_of(dims[LEVELS], "decoder.norm_out.gamma");
    char n[96];
    for (int i = 0; i < 2; i++) { snprintf(n, sizeof n, "decoder.mid_block.resnets.%d", i); net.mid[i] = res(n, MID, MID); }
    net.attn_norm = weight_of(MID, "decoder.mid_block.attentions.0.norm.gamma");
    net.qkv = weight_of(3 * MID * MID, "decoder.mid_block.attentions.0.to_qkv.weight"); net.qkv_bias = bias("decoder.mid_block.attentions.0.to_qkv", 3 * MID);
    net.proj = weight_of(MID * MID, "decoder.mid_block.attentions.0.proj.weight"); net.proj_bias = bias("decoder.mid_block.attentions.0.proj", MID);
    for (int l = 0; l < LEVELS; l++) {
        for (int i = 0; i < 3; i++) { snprintf(n, sizeof n, "decoder.up_blocks.%d.resnets.%d", l, i); net.level[l][i] = res(n, i ? dims[l + 1] : dims[l], dims[l + 1]); }
        if (l + 1 < LEVELS) { snprintf(n, sizeof n, "decoder.up_blocks.%d.upsampler.resample.1", l); net.up[l] = conv(n); }
    }
}

static void clear_border(int h, int w, int channels) {
    const uint32_t p[3] = {(uint32_t)w, (uint32_t)h, (uint32_t)channels};
    SP("im_border", GRID((w > h ? w : h) + 2, 4, 1, 32), p, s.border);
}
static void convolve(const Conv *c, int h, int w, Gpu out, int add) { // of the map in s.border
    const uint32_t p[4] = {(uint32_t)w, (uint32_t)h, (uint32_t)c->in, (uint32_t)c->out};
    SP(key("im_conv %d %d", add, c->taps), GRID((w + 63) / 64, h, (c->out + 47) / 48, 128), p, s.border, c->w, c->b, out);
}
static void activate(Gpu x, Gpu gamma, int h, int w, int channels) { // into s.border, normalized, through SiLU
    const uint32_t p[2] = {(uint32_t)w, (uint32_t)channels};
    clear_border(h, w, channels);
    SP("im_pixel_norm 1", GRID(w, h, 1, 32), p, x, gamma, s.border);
}
static void enlarge(Gpu x, int times, int h, int w, int channels) { // into s.border; h, w: the result's
    const uint32_t p[2] = {(uint32_t)w, (uint32_t)channels};
    clear_border(h, w, channels);
    SP(key("im_upsample %d", times), GRID(w, h, 1, 32), p, x, s.border);
}
// The block's output replaces its input in x; when its channels change, the shortcut reads a copy of it
static void residual(const Res *r, int h, int w, Gpu x) {
    activate(x, r->norm1, h, w, r->conv1.in);
    convolve(&r->conv1, h, w, s.part, 0);
    if (r->shortcut.w) { enlarge(x, 1, h, w, r->conv1.in); convolve(&r->shortcut, h, w, x, 0); }
    activate(s.part, r->norm2, h, w, r->conv2.in);
    convolve(&r->conv2, h, w, x, 1);
}
static void mid_attention(int h, int w, Gpu x) {
    const int T = h * w;
    const uint32_t p[2] = {(uint32_t)w, MID}, up[4] = {(uint32_t)T, 3 * MID, MID, 0}, down[4] = {(uint32_t)T, MID, MID, 0};
    const struct { uint32_t rows, keys, key_size, causal, share; float scale; uint32_t head[4], row[4], from, to, state_head, heads; } a = {
        (uint32_t)T, (uint32_t)T, MID, 0, 1, 1 / sqrtf(MID), {0}, {3 * MID, 3 * MID, 3 * MID, MID}, 0, (uint32_t)T, 0, 1};
    SP("im_pixel_norm 0", GRID(w, h, 1, 32), p, x, net.attn_norm, s.border);
    SP("dense_linear_m64n64s4", GRID((T + 63) / 64, 3 * MID / 64, 1, 128), up, s.border, net.qkv, net.qkv_bias, s.qkv);
    SP("im_attention", GRID((T + 31) / 32, 1, MID / 128, 128), a, s.qkv, s.qkv + MID * 2, s.qkv + 2 * MID * 2, s.context, zeros);
    SP("dense_linear_m64n64s4_residual", GRID((T + 63) / 64, MID / 64, 1, 128), down, s.context, net.proj, net.proj_bias, x);
}
void decoder_run(const float *latent, float *pixels) {
    int h = LH, w = LW;
    const int T = h * w;
    memset((char *)host(s.qkv) + (size_t)T * 3 * MID * 2, 0, (size_t)(whole(T, 128) - T) * 3 * MID * 2); // the attention's last tile of keys
    Gpu x = s.map[0], to = s.map[1];
    float *in = host(to);
    memset(in, 0, (size_t)h * w * Z * 4);
    for (int i = 0; i < h * w; i++) memcpy(in + i * Z, latent + i * IM_Z, IM_Z * 4);
    gpu_begin();
    enlarge(to, 1, h, w, Z);
    convolve(&net.post, h, w, x, 0);
    gpu_submit(); gpu_idle();
    // its 64 channels in whole 48s for the next
    const float *from = host(x);
    for (int i = 0; i < h * w; i++) memcpy(in + i * Z, from + i * IM_Z, IM_Z * 4);
    gpu_begin();
    enlarge(to, 1, h, w, Z);
    convolve(&net.in, h, w, x, 0);
    residual(&net.mid[0], h, w, x);
    mid_attention(h, w, x);
    residual(&net.mid[1], h, w, x);
    gpu_submit();
    for (int l = 0; l < LEVELS; l++) {
        const int in_dim = dims[l], out = dims[l + 1], grows = l + 1 < LEVELS;
        gpu_begin();
        if (grows) {
            const uint32_t p[4] = {(uint32_t)w * 2, (uint32_t)in_dim, (uint32_t)out, l < 3 ? 2 : 1};
            SP("im_shortcut", GRID(w * 2, h * 2, 1, 32), p, x, to);
        }
        residual(&net.level[l][0], h, w, x);
        for (int i = 1; i < 3; i++) { gpu_submit(); gpu_begin(); residual(&net.level[l][i], h, w, x); }
        if (grows) {
            gpu_submit(); gpu_begin();
            h *= 2; w *= 2;
            enlarge(x, 2, h, w, out);
            convolve(&net.up[l], h, w, to, 1);
            const Gpu t = x; x = to; to = t;
        }
        gpu_submit();
    }
    gpu_begin();
    activate(x, net.norm_out, h, w, dims[LEVELS]);
    convolve(&net.out, h, w, s.part, 0);
    gpu_submit(); gpu_idle();
    const float *v = host(s.part);
    for (size_t i = 0; i < (size_t)h * w * 4; i++) pixels[i] = v[i] < -1 ? -1 : v[i] > 1 ? 1 : v[i];
}
