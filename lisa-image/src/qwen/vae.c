// lisa-image: the checkpoint's VAE at a single frame, two convolutional nets. The decoder goes from h x w latents to
// 16 h x 16 w pixels of red, green, blue and alpha: five levels of three residual blocks, four of them doubling the
// sides. The encoder goes back, for the pictures an edit starts from: five levels of two, four of them halving the sides.
// The residual stream is fp32; its maps are laid out in src/kernels/metal/image/conv.metal.
#include "qwen.h"

enum { LEVELS = 5, MID = 1152, SMALL = 768, Z = 96 }; // Z: the latents' channels, in whole 48s
static const int dims[LEVELS + 1] = {MID, MID, MID, 576, 288, 144}; // a level's input channels, then its output's
static const int sizes[LEVELS + 1] = {96, 96, 192, 384, SMALL, SMALL}; // the encoder's
typedef struct { Gpu w, b; int in, out, taps; } Conv;
typedef struct { Gpu norm1, norm2; Conv conv1, conv2, shortcut; } Res;
typedef struct { int size; Res res[2]; Gpu norm, qkv, proj, qkv_bias, proj_bias; } Middle;
static struct { Conv in, out, post; Gpu norm_out; Middle mid; Res level[LEVELS][3]; Conv up[LEVELS]; } net;
static struct { Conv in, out, post; Gpu norm_out; Middle mid; Res level[LEVELS][2]; Conv down[LEVELS]; } back;
static Gpu weights_at, weights_end; static uint8_t *weights_to;
typedef struct { Gpu map[2], part, border, qkv, context; } Maps; // map: the residual streams of a level and of the next; part: inside a block
static Maps decoder, encoder, s; // s: the running net's
static int LH, LW;

#define MOST(a, b) if ((b) > a) a = (b)
static Maps maps(size_t map, size_t part, size_t border, int channels, int h, int w) { // h, w: the latents'
    const size_t beyond = 2 * 130 * (size_t)channels * 2, T = (size_t)whole(h * w, 128); // what a tile reads past a map's end
    Maps m;
    m.map[0] = alloc(map + beyond); m.map[1] = alloc(map + beyond); m.part = alloc(part + beyond); m.border = alloc(border + beyond);
    m.qkv = alloc(T * 3 * channels * 2); m.context = alloc(T * channels * 2);
    return m;
}
void decoder_alloc(int h, int w) {
    LH = h; LW = w;
    size_t map = 0, part = 0, border = 0;
    for (int l = 0; l < LEVELS; l++) { // a level's sides, its input and output maps
        const size_t H = (size_t)h << l, W = (size_t)w << l, up = l + 1 < LEVELS ? 4 : 1, in = (size_t)dims[l], out = (size_t)dims[l + 1];
        MOST(map, H * W * in * 4); MOST(map, H * W * up * out * 4); MOST(part, H * W * out * 4);
        MOST(border, (H + 2) * (W + 2) * in * 2); if (up == 4) MOST(border, (2 * H + 2) * (2 * W + 2) * out * 2);
    }
    decoder = maps(map, part, border, MID, h, w);
}
void picture_encoder_alloc(const Picture *pictures, int count) {
    size_t map = 0, part = 0, border = 0; int h = 0, w = 0;
    for (int i = 0; i < count; i++) {
        const int a = pictures[i].h / 16, b = pictures[i].w / 16;
        if (a * b > h * w) h = a, w = b;
        for (int l = 0; l < LEVELS; l++) {
            const size_t H = (size_t)pictures[i].h >> l, W = (size_t)pictures[i].w >> l, most = (size_t)sizes[l + 1]; // a level never narrows
            MOST(map, H * W * most * 4); MOST(part, H * W * most * 4); MOST(border, (H + 2) * (W + 2) * most * 2);
        }
    }
    encoder = maps(map, part, border, SMALL, h, w);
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
static Middle middle(const char *net_name, int size) {
    Middle m = {.size = size}; char n[96];
    for (int i = 0; i < 2; i++) { snprintf(n, sizeof n, "%s.mid_block.resnets.%d", net_name, i); m.res[i] = res(n, size, size); }
    snprintf(n, sizeof n, "%s.mid_block.attentions.0", net_name);
    m.norm = weight_of(size, "%s.norm.gamma", n);
    m.qkv = weight_of(3 * size * size, "%s.to_qkv.weight", n); m.proj = weight_of(size * size, "%s.proj.weight", n);
    char b[128];
    snprintf(b, sizeof b, "%s.to_qkv", n); m.qkv_bias = bias(b, 3 * size);
    snprintf(b, sizeof b, "%s.proj", n); m.proj_bias = bias(b, size);
    return m;
}
static void weights_begin(void) { // the two nets' weights stay once read
    if (weights_at) return;
    weights_at = weights_end = gpu_extent(weights_size[FILE_VAE] + (64 << 20), (void **)&weights_to, 1);
    if (!weights_at) fatal("no GPU memory for the image decoder");
}
static int decoder_ready, encoder_ready;
void vae_close(void) {
    weights_at = weights_end = 0; weights_to = NULL; decoder_ready = encoder_ready = 0;
    memset(&net, 0, sizeof net); memset(&back, 0, sizeof back); memset(&decoder, 0, sizeof decoder); memset(&encoder, 0, sizeof encoder); memset(&s, 0, sizeof s); LH = LW = 0;
}
void decoder_open(void) {
    char n[96];
    if (decoder_ready) return;
    weights_begin();
    net.post = conv("post_quant_conv"); net.in = conv("decoder.conv_in"); net.out = conv("decoder.conv_out");
    net.norm_out = weight_of(dims[LEVELS], "decoder.norm_out.gamma");
    net.mid = middle("decoder", MID);
    for (int l = 0; l < LEVELS; l++) {
        for (int i = 0; i < 3; i++) { snprintf(n, sizeof n, "decoder.up_blocks.%d.resnets.%d", l, i); net.level[l][i] = res(n, i ? dims[l + 1] : dims[l], dims[l + 1]); }
        if (l + 1 < LEVELS) { snprintf(n, sizeof n, "decoder.up_blocks.%d.upsampler.resample.1", l); net.up[l] = conv(n); }
    }
    decoder_ready = 1;
}
static void picture_encoder_open(void) {
    char n[96];
    if (encoder_ready) return;
    weights_begin();
    back.post = conv("quant_conv"); back.in = conv("encoder.conv_in"); back.out = conv("encoder.conv_out");
    back.norm_out = weight_of(SMALL, "encoder.norm_out.gamma");
    back.mid = middle("encoder", SMALL);
    for (int l = 0; l < LEVELS; l++) {
        for (int i = 0; i < 2; i++) { snprintf(n, sizeof n, "encoder.down_blocks.%d.resnets.%d", l, i); back.level[l][i] = res(n, i ? sizes[l + 1] : sizes[l], sizes[l + 1]); }
        if (l + 1 < LEVELS) { snprintf(n, sizeof n, "encoder.down_blocks.%d.downsampler.resample.1", l); back.down[l] = conv(n); }
    }
    encoder_ready = 1;
}

static void clear_border(int h, int w, int channels) {
    const uint32_t p[3] = {(uint32_t)w, (uint32_t)h, (uint32_t)channels};
    SP("im_border", GRID((w > h ? w : h) + 2, 4, 1, 32), p, s.border);
}
static void convolve_by(int step, const Conv *c, int h, int w, Gpu out, int add) { // of the map in s.border; h, w: the result's
    const uint32_t p[4] = {(uint32_t)w, (uint32_t)h, (uint32_t)c->in, (uint32_t)c->out};
    SP(key("im_conv %d %d %d", add, c->taps, step), GRID((w + 63) / 64, h, (c->out + 47) / 48, 128), p, s.border, c->w, c->b, out);
}
static void convolve(const Conv *c, int h, int w, Gpu out, int add) { convolve_by(1, c, h, w, out, add); }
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
static void run_middle(const Middle *m, int h, int w, Gpu x) { // attention between two residual blocks
    const int T = h * w, D = m->size;
    const uint32_t p[2] = {(uint32_t)w, (uint32_t)D}, up[4] = {(uint32_t)T, 3 * (uint32_t)D, (uint32_t)D, 0}, down[4] = {(uint32_t)T, (uint32_t)D, (uint32_t)D, 0}, row = 3 * (uint32_t)D;
    const struct { uint32_t rows, keys, key_size, causal, share; float scale; uint32_t head[4], row[4], from, to, state_head, heads; } a = {
        (uint32_t)T, (uint32_t)T, (uint32_t)D, 0, 1, 1 / sqrtf((float)D), {0}, {row, row, row, (uint32_t)D}, 0, (uint32_t)T, 0, 1};
    residual(&m->res[0], h, w, x);
    SP("im_pixel_norm 0", GRID(w, h, 1, 32), p, x, m->norm, s.border);
    SP("dense_linear_m64n64s4", GRID((T + 63) / 64, 3 * D / 64, 1, 128), up, s.border, m->qkv, m->qkv_bias, s.qkv);
    SP("im_attention", GRID((T + 31) / 32, 1, D / 128, 128), a, s.qkv, s.qkv + D * 2, s.qkv + 2 * D * 2, s.context, zeros);
    SP("dense_linear_m64n64s4_residual", GRID((T + 63) / 64, D / 64, 1, 128), down, s.context, m->proj, m->proj_bias, x);
    residual(&m->res[1], h, w, x);
}
static void clear_middle(int T, int size) { memset((char *)host(s.qkv) + (size_t)T * 3 * size * 2, 0, (size_t)(whole(T, 128) - T) * 3 * size * 2); } // the attention's last tile of keys
void decoder_run(const float *latent, float *pixels) {
    int h = LH, w = LW;
    s = decoder;
    clear_middle(h * w, MID);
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
    run_middle(&net.mid, h, w, x);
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

// A picture's latents: the mean of their distribution, not normalized, [h / 16][w / 16][IM_Z]
void picture_encode(const Picture *p, float *latent) {
    enum { IN = 48, MOMENTS = 128, WHOLE = 144 }; // four channels, and a mean and a deviation for each of the latents', in whole 48s
    int h = p->h, w = p->w;
    picture_encoder_open();
    s = encoder;
    clear_middle(h / 16 * (w / 16), SMALL);
    Gpu x = s.map[0], to = s.map[1];
    float *in = host(to);
    memset(in, 0, (size_t)h * w * IN * 4);
    for (size_t i = 0, n = (size_t)h * w; i < n; i++) for (int c = 0; c < 4; c++) in[i * IN + c] = (float)p->rgba[i * 4 + c] / 255 * 2 - 1;
    gpu_begin();
    enlarge(to, 1, h, w, IN);
    convolve(&back.in, h, w, x, 0);
    for (int l = 0; l < LEVELS; l++) {
        const int from = sizes[l], size = sizes[l + 1], halves = l + 1 < LEVELS, H = halves ? h / 2 : h, W = halves ? w / 2 : w;
        const uint32_t mean[4] = {(uint32_t)W, (uint32_t)from, (uint32_t)size, l && halves ? 2 : 1}, sum[2] = {(uint32_t)w, (uint32_t)size};
        SP(key("im_average %d", halves ? 2 : 1), GRID(W, H, 1, 32), mean, x, to);
        for (int i = 0; i < 2; i++) { residual(&back.level[l][i], h, w, x); gpu_submit(); gpu_begin(); }
        if (!halves) { SP("im_add", GRID(w, h, 1, 32), sum, to, x); break; }
        enlarge(x, 1, h, w, size);
        h = H; w = W;
        convolve_by(2, &back.down[l], h, w, to, 1);
        const Gpu t = x; x = to; to = t;
    }
    run_middle(&back.mid, h, w, x);
    activate(x, back.norm_out, h, w, SMALL);
    convolve(&back.out, h, w, s.part, 0);
    gpu_submit(); gpu_idle();
    const float *v = host(s.part); in = host(to);
    memset(in, 0, (size_t)h * w * WHOLE * 4);
    for (int i = 0; i < h * w; i++) memcpy(in + i * WHOLE, v + i * MOMENTS, MOMENTS * 4);
    gpu_begin();
    enlarge(to, 1, h, w, WHOLE);
    convolve(&back.post, h, w, s.part, 0);
    gpu_submit(); gpu_idle();
    for (int i = 0; i < h * w; i++) memcpy(latent + i * IM_Z, v + i * MOMENTS, IM_Z * 4);
}
