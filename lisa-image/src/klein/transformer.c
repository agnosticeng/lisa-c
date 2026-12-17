// lisa-image: FLUX.2 klein's diffusion transformer: 5 double-stream blocks, where the text's rows and the image's have
// weights of their own and attend together, then 20 single-stream blocks over both. Every block's modulation comes from
// the step's time alone, as three shared projections of it, computed once for every step. The text's rows depend on the
// time too, so the whole sequence runs at every step: KTEXT rows of text, then a row a latent pixel.
#include "klein.h"

enum { DOUBLE = 5, SINGLE = 20, QKV = 3 * KD, FUSED = 3 * KD + 2 * KMLP, CAT = KD + KMLP, TIMES = 128 }; // TIMES: the steps' rows, in a whole tile
static struct { Gpu times, temb, active, mod_img, mod_txt, mod_single, mod_out, txt, turn, hidden, normed, big, cat, out, hq, hk, hv, state, in_weight, latent, norms; } s;
static int H, Wd, N, ALL, RA; // the latent height and width; the image's rows; all of them; those in whole key tiles
void klein_transformer_alloc(int h, int w) {
    H = h; Wd = w; N = h * w; ALL = KTEXT + N; RA = whole(ALL, 128);
    s.times = alloc(TIMES * 256 * 2); s.temb = alloc((size_t)TIMES * KD * 2); s.active = alloc((size_t)TIMES * KD * 2);
    s.mod_img = alloc((size_t)TIMES * 6 * KD * 2); s.mod_txt = alloc((size_t)TIMES * 6 * KD * 2); s.mod_single = alloc((size_t)TIMES * 3 * KD * 2); s.mod_out = alloc((size_t)TIMES * 2 * KD * 2);
    s.txt = alloc((size_t)KTEXT * KD * 2); s.turn = alloc((size_t)ALL * 64 * 8);
    s.hidden = alloc((size_t)RA * KD * 4); s.normed = alloc((size_t)RA * KD * 2); s.big = alloc((size_t)RA * FUSED * 2); s.cat = alloc((size_t)RA * CAT * 2); s.out = alloc((size_t)RA * KD * 2);
    s.hq = alloc((size_t)KHEADS * RA * IM_HD * 2); s.hk = alloc((size_t)KHEADS * RA * IM_HD * 2); s.hv = alloc((size_t)KHEADS * RA * IM_HD * 2);
    s.state = alloc(attend_bytes(RA, KHEADS)); s.in_weight = alloc((size_t)KD * KZ * 2); s.latent = alloc((size_t)whole(N, 64) * KZ * 2);
    s.norms = alloc((size_t)(DOUBLE * 4 + SINGLE * 2) * IM_HD * 2);
}
static void silu(Gpu at, size_t n) { uint16_t *v = host(at); for (size_t i = 0; i < n; i++) { const float x = f32(v[i]); v[i] = bf16(x / (1 + expf(-x))); } }

// ALL row's place on the four axes (time, height, width, text), 16 pairs of dimensions each: the text's on the last, the
// image's rows and columns on the middle two
static float *place(float *turn, const int at[4]) {
    for (int a = 0; a < 4; a++) for (int i = 0; i < 16; i++) {
        const double v = at[a] / pow(2000, i / 16.0); *turn++ = (float)cos(v); *turn++ = (float)sin(v); }
    return turn;
}
static Gpu qk_norm[DOUBLE + SINGLE][2][2]; // a block's [image or single, text][query, key] weights
void klein_transformer_open(const float *sigmas, Gpu context) {
    // The steps' times through bf16 as the reference's: t / 1000, then times 1000; their sinusoids, cosines first
    uint16_t *t = host(s.times);
    memset(t, 0, TIMES * 256 * 2);
    for (int i = 0; i < KSTEPS; i++) {
        const float time = f32(bf16(f32(bf16(f32(bf16(sigmas[i] * 1000)) / 1000)) * 1000));
        for (int d = 0; d < 128; d++) {
            const float a = time * expf(-logf(10000) * (float)d / 128);
            t[i * 256 + d] = bf16(cosf(a)); t[i * 256 + 128 + d] = bf16(sinf(a));
        }
    }
    gpu_begin(); klein_proj(klein_weight("time_in.in_layer.weight"), TIMES, s.times, s.active, KD, 0); gpu_submit(); gpu_idle();
    silu(s.active, (size_t)TIMES * KD);
    gpu_begin(); klein_proj(klein_weight("time_in.out_layer.weight"), TIMES, s.active, s.temb, KD, 0); gpu_submit(); gpu_idle();
    memcpy(host(s.active), host(s.temb), (size_t)TIMES * KD * 2);
    silu(s.active, (size_t)TIMES * KD);
    gpu_begin();
    klein_proj(klein_weight("double_stream_modulation_img.lin.weight"), TIMES, s.active, s.mod_img, 6 * KD, 0);
    klein_proj(klein_weight("double_stream_modulation_txt.lin.weight"), TIMES, s.active, s.mod_txt, 6 * KD, 0);
    klein_proj(klein_weight("single_stream_modulation.lin.weight"), TIMES, s.active, s.mod_single, 3 * KD, 0);
    klein_proj(klein_weight("final_layer.adaLN_modulation.1.weight"), TIMES, s.active, s.mod_out, 2 * KD, 0);
    klein_proj(klein_weight("txt_in.weight"), KTEXT, context, s.txt, KD, 0); // the same at every step
    gpu_submit(); gpu_idle();

    float *turn = host(s.turn);
    for (int r = 0; r < KTEXT; r++) turn = place(turn, (const int[4]){0, 0, 0, r});
    for (int y = 0; y < H; y++) for (int x = 0; x < Wd; x++) turn = place(turn, (const int[4]){0, y, x, 0});
    clear_rows(s.hv, KHEADS, RA, ALL, RA);
    Gpu at = s.norms;
    for (int l = 0; l < DOUBLE + SINGLE; l++) for (int k = 0; k < 2; k++) for (int j = l < DOUBLE ? 2 : 1; j--;) {
        const char *of = l < DOUBLE ? (j ? "double_blocks.%d.txt_attn.norm.%s_norm.scale" : "double_blocks.%d.img_attn.norm.%s_norm.scale") : "single_blocks.%d.norm.%s_norm.scale";
        qk_norm[l][j][k] = klein_vector(klein_weight(of, l < DOUBLE ? l : l - DOUBLE, k ? "key" : "query"), at);
        at += IM_HD * 2;
    }
    // the latents' projection, whose 128 inputs have no image of lisa-core's: as a dense bf16 weight [KD][KZ]
    const Ten *in = klein_weight("img_in.weight");
    if (in->ne[0] != KZ || in->ne[1] != KD) fatal("img_in.weight is of another shape");
    for (int r = 0; r < KD; r++) {
        float row[KZ];
        if (in->ty == 30) memcpy((uint16_t *)host(s.in_weight) + (size_t)r * KZ, (const uint16_t *)data(in) + (size_t)r * KZ, KZ * 2);
        else if (in->ty == 0) { memcpy(row, (const float *)data(in) + (size_t)r * KZ, sizeof row); for (int z = 0; z < KZ; z++) ((uint16_t *)host(s.in_weight))[(size_t)r * KZ + z] = bf16(row[z]); }
        else fatal("img_in.weight is neither BF16 nor F32");
    }
}

#define ROW(at, row, width, bytes) ((at) + (size_t)(row) * (width) * (bytes))
#define DW(name) klein_weight("double_blocks.%d.%s_" name ".weight", l, stream ? "txt" : "img")
static void double_block(int l, int step) {
    const Gpu mod[2] = {s.mod_img + (size_t)step * 6 * KD * 2, s.mod_txt + (size_t)step * 6 * KD * 2};
    const int first[2] = {KTEXT, 0}, rows[2] = {N, KTEXT};
    for (int stream = 0; stream < 2; stream++) { // the image's rows, then the text's
        const int f = first[stream], n = rows[stream];
        const Gpu turn = s.turn + (size_t)f * 64 * 8, qkv = ROW(s.big, f, QKV, 2);
        klein_modulate(ROW(s.hidden, f, KD, 4), mod[stream], 0, 1, ROW(s.normed, f, KD, 2), n);
        klein_proj(DW("attn.qkv"), n, ROW(s.normed, f, KD, 2), qkv, QKV, 0);
        heads(HEADS_PAIRS, qkv, qk_norm[l][stream][0], turn, s.hq, n, KHEADS, f, RA, QKV);
        heads(HEADS_PAIRS, qkv + KD * 2, qk_norm[l][stream][1], turn, s.hk, n, KHEADS, f, RA, QKV);
        heads(HEADS_PLAIN, qkv + 2 * KD * 2, 0, 0, s.hv, n, KHEADS, f, RA, QKV);
    }
    attend(&(Attention){ALL, ALL, 0, 1, s.hq, s.hk, s.hv, RA, RA, s.cat, s.state, KHEADS, KD});
    for (int stream = 0; stream < 2; stream++) {
        const int f = first[stream], n = rows[stream];
        const Gpu x = ROW(s.hidden, f, KD, 4), normed = ROW(s.normed, f, KD, 2), out = ROW(s.out, f, KD, 2);
        klein_proj(DW("attn.proj"), n, ROW(s.cat, f, KD, 2), out, KD, 0);
        klein_gate_add(x, out, mod[stream] + 2 * KD * 2, n);
        klein_modulate(x, mod[stream], 3, 4, normed, n);
        klein_proj(DW("mlp.0"), n, normed, ROW(s.big, f, 2 * KMLP, 2), 2 * KMLP, 0);
        klein_swiglu(ROW(s.big, f, 2 * KMLP, 2), 2 * KMLP, ROW(s.cat, f, KMLP, 2), KMLP, KMLP, n);
        klein_proj(DW("mlp.2"), n, ROW(s.cat, f, KMLP, 2), out, KD, 0);
        klein_gate_add(x, out, mod[stream] + 5 * KD * 2, n);
    }
}
static void single_block(int l, int step) {
    const Gpu mod = s.mod_single + (size_t)step * 3 * KD * 2;
    klein_modulate(s.hidden, mod, 0, 1, s.normed, ALL);
    klein_proj(klein_weight("single_blocks.%d.linear1.weight", l), ALL, s.normed, s.big, FUSED, 0);
    heads(HEADS_PAIRS, s.big, qk_norm[DOUBLE + l][0][0], s.turn, s.hq, ALL, KHEADS, 0, RA, FUSED);
    heads(HEADS_PAIRS, s.big + KD * 2, qk_norm[DOUBLE + l][0][1], s.turn, s.hk, ALL, KHEADS, 0, RA, FUSED);
    heads(HEADS_PLAIN, s.big + 2 * KD * 2, 0, 0, s.hv, ALL, KHEADS, 0, RA, FUSED);
    attend(&(Attention){ALL, ALL, 0, 1, s.hq, s.hk, s.hv, RA, RA, s.cat, s.state, KHEADS, CAT});
    klein_swiglu(s.big + QKV * 2, FUSED, s.cat + KD * 2, CAT, KMLP, ALL);
    klein_proj(klein_weight("single_blocks.%d.linear2.weight", l), ALL, s.cat, s.out, KD, 0);
    klein_gate_add(s.hidden, s.out, mod + 2 * KD * 2, ALL);
}
void klein_transformer_step(int step, const uint16_t *latent, uint16_t *velocity) {
    uint16_t *in = host(s.latent);
    memcpy(in, latent, (size_t)N * KZ * 2);
    memset(in + (size_t)N * KZ, 0, (size_t)(whole(N, 64) - N) * KZ * 2);
    const Gpu image = ROW(s.hidden, KTEXT, KD, 4);
    gpu_begin();
    dense(s.in_weight, KD, KZ, s.latent, ROW(s.out, KTEXT, KD, 2), N, "");
    to_f32(0, ROW(s.out, KTEXT, KD, 2), image, N, KD);
    to_f32(0, s.txt, s.hidden, KTEXT, KD);
    for (int l = 0; l < DOUBLE; l++) { double_block(l, step); gpu_submit(); gpu_begin(); } // a submission a block: none holds the GPU for long
    for (int l = 0; l < SINGLE; l++) { single_block(l, step); gpu_submit(); gpu_begin(); }
    const Gpu mod = s.mod_out + (size_t)step * 2 * KD * 2;
    klein_modulate(image, mod, 0, 1, s.normed, N); // shift, then scale
    klein_proj(klein_weight("final_layer.linear.weight"), N, s.normed, s.out, KZ, 0);
    gpu_submit(); gpu_idle();
    memcpy(velocity, host(s.out), (size_t)N * KZ * 2);
}
