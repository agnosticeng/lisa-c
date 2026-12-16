// lisa-image: the diffusion transformer, 32 blocks over the prompt's rows, then the image's, one a latent pixel. The
// prompt's rows read only themselves and are modulated as at time 0, so their keys and values are the same at every
// step: transformer_prompt computes them once, and a step runs the image's rows alone.
#include "image.h"

enum { LAYERS = 32 };
static struct { // scale and gate rows of each time: the steps', then 0 for the prompt
    Gpu times, embedded, modulation, out_scale, turn, hidden, normed, x, q, k, v, hq, hk, hv, context, out, gate, up, prefix, latent, in_weight, state;
} s;
static int P, H, N, K, R, steps; // the prompt's rows, the latent height, the image's rows, all in whole key tiles, the image's in whole tiles
static int PR;                   // the prompt's in whole key tiles
void transformer_alloc(int rows, int h, int w, int n) {
    P = rows; H = h; N = h * w; steps = n; K = whole(P + N, 128); R = whole(N, 64); PR = whole(P, 128);
    const size_t most = (size_t)(R > PR ? R : PR), row = most * IM_D * 2, keys = (size_t)K * IM_D * 2;
    s.times = alloc(64 * 256 * 2); s.embedded = alloc(64 * IM_D * 2); s.modulation = alloc((size_t)64 * 4 * IM_D * 2); s.out_scale = alloc(64 * IM_D * 2);
    s.turn = alloc((size_t)(P + N) * 64 * 8); s.hidden = alloc(row * 2); s.normed = alloc(row); s.x = alloc(row);
    s.q = alloc(row); s.k = alloc(row); s.v = alloc(row); s.hq = alloc(row); s.hk = alloc(keys); s.hv = alloc(keys);
    s.state = alloc(attend_bytes(R)); s.context = alloc(row); s.out = alloc(row); s.gate = alloc(row * 3); s.up = alloc(row * 3);
    s.prefix = alloc((size_t)LAYERS * 2 * PR * IM_D * 2); s.latent = alloc((size_t)R * 128 * 2); s.in_weight = alloc((size_t)IM_D * 128 * 2);
}
static uint16_t bf16(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)((u + 0x7fffu + (u >> 16 & 1u)) >> 16); }
static float f32(uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static void silu(Gpu at, size_t n) { uint16_t *v = host(at); for (size_t i = 0; i < n; i++) { const float x = f32(v[i]); v[i] = bf16(x / (1 + expf(-x))); } }

// The modulations of every step, and the rows' places: text advances on the three axes together; the image's rows hold
// the first where the text stopped, and count the two others from its middle.
void transformer_open(const float *sigmas, int n) {
    uint16_t *t = host(s.times);
    memset(t, 0, 64 * 256 * 2);
    for (int i = 0; i <= n; i++) { // the reference's times go through bf16 twice: as thousandths, then as they are
        const float time = i < n ? f32(bf16(f32(bf16(sigmas[i] * 1000)) / 1000)) : 0;
        for (int d = 0; d < 128; d++) {
            const float a = 1000 * time * (float)exp(-log(10000.0) * d / 128);
            t[i * 256 + d] = bf16(cosf(a)); t[i * 256 + 128 + d] = bf16(sinf(a));
        }
    }
    const int64_t DD = (int64_t)IM_D * IM_D;
    gpu_begin(); dense(weight_of(IM_D * 256, "time_text_embed.timestep_embedder.linear_1.weight"), IM_D, 256, s.times, s.normed, n + 1, ""); gpu_submit(); gpu_idle();
    silu(s.normed, (size_t)(n + 1) * IM_D);
    gpu_begin(); dense(weight_of(DD, "time_text_embed.timestep_embedder.linear_2.weight"), IM_D, IM_D, s.normed, s.embedded, n + 1, ""); gpu_submit(); gpu_idle();
    silu(s.embedded, (size_t)(n + 1) * IM_D);
    gpu_begin();
    dense(weight_of(4 * DD, "modulation.1.weight"), 4 * IM_D, IM_D, s.embedded, s.modulation, n + 1, "");
    dense(weight_of(DD, "norm_out.linear.weight"), IM_D, IM_D, s.embedded, s.out_scale, n + 1, "");
    gpu_submit(); gpu_idle();

    const int W = N / H, axis[3] = {8, 28, 28};
    float *turn = host(s.turn);
    for (int r = 0; r < P + N; r++) {
        const int y = (r - P) / W, x = (r - P) % W;
        const int at[3] = {r < P ? r : P, r < P ? r : y - (H - H / 2), r < P ? r : x - (W - W / 2)};
        for (int a = 0; a < 3; a++) for (int d = 0; d < axis[a]; d++) { const double v = at[a] / pow(10000, (double)d / axis[a]); *turn++ = (float)cos(v); *turn++ = (float)sin(v); }
    }
    for (int l = 0; l < LAYERS; l++) clear_rows(s.prefix + ((size_t)l * 2 + 1) * PR * IM_D * 2, IM_HEADS, PR, P, PR);
    clear_rows(s.hv, IM_HEADS, K, P + N, K);
    memset(host(s.latent), 0, (size_t)R * 128 * 2);
    const uint16_t *in = weight_host(weight("img_in.weight")); // [IM_D][IM_Z], in rows of 128
    uint16_t *to = host(s.in_weight);
    memset(to, 0, (size_t)IM_D * 128 * 2);
    for (int i = 0; i < IM_D; i++) memcpy(to + i * 128, in + i * IM_Z, IM_Z * 2);
}

#define W(values, name) weight_of(values, "transformer_blocks.%d." name ".weight", l)
static Gpu prefix(int l, int values) { return s.prefix + ((size_t)l * 2 + (size_t)values) * PR * IM_D * 2; }
static void block(int l, int time, int rows, int prompt) {
    const int64_t DD = (int64_t)IM_D * IM_D, DM = (int64_t)IM_D * IM_MLP;
    const Gpu mod = s.modulation + (size_t)time * 4 * IM_D * 2, turn = s.turn + (prompt ? 0 : (size_t)P * 64 * 8);
    const uint32_t width = IM_D;
    const int stride = prompt ? PR : K, first = prompt ? 0 : P;
    const Gpu k = prompt ? prefix(l, 0) : s.hk, v = prompt ? prefix(l, 1) : s.hv;
    norm(LAYER_PLUS, mod, s.hidden, s.normed, rows, IM_D);
    dense(W(DD, "attn.to_q"), IM_D, IM_D, s.normed, s.q, rows, "");
    dense(W(DD, "attn.to_k"), IM_D, IM_D, s.normed, s.k, rows, "");
    dense(W(DD, "attn.to_v"), IM_D, IM_D, s.normed, s.v, rows, "");
    if (!prompt) {
        const uint32_t copy[2] = {(uint32_t)PR * IM_HD, (uint32_t)K * IM_HD};
        SP("im_copy_rows", GRID(P, IM_HEADS, 1, 32), copy, prefix(l, 0), k);
        SP("im_copy_rows", GRID(P, IM_HEADS, 1, 32), copy, prefix(l, 1), v);
    }
    heads(HEADS_PAIRS, s.q, W(IM_HD, "attn.norm_q"), turn, s.hq, rows, IM_HEADS, 0, whole(rows, 64));
    heads(HEADS_PAIRS, s.k, W(IM_HD, "attn.norm_k"), turn, k, rows, IM_HEADS, first, stride);
    heads(HEADS_PLAIN, s.v, 0, 0, v, rows, IM_HEADS, first, stride);
    attend(&(Attention){rows, first + rows, prompt, 1, s.hq, k, v, whole(rows, 64), stride, s.context, prompt ? 0 : s.state});
    dense(W(DD, "attn.to_out.0"), IM_D, IM_D, s.context, s.out, rows, "");
    SP("im_gate_add", GRID(rows, 1, 1, 256), width, s.hidden, s.out, mod + IM_D * 2);
    norm(LAYER_PLUS, mod + 2 * IM_D * 2, s.hidden, s.normed, rows, IM_D);
    dense(W(DM, "img_mlp.gate_layer"), IM_MLP, IM_D, s.normed, s.gate, rows, "");
    dense(W(DM, "img_mlp.proj"), IM_MLP, IM_D, s.normed, s.up, rows, "");
    swiglu(s.gate, s.up, rows);
    dense(W(DM, "img_mlp.out"), IM_D, IM_MLP, s.gate, s.out, rows, "");
    SP("im_gate_add", GRID(rows, 1, 1, 256), width, s.hidden, s.out, mod + 3 * IM_D * 2);
}
static void to_f32(Gpu x, Gpu y, int rows) { const uint32_t none = 0; SP("im_to_f32", GRID(rows * (IM_D / 1024), 1, 1, 256), none, x, y); }

void transformer_prompt(Gpu text, int rows) {
    const int64_t DD = (int64_t)IM_D * IM_D;
    if (rows != P) fatal("the prompt has %d rows, not %d", rows, P);
    gpu_begin();
    norm(RMS_PLUS, weight_of(IM_D, "txt_in.text_norm.weight"), text, s.normed, P, IM_D);
    dense(weight_of(DD, "txt_in.in_layer.weight"), IM_D, IM_D, s.normed, s.x, P, "_gelu_tanh");
    dense(weight_of(DD, "txt_in.out_layer.weight"), IM_D, IM_D, s.x, s.out, P, "");
    to_f32(s.out, s.hidden, P);
    for (int l = 0; l < LAYERS; l++) block(l, steps, P, 1);
    gpu_submit(); gpu_idle();
}
void transformer_step(int step, const float *latent, float *velocity) {
    uint16_t *in = host(s.latent);
    for (int r = 0; r < N; r++) for (int z = 0; z < IM_Z; z++) in[r * 128 + z] = bf16(latent[r * IM_Z + z]); // the 64 others stay 0
    gpu_begin();
    dense(s.in_weight, IM_D, 128, s.latent, s.out, N, "");
    to_f32(s.out, s.hidden, N);
    for (int l = 0; l < LAYERS; l++) { // a submission a block: none holds the GPU for long
        block(l, step, N, 0);
        gpu_submit(); gpu_begin();
    }
    norm(LAYER_PLUS, s.out_scale + (size_t)step * IM_D * 2, s.hidden, s.normed, N, IM_D);
    dense(weight_of(IM_Z * IM_D, "proj_out.weight"), IM_Z, IM_D, s.normed, s.out, N, "");
    gpu_submit(); gpu_idle();
    const uint16_t *v = host(s.out);
    for (size_t i = 0; i < (size_t)N * IM_Z; i++) velocity[i] = f32(v[i]);
}
