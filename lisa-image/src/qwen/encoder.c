// lisa-image: the text encoder, Qwen3-VL 8B's language model: 36 blocks, whose last one's output, before the final norm,
// is what the diffusion transformer reads. One pass over the prompt; nothing is cached. A picture's rows hold what the
// vision tower (vision.c) made of it.
#include "qwen.h"

enum { LAYERS = 36, KV_HEADS = 8 };
static struct { Gpu hidden, normed, q, k, v, hq, hk, hv, context, gate, up, turn, seen[LISA_DRAW_IMAGES_MAX][VISION_OUT]; } s;
void encoder_alloc(int tokens, const Picture *pictures, int count) {
    const size_t R = (size_t)whole(tokens, 128), row = R * IM_D * 2;
    s.hidden = alloc(row * 2); s.normed = alloc(row); s.q = alloc(row); s.k = alloc(row / 4); s.v = alloc(row / 4);
    s.hq = alloc(row); s.hk = alloc(row / 4); s.hv = alloc(row / 4); s.context = alloc(row); s.gate = alloc(row * 3); s.up = alloc(row * 3);
    s.turn = alloc(R * 64 * 8);
    int most = 0;
    for (int i = 0; i < count; i++) {
        const int slots = picture_rows(&pictures[i]);
        for (int k = 0; k < VISION_OUT; k++) s.seen[i][k] = alloc((size_t)whole(slots, 64) * IM_D * 2);
        if (4 * slots > most) most = 4 * slots;
    }
    if (count) vision_alloc(most);
}
#define W(values, name) weight_of(values, "model.language_model.layers.%d." name ".weight", l)
void encoder_run(const int *tok, int n, int skip, const Picture *pictures, int count, Gpu out) {
    const uint16_t *table = weight_host(weight("model.language_model.embed_tokens.weight"));
    uint32_t *h = host(s.hidden); float *t = host(s.turn); int first[LISA_DRAW_IMAGES_MAX]; const int slot = count ? picture_token() : -1;
    if (count) vision_open();
    for (int i = 0; i < count; i++) { vision_run(&pictures[i], s.seen[i]); dump(key("vision%d", i), s.seen[i][0], (size_t)picture_rows(&pictures[i]) * IM_D * 2); }
    for (int i = 0; i < n; i++) for (int d = 0; d < IM_D; d++) h[(size_t)i * IM_D + d] = (uint32_t)table[(size_t)tok[i] * IM_D + d] << 16;
    // The rows' places, on three axes that take the angles in turn: text advances on all together; a picture's rows hold
    // the first and count its rows and columns on the two others, and the text after it goes on past the longer side.
    for (int i = 0, seen = 0, place = 0; i < n;) {
        const int picture = seen < count && tok[i] == slot, w = picture ? pictures[seen].w / 32 : 1, rows = picture ? picture_rows(&pictures[seen]) : 1;
        for (int r = 0; r < rows; r++) {
            const int at[3] = {place, place + (picture ? r / w : 0), place + (picture ? r % w : 0)};
            for (int d = 0; d < 64; d++) { const double a = at[d < 60 ? d % 3 : 0] / pow(5e6, d / 64.0); *t++ = (float)cos(a); *t++ = (float)sin(a); }
        }
        if (picture) { first[seen++] = i; place += rows / w > w ? rows / w : w; } else place++;
        i += rows;
    }
    if (count) {
        gpu_begin();
        for (int i = 0; i < count; i++) to_f32(0, s.seen[i][0], s.hidden + (size_t)first[i] * IM_D * 4, picture_rows(&pictures[i]), IM_D);
        gpu_submit();
    }
    const int R = whole(n, 128);
    clear_rows(s.hv, KV_HEADS, R, n, R);
    const int64_t DD = (int64_t)IM_D * IM_D, DM = (int64_t)IM_D * IM_MLP;
    for (int l = 0; l < LAYERS; l++) {
        if (l % 6 == 0) gpu_begin();
        norm(RMS, W(IM_D, "input_layernorm"), s.hidden, s.normed, n, IM_D);
        dense(W(DD, "self_attn.q_proj"), IM_D, IM_D, s.normed, s.q, n, "");
        dense(W(DD / 4, "self_attn.k_proj"), IM_D / 4, IM_D, s.normed, s.k, n, "");
        dense(W(DD / 4, "self_attn.v_proj"), IM_D / 4, IM_D, s.normed, s.v, n, "");
        heads(HEADS_HALVES, s.q, W(IM_HD, "self_attn.q_norm"), s.turn, s.hq, n, IM_HEADS, 0, R, 0);
        heads(HEADS_HALVES, s.k, W(IM_HD, "self_attn.k_norm"), s.turn, s.hk, n, KV_HEADS, 0, R, 0);
        heads(HEADS_PLAIN, s.v, 0, 0, s.hv, n, KV_HEADS, 0, R, 0);
        attend(&(Attention){n, n, 1, IM_HEADS / KV_HEADS, s.hq, s.hk, s.hv, R, R, s.context, 0, IM_HEADS, 0});
        dense(W(DD, "self_attn.o_proj"), IM_D, IM_D, s.context, s.hidden, n, "_residual");
        norm(RMS, W(IM_D, "post_attention_layernorm"), s.hidden, s.normed, n, IM_D);
        dense(W(DM, "mlp.gate_proj"), IM_MLP, IM_D, s.normed, s.gate, n, "");
        dense(W(DM, "mlp.up_proj"), IM_MLP, IM_D, s.normed, s.up, n, "");
        swiglu(s.gate, s.up, n, IM_MLP);
        dense(W(DM, "mlp.down_proj"), IM_D, IM_MLP, s.gate, s.hidden, n, "_residual");
        for (int i = 0; i < count && l + 1 < VISION_OUT; i++) to_f32(1, s.seen[i][l + 1], s.hidden + (size_t)first[i] * IM_D * 4, picture_rows(&pictures[i]), IM_D);
        if (l % 6 == 5) gpu_submit();
    }
    gpu_idle();
    memmove(host(out), (float *)host(s.hidden) + (size_t)skip * IM_D, (size_t)(n - skip) * IM_D * 4);
}
