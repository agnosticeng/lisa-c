// lisa-image: FLUX.2 klein's text encoder, Qwen3 4B, over the prompt padded to KTEXT tokens. The transformer reads the
// rows after its blocks 9, 18 and 27 side by side, so the 9 blocks after those do not run. As in the reference, the
// padding's rows are computed too: each reads the prompt's tokens, not the padding before it.
#include "klein.h"

enum { ED = 2560, EH = 32, EKV = 8, EMLP = 9728 };
static const int taken[3] = {8, 17, 26}; // the blocks after which the transformer reads the rows (hidden_states 9, 18, 27)
static struct { Gpu hidden, normed, q, k, v, hq, hk, hv, context, gate, up, out, turn, norms; } s;
void klein_encoder_alloc(void) {
    const size_t R = KTEXT;
    s.hidden = alloc(R * ED * 4); s.normed = alloc(R * ED * 2); s.q = alloc(R * EH * IM_HD * 2); s.k = alloc(R * EKV * IM_HD * 2); s.v = alloc(R * EKV * IM_HD * 2);
    s.hq = alloc(R * EH * IM_HD * 2); s.hk = alloc(R * EKV * IM_HD * 2); s.hv = alloc(R * EKV * IM_HD * 2); s.context = alloc(R * EH * IM_HD * 2);
    s.gate = alloc(R * EMLP * 2); s.up = alloc(R * EMLP * 2); s.out = alloc(R * ED * 2); s.turn = alloc(R * 64 * 8);
    s.norms = alloc((size_t)KLAYERS * (2 * ED + 2 * IM_HD) * 2);
}

// The embedding table's rows of the tokens, as fp32 rows
static void dequantize(const Ten *t, int row, float *out) {
    const uint8_t *at = (const uint8_t *)data(t) + (size_t)row * rowb(t);
    const int n = (int)t->ne[0];
    if (t->ty == 0) memcpy(out, at, (size_t)n * 4);
    else if (t->ty == 30) for (int i = 0; i < n; i++) out[i] = f32(((const uint16_t *)at)[i]);
    else if (t->ty == 1) for (int i = 0; i < n; i++) out[i] = (float)((const _Float16 *)at)[i];
    else if (t->ty == 8) for (int i = 0; i < n; i += 32, at += 34) { // Q8_0: a half scale, 32 bytes
        const float d = (float)*(const _Float16 *)at;
        for (int j = 0; j < 32; j++) out[i + j] = d * (float)(int8_t)at[2 + j];
    } else if (t->ty == 14) for (int i = 0; i < n; i += 256, at += 210) { // Q6_K: 128 low nibbles, 64 bytes of high bits, 16 scales, a half
        const uint8_t *ql = at, *qh = at + 128; const int8_t *sc = (const int8_t *)(at + 192); const float d = (float)*(const _Float16 *)(at + 208);
        float *y = out + i;
        for (int half = 0; half < 2; half++, y += 128, ql += 64, qh += 32, sc += 8)
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                y[l] = d * sc[is] * (float)((int)((ql[l] & 15) | (qh[l] & 3) << 4) - 32);
                y[l + 32] = d * sc[is + 2] * (float)((int)((ql[l + 32] & 15) | (qh[l] >> 2 & 3) << 4) - 32);
                y[l + 64] = d * sc[is + 4] * (float)((int)((ql[l] >> 4) | (qh[l] >> 4 & 3) << 4) - 32);
                y[l + 96] = d * sc[is + 6] * (float)((int)((ql[l + 32] >> 4) | (qh[l] >> 6 & 3) << 4) - 32);
            }
    } else fatal("%s: its type %d is not one the text encoder reads", t->name, t->ty);
}

#define W(name) klein_weight("blk.%d." name ".weight", l)
void klein_encoder_run(const int *tok, int n, Gpu out) {
    const Ten *table = klein_weight("token_embd.weight");
    if (table->ne[0] != ED) fatal("the text encoder's rows are not %d wide", ED);
    float *h = host(s.hidden), *t = host(s.turn);
    for (int i = 0; i < KTEXT; i++) dequantize(table, tok[i], h + (size_t)i * ED);
    // RoPE over every row's place, the padding's too, dimensions i and i + 64 a pair
    for (int r = 0; r < KTEXT; r++) for (int d = 0; d < 64; d++) {
        const float a = (float)r * (1.0f / powf(1e6f, (float)(2 * d) / 128)); *t++ = cosf(a); *t++ = sinf(a); }
    Gpu norm_of[KLAYERS][4];
    for (int l = 0; l < KLAYERS; l++) {
        Gpu at = s.norms + (size_t)l * (2 * ED + 2 * IM_HD) * 2;
        norm_of[l][0] = klein_vector(W("attn_norm"), at); norm_of[l][1] = klein_vector(W("ffn_norm"), at + ED * 2);
        norm_of[l][2] = klein_vector(W("attn_q_norm"), at + 2 * ED * 2); norm_of[l][3] = klein_vector(W("attn_k_norm"), at + (2 * ED + IM_HD) * 2);
    }
    const int R = KTEXT, QW = EH * IM_HD, KW = EKV * IM_HD;
    for (int l = 0, next = 0; l < KLAYERS; l++) {
        gpu_begin();
        norm(RMS, norm_of[l][0], s.hidden, s.normed, R, ED);
        klein_proj(W("attn_q"), R, s.normed, s.q, QW, 0);
        klein_proj(W("attn_k"), R, s.normed, s.k, KW, 0);
        klein_proj(W("attn_v"), R, s.normed, s.v, KW, 0);
        heads(HEADS_HALVES, s.q, norm_of[l][2], s.turn, s.hq, R, EH, 0, R, 0);
        heads(HEADS_HALVES, s.k, norm_of[l][3], s.turn, s.hk, R, EKV, 0, R, 0);
        heads(HEADS_PLAIN, s.v, 0, 0, s.hv, R, EKV, 0, R, 0);
        attend(&(Attention){n, n, 1, EH / EKV, s.hq, s.hk, s.hv, R, R, s.context, 0, EH, 0});
        if (n < R) attend(&(Attention){R - n, n, 0, EH / EKV, s.hq + (size_t)n * IM_HD * 2, s.hk, s.hv, R, R, s.context + (size_t)n * QW * 2, 0, EH, 0});
        klein_proj(W("attn_output"), R, s.context, s.out, ED, 0);
        to_f32(1, s.out, s.hidden, R, ED);
        norm(RMS, norm_of[l][1], s.hidden, s.normed, R, ED);
        klein_proj(W("ffn_gate"), R, s.normed, s.gate, EMLP, 0);
        klein_proj(W("ffn_up"), R, s.normed, s.up, EMLP, 0);
        swiglu(s.gate, s.up, R, EMLP);
        klein_proj(W("ffn_down"), R, s.gate, s.out, ED, 0);
        to_f32(1, s.out, s.hidden, R, ED);
        if (l == taken[next]) klein_to_bf16(s.hidden, ED, out + (size_t)next++ * ED * 2, KCTX, R);
        gpu_submit();
    }
    gpu_idle();
}
