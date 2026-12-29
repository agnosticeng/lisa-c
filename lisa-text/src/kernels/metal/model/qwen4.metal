// lisa-core Metal kernels for Qwen 4: embeddings, PLE, norms, copies and verify rollback (attention and QSA: Splash's, kernels/).
#include "kernels/metal/common/prelude.h"

// Token embedding into the four streams. p0 table, p1 tokens, p2 residual; i1 row bytes.
kernel void embed(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]]) {
    int tok = max(SES(a.p[1], const int, t)[RCELL(t)], 0); // an image's row (below 0): image_rows writes it next
    float w[32];
    deq32(P(const uchar, 0) + (long)tok * a.i[1], c, w);
    device float *r = P(float, 2) + t * 8192 + c * 32;
    for (int s = 0; s < 4; s++) for (int i = 0; i < 32; i++) r[s * 2048 + i] = w[i];
}

// An image's rows (bf16, p0) into the four streams of the residual p1 from row i0 on. Grid rows, 128 threads.
kernel void image_rows(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const bfloat4 *x = (device const bfloat4 *)a.p[0] + t * 512;
    device float4 *r = (device float4 *)a.p[1] + (t + a.i[0]) * 2048;
    for (int c = ti; c < 512; c += 128) for (int s = 0; s < 4; s++) r[s * 512 + c] = float4(x[c]);
}

#pragma METAL fp math_mode(relaxed)

// RMS norm of rows of i0 values (a multiple of 512, at most 4096): y = x / rms * w[row % i1]. p0 x, p1 y (row stride
// i2), p2 w; f0 epsilon. Grid rows, 128 threads, each a float4 of the row a step.
kernel void rms(constant A &a [[buffer(0)]], uint row [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    const int D = a.i[0], nv = D / 512;
    device const float4 *x = (device const float4 *)(P(const float, 0) + row * D), *w = (device const float4 *)(P(const float, 2) + (row % a.i[1]) * D);
    device float4 *y = (device float4 *)(P(float, 1) + row * a.i[2]);
    float4 xv[8], wv[8];
    float s = 0;
    UNROLL for (int k = 0; k < 8; k++) if (k < nv) { xv[k] = x[ti + k * 128]; wv[k] = w[ti + k * 128]; }
    UNROLL for (int k = 0; k < 8; k++) if (k < nv) s += dot(xv[k], xv[k]);
    const float r = rsqrt(tg_sum(s, red, sg, ln, 4) / D + a.f[0]);
    UNROLL for (int k = 0; k < 8; k++) if (k < nv) y[ti + k * 128] = xv[k] * r * wv[k];
}

// Each row's 16 rows of the PLE n-gram table (TY: IQ4_NL, Q8_0 or bf16; 128 values), which the host gathered (ple_gather), in bf16. p0 the
// table rows [T][16], p1 the embedding [T][2048]. Grid T, 128 threads, 2 for each of 16 heads x 4 chunks.
kernel void ple_rows(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int h = ti >> 3, c = (ti & 7) >> 1;
    if (ti & 1) return;
    float w[32];
    deq32(P(const uchar, 0) + ((long)t * 16 + h) * (TY == 20 ? 72 : TY == 8 ? 136 : 256), c, w);
    for (int i = 0; i < 32; i++) P(bfloat, 1)[t * 2048 + h * 128 + c * 32 + i] = bfloat(w[i]); // bf16 rows, as gguf_embed
}

#pragma METAL fp math_mode(safe)

// PLE causal conv (kernel 4, dilation 3) + SiLU, added with the gated value into the streams; each run of rows on its
// session's history. Grid 32, 256 threads (one channel each). p0 normed [T][8192], p1 gated, p2 weight f16 or bf16 (TY) [8192][4],
// p3 history [9][8192], p4 residual, p5 per-row histories or 0 (single session); i0 T.
kernel void ple_conv(constant A &a [[buffer(0)]], uint tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int c = tg * 256 + ti, T = a.i[0];
    device const bfloat *xn = P(const bfloat, 0); // the bf16 convolution inputs (ngram_embedding_gate)
    float w[4];
    for (int k = 0; k < 4; k++) w[k] = TY == 30 ? (float)P(const bfloat, 2)[c * 4 + k] : (float)P(const half, 2)[c * 4 + k];
    for (int t0 = 0, t1; t0 < T; t0 = t1) {
        for (t1 = t0 + 1; t1 < T && ROW(t1).x == ROW(t0).x; t1++) {}
        device float *hist = SES(a.p[3], float, t0);
        float hv[9];
        for (int k = 0; k < 9; k++) hv[k] = hist[k * 8192 + c];
        // the input j rows back on row t's path: its run's rows, in a verify tree its ancestors, then the history
        auto back = [&](int t, int j) {
            const int e = (TON ? TDEP(t) : t - t0) - j;
            return e >= 0 ? (float)xn[(t0 + (TON ? TANC(t, e) : e)) * 8192 + c] : hv[9 + e];
        };
        for (int t = t0; t < t1; t++) {
            float s = 0;
            for (int k = 0; k < 4; k++) s += w[k] * back(t, (3 - k) * 3);
            P(float, 4)[t * 8192 + c] += P(const float, 1)[t * 8192 + c] + silu(s);
            if (a.p[5] && (t < T - 1 || TON)) for (int k = 0; k < 9; k++) P(float, 5)[(t * 9 + k) * 8192 + c] = back(t, 8 - k);
        }
        if (TON) continue; // as gdn's state
        for (int l = 0; l < 8; l++) // a state the forward captures inside it: the history after row i(1 + l) - 1 into slot l of p6
            if (a.i[1 + l] > t0 && a.i[1 + l] <= t1)
                for (int k = 0; k < 9; k++) P(float, 6)[(long)l * a.i[9] + k * 8192 + c] = back(a.i[1 + l] - 1, 8 - k);
        float last[9]; // the history after the run's last row
        for (int k = 0; k < 9; k++) last[k] = back(t1 - 1, 8 - k);
        for (int k = 0; k < 9; k++) hist[k * 8192 + c] = last[k];
    }
}
// The PLE history after each lane's kept path (Splash's ngram_embedding_commit): the nine inputs up to the path's last
// row, from the verify's inputs p0 along the path (p2, its rows in order), then the history before them. p1 the
// histories (session 0's), p3 the lanes' parameters (dtree's: session at 2, first row at 3), p4 their outcomes (the rows
// kept at 0). Grid (32, lanes), 256 threads.
kernel void ple_commit(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int c = tg.x * 256 + ti, l = tg.y, kept = P(const int, 4)[l * 32];
    device const int *par = P(const int, 3) + l * 4, *path = P(const int, 2) + l * 16;
    device float *hist = (device float *)(a.p[1] + (ulong)par[2] * (ulong)a.p[10]);
    device const bfloat *xn = P(const bfloat, 0) + (long)par[3] * 8192;
    float v[9];
    for (int k = 0; k < 9; k++) {
        const int e = kept - 9 + k; // the path's row, or the history's row 9 + e
        v[k] = e >= 0 ? (float)xn[(long)path[e] * 8192 + c] : hist[(9 + e) * 8192 + c];
    }
    for (int k = 0; k < 9; k++) hist[k * 8192 + c] = v[k];
}
#pragma METAL fp math_mode(relaxed)

// p0 to p1, i0 16-byte words.
kernel void wcopy(constant A &a [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    if ((int)t < a.i[0]) ((device uint4 *)a.p[1])[t] = ((device const uint4 *)a.p[0])[t];
}
// Copy residual rows (8192 floats). i0 mode: 0 Y[t] = X[ids[t]]; 1 the row's session's Y = X[ids[t]]; 2 Y[t] = the
// row's session's X. p0 X, p1 Y, p2 ids. Grid T, 256 threads.
kernel void hcopy(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int md = a.i[0];
    device const float4 *x = (device const float4 *)(md == 2 ? SES(a.p[0], const float, t) : P(const float, 0) + (long)P(const int, 2)[t] * 8192);
    device float4 *y = (device float4 *)(md == 1 ? SES(a.p[1], float, t) : P(float, 1) + (long)t * 8192);
    for (int c = ti; c < 2048; c += 256) y[c] = x[c];
}

// Gather rows: Y[t] = X[ids[t]], i0 floats a row (a multiple of 4). p0 X, p1 Y, p2 ids. Grid T, 256 threads.
kernel void rowcopy(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const float4 *x = (device const float4 *)(P(const float, 0) + (long)P(const int, 2)[t] * a.i[0]);
    device float4 *y = (device float4 *)(P(float, 1) + (long)t * a.i[0]);
    for (int c = ti; c < a.i[0] / 4; c += 256) y[c] = x[c];
}
