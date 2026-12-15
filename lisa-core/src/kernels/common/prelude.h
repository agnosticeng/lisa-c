// lisa-core Metal kernels, common part: arguments, constants, GGUF block dequantization (see NOTICE at the repository root).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;

struct A { device char *p[12]; int i[12]; float f[4]; };
// Every dispatch also gets the row table (p11: session and position of each row) and the session stride in bytes (p10):
// a session's buffers sit at the session-0 address plus session * stride.
#define ROW(t) (((device const int2 *)a.p[11])[t])
#define SES(ptr, T, t) ((device T *)((device char *)(ptr) + (ulong)ROW(t).x * (ulong)a.p[10]))
// Verify trees (DFlash2's, as Splash verifies a draft's tree; one a lane, each lane a session's rows in a run): the
// 4096 bytes before the row table hold their header (ops.h ROWS_*), int on, then from byte 16 a row of 16 bytes per row
// (128 rows): the row of its ancestor at each depth (its own at its depth), counted from its lane's first row; from
// byte 2080 the lanes; from byte 3072 Splash's tree
// rows (a row's ancestors as a mask, then its parent | its depth << 16). A tree row's position (ROW(t).y) is its
// lane's base (its anchor's position) + its depth; it lives in cell base + its row in its lane of its session's
// caches and token array, and reads the cells of its ancestors. Off (on 0): row t lives at ROW(t).y.
#define TON (((device const int *)(a.p[11] - 4096))[0])
#define TDEP(t) ((int)(((device const uint *)(a.p[11] - 1024))[2 * (t) + 1] >> 16))
#define TBASE(t) (ROW(t).y - TDEP(t))
#define TANC(t, d) ((int)((device const uchar *)(a.p[11] - 4096))[16 + (t) * 16 + (d)])
#define RCELL(t) (TON ? TBASE(t) + TANC(t, TDEP(t)) : ROW(t).y)                             // row t's own cell
#define TCELL(t, q) (TON && (q) >= TBASE(t) ? TBASE(t) + TANC(t, (q) - TBASE(t)) : (q))     // the cell row t reads for position q
constant int TY [[function_constant(0)]]; // GGUF tensor type of the weight

#define UNROLL _Pragma("clang loop unroll(full)")
#define P(T, k) ((device T *)a.p[k])
constant float KV4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
inline float silu(float x) { return x / (1.f + exp(-x)); }
inline float h16(device const uchar *b) { return (float)*(device const half *)b; }
// One word written: the GPU operation that applies a lapsed residency set's end (metal.m, res_beat).
kernel void rkick(device uint *b [[buffer(0)]]) { b[0] = 0; }

// The 32 weights of chunk c (values 32c..32c+31) of a row.
inline void deq32(device const uchar *w, int c, thread float *o) {
    if (TY == 0) { for (int i = 0; i < 32; i++) o[i] = ((device const float *)w)[c * 32 + i]; }
    else if (TY == 1) { for (int i = 0; i < 32; i++) o[i] = ((device const half *)w)[c * 32 + i]; }
    else if (TY == 30) { for (int i = 0; i < 32; i++) o[i] = ((device const bfloat *)w)[c * 32 + i]; }
    else if (TY == 8) { // Q8_0
        device const uchar *b = w + c * 34; float d = h16(b);
        device const ushort *q = (device const ushort *)(b + 2); // blocks of 34 bytes: 2-byte aligned
        for (int i = 0; i < 16; i++) { ushort v = q[i]; o[2 * i] = d * (float)(char)(v & 255); o[2 * i + 1] = d * (float)(char)(v >> 8); }
    } else if (TY == 20) { // IQ4_NL
        device const uchar *b = w + c * 18; float d = h16(b);
        for (int i = 0; i < 16; i++) { uchar q = b[2 + i]; o[i] = d * KV4[q & 15]; o[i + 16] = d * KV4[q >> 4]; }
    } else {
        int j = c & 7;
        if (TY == 12 || TY == 13) { // Q4_K, Q5_K
            device const uchar *b = w + (c >> 3) * (TY == 12 ? 144 : 176), *s = b + 4;
            int sc, mn;
            if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; }
            else { sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
            float d = h16(b) * sc, m = h16(b + 2) * mn; int sh = (j & 1) * 4;
            device const uint4 *qs = (device const uint4 *)(b + (TY == 12 ? 16 : 48) + 32 * (j >> 1)), *qh = (device const uint4 *)(b + 16);
            uint4 v0 = qs[0], v1 = qs[1], h0 = TY == 13 ? qh[0] : 0, h1 = TY == 13 ? qh[1] : 0; // 16-byte aligned blocks
            uint qv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w}, hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            for (int i = 0; i < 8; i++) {
                uint u = (qv[i] >> sh) & 0x0f0f0f0fu, hh = TY == 13 ? ((hv[i] >> j) & 0x01010101u) << 4 : 0;
                u |= hh;
                for (int k = 0; k < 4; k++) o[4 * i + k] = d * (float)((u >> (8 * k)) & 255) - m;
            }
        } else if (TY == 14) { // Q6_K
            device const uchar *b = w + (c >> 3) * 210; int h = j >> 2, p = j & 3;
            device const uchar *ql = b + 64 * h + 32 * (p & 1), *qh = b + 128 + 32 * h;
            device const char *sc = (device const char *)(b + 192) + 8 * h + 2 * p; float d = h16(b + 208);
            device const ushort *l2 = (device const ushort *)ql, *h2 = (device const ushort *)qh; // 2-byte aligned
            for (int i = 0; i < 16; i++) {
                uint l = l2[i], h = h2[i], u = ((l >> (4 * (p >> 1))) & 0x0f0fu) | (((h >> (2 * p)) & 0x0303u) << 4);
                float ds = d * sc[i >> 3];
                o[2 * i] = ds * ((int)(u & 255) - 32); o[2 * i + 1] = ds * ((int)(u >> 8) - 32);
            }
        } else if (TY == 23) { // IQ4_XS
            device const uchar *b = w + (c >> 3) * 136; ushort sh = *(device const ushort *)(b + 2);
            int ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4);
            float d = h16(b) * (ls - 32); device const uint2 *qs = (device const uint2 *)(b + 8 + 16 * j); // 8-byte aligned
            uint2 v0 = qs[0], v1 = qs[1]; uint qv[4] = {v0.x, v0.y, v1.x, v1.y};
            for (int i = 0; i < 4; i++) for (int k = 0; k < 4; k++) {
                uint q = (qv[i] >> (8 * k)) & 255; o[4 * i + k] = d * KV4[q & 15]; o[4 * i + k + 16] = d * KV4[q >> 4];
            }
        }
    }
}

inline float tg_sum(float v, threadgroup float *red, ushort sg, ushort ln, int nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (int i = 0; i < nsg; i++) s += red[i];
    return s;
}
// Splash keeps every draft activation in bf16 (draft.metal: bfloat rows between its kernels, fp32 inside them): a value
// as the bf16 it would be stored as.
inline float bf(float x) { return float(bfloat(x)); }
