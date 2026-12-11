// lisa-core Metal kernels: projections (matrix-vector and matrix units), norms, greedy picks.
// Kernels whose code depends on the number of rows (a row-count specialization or a loop over rows) compile in safe
// math: relaxed mode may contract each specialization or loop version differently, and verify rows must equal serial rows.
#pragma METAL fp math_mode(safe)

// y = W x for TT tokens. p0 W, p1 x, p2 y, p3 aux, p4 W2 or norm weights, p5 expert ids, p6 residual or norms.
// i0 K, i1 N, i2 row bytes, i4 expert bytes, i5 slots per x row, i6 x stride, i7 y stride, i8 aux; f0 epsilon.
// MD 0 plain; 1 hyper down: x is the raw four streams, each RMS-normed here (weights p3),
// the norms of every token written to p6 by threadgroup 0; then /4, SiLU on rows < i8; 2 hyper up + stream mix of
// the normed streams, rebuilt from the raw ones (p3, stride i8), their weights (p4) and norms (p6); 3 residual combine
// (aux = injection, stride i8); 4 SwiGLU of W and W2 rows.
// Hyper-connection stream norms: thread ti (of 128) sums its squares of a 2048-value stream, and the four simdgroup sums
// combine in order. mv (MD 1) and hcnorm both use these, so their norms are equal bit for bit.
inline float hcsq(device const float *x, int ti) {
    device const float4 *r = (device const float4 *)x; float q = 0;
    for (int i = ti; i < 512; i += 128) q += dot(r[i], r[i]);
    return q;
}
inline float hcinv(threadgroup const float *red, int stride, int j, float eps) {
    float q = 0;
    for (int i = 0; i < 4; i++) q += red[i * stride + j];
    return rsqrt(q / 2048 + eps);
}
// The four stream norms of row tg (p0, rows i0 apart) into p1, for a hyper down of several rows (mv MD 1 with i9).
kernel void hcnorm(constant A &a [[buffer(0)]], uint tg [[threadgroup_position_in_grid]], uint ti [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4][32];
    for (int s = 0; s < 4; s++) { float q = simd_sum(hcsq(P(const float, 0) + tg * a.i[0] + s * 2048, ti)); if (ln == 0) red[sg][s] = q; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < 4) P(float, 1)[tg * 4 + ti] = hcinv(&red[0][0], 32, ti, a.f[0]);
}
kernel void mv(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
               ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4][256];
    const int K = a.i[0], N = a.i[1], nc = K / 32, L = min(32, nc), gl = ln % L, gi = ln / L, sk = sg % SK;
    const int rg = ((int)tg.x * (4 / SK) + sg / SK) * (32 / L) + gi;
    device const uchar *W = P(const uchar, 0), *W2 = P(const uchar, 4);
    device const float *x = P(const float, 1);
    device float *y = P(float, 2);
    int xo[8], yo[8]; // per token: x and y offsets
    for (int t = 0; t < TT; t++) xo[t] = t * a.i[6], yo[t] = t * a.i[7];
    if (a.p[5]) {
        long e = P(const int, 5)[tg.y];
        W += e * a.i[4]; W2 += e * a.i[4];
        x += (tg.y / a.i[5]) * a.i[6]; y += tg.y * a.i[7];
    }
    float inv[8][4]; // MD 1: each token's stream norms, from hcnorm (i9) or computed here
    if (MD == 1 && a.i[9]) { for (int t = 0; t < TT; t++) for (int s = 0; s < 4; s++) inv[t][s] = P(const float, 6)[t * 4 + s]; }
    else if (MD == 1) {
        const int ti = sg * 32 + ln;
        for (int t = 0; t < TT; t++) for (int s = 0; s < 4; s++) {
            float q = simd_sum(hcsq(x + xo[t] + s * 2048, ti));
            if (ln == 0) red[sg][t * 4 + s] = q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = 0; t < TT; t++) for (int s = 0; s < 4; s++) {
            inv[t][s] = hcinv(&red[0][0], 256, t * 4 + s, a.f[0]);
            if (tg.x == 0 && ti == t * 4 + s) P(float, 6)[t * 4 + s] = inv[t][s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // red is reused below
    }
    const bool live = MD == 2 ? rg < N / 4 : rg * NR < N;
    int rows[8];
    for (int k = 0; k < NR; k++) rows[k] = MD == 2 ? rg + k * (N / 4) : rg * NR + k;
    float acc[8][8], acc2[8][8];
    for (int k = 0; k < NR; k++) for (int t = 0; t < TT; t++) acc[k][t] = acc2[k][t] = 0;
    // Each lane walks its chunks 8 values at a time: the piece of x of every token is read once for the lane's rows,
    // and each (row, token) sum takes its products in the same order whatever TT and NR, so verify rows equal serial
    // rows.
    for (int c = gl + sk * L; live && c < nc; c += L * SK) {
        float2 ds[8], ds2[8]; // each row's scales of the chunk
        UNROLL for (int k = 0; k < NR; k++) {
            ds[k] = dscale(W + (long)min(rows[k], N - 1) * a.i[2], c);
            if (MD == 4) ds2[k] = dscale(W2 + (long)min(rows[k], N - 1) * a.i[2], c);
        }
        float4 na, nb;
        for (int q = 0; q < 4; q++) {
            if (MD == 1) { device const float4 *nv = (device const float4 *)(P(const float, 3) + c * 32 + q * 8); na = nv[0]; nb = nv[1]; }
            float4 xa[8], xb[8];
            UNROLL for (int t = 0; t < TT; t++) {
                device const float4 *xv = (device const float4 *)(x + xo[t] + c * 32 + q * 8);
                xa[t] = xv[0]; xb[t] = xv[1];
                if (MD == 1) { float r = inv[t][c >> 6]; xa[t] = xa[t] * r * na; xb[t] = xb[t] * r * nb; }
            }
            UNROLL for (int k = 0; k < NR; k++) {
                float w[8], w2[8];
                dpiece(W + (long)min(rows[k], N - 1) * a.i[2], c, q, ds[k], w);
                if (MD == 4) dpiece(W2 + (long)min(rows[k], N - 1) * a.i[2], c, q, ds2[k], w2);
                float4 wa = float4(w[0], w[1], w[2], w[3]), wb = float4(w[4], w[5], w[6], w[7]);
                float4 va = float4(w2[0], w2[1], w2[2], w2[3]), vb = float4(w2[4], w2[5], w2[6], w2[7]);
                UNROLL for (int t = 0; t < TT; t++) {
                    acc[k][t] += dot(xa[t], wa) + dot(xb[t], wb);
                    if (MD == 4) acc2[k][t] += dot(xa[t], va) + dot(xb[t], vb);
                }
            }
        }
    }
    for (int k = 0; k < NR; k++) for (int t = 0; t < TT; t++)
        for (int o = L / 2; o > 0; o >>= 1) {
            acc[k][t] += simd_shuffle_xor(acc[k][t], o);
            if (MD == 4) acc2[k][t] += simd_shuffle_xor(acc2[k][t], o);
        }
    if (SK > 1) { // the SK simdgroups of a row set split K: sum their partials
        int slot = ((sg / SK) * (32 / L) + gi) * NR * TT;
        for (int h = 0; h < (MD == 4 ? 2 : 1); h++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gl == 0 && sk) for (int k = 0; k < NR; k++) for (int t = 0; t < TT; t++)
                red[sk][slot + k * TT + t] = h ? acc2[k][t] : acc[k][t];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gl == 0 && !sk) for (int k = 0; k < NR; k++) for (int t = 0; t < TT; t++)
                for (int j = 1; j < SK; j++) { float v = red[j][slot + k * TT + t]; if (h) acc2[k][t] += v; else acc[k][t] += v; }
        }
    }
    if (gl || sk || !live) return;
    for (int t = 0; t < TT; t++) {
        if (MD == 2) {
            device const float *r = P(const float, 3) + t * a.i[8], *nw = P(const float, 4), *nr = P(const float, 6) + t * 4;
            float m = 0;
            for (int k = 0; k < NR; k++) m += r[rows[k]] * nr[k] * nw[rows[k]] * sig(acc[k][t]);
            y[t * a.i[7] + rg] = 0.25f * m;
            continue;
        }
        for (int k = 0; k < NR; k++) {
            int r = rows[k]; float v = acc[k][t];
            if (r >= N) break;
            if (MD == 0) y[yo[t] + r] = v;
            if (MD == 1) { v *= 0.25f; y[yo[t] + r] = r < a.i[8] ? silu(v) : v; }
            if (MD == 3) {
                device const float *inj = P(const float, 3) + t * a.i[8];
                device float *res = P(float, 6) + t * 4 * N;
                for (int s = 0; s < 4; s++) res[s * N + r] += v * 2.f * sig(inj[s]);
            }
            if (MD == 4) y[yo[t] + r] = silu(v) * acc2[k][t];
        }
    }
}

inline ushort2 mxcoord(ushort lane) { return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3)); }

// Splash's GGUF image (runtime/metal/abi/QuantFormat.h, MDGG0001): a [R, K] weight of G = K / 32 groups a row in tiles of
// 64 rows, plane0 [R / 64][G][64][IP0], plane1 [R / 64][G][64][IP1], meta [R / 64][G / IMG][64][IMB], R rounded up to
// 64. Inside a group, chunk c holds elements 4c..4c+3 and 16+4c..16+4c+3: the ones a lane of the matrix tile takes for
// a column. Q8_0 keeps its bytes; Q4_K, Q5_K and Q6_K 4-bit codes as pair words (pair p of chunk c: e0 at bit 4p, e1
// at 16 + 4p), Q5_K's fifth and Q6_K's high bits as bit strings; IQ4_XS its indices; meta the block's scale fields.
// af4g64 (TY 40, Splash's 4-bit draft) as Q4_K's codes, its meta a 64's half scale and bias. BF16 (TY 30, Splash's
// FmtFloat16): chunk c the 16-bit values of elements 4c..4c+3 then 16+4c..16+4c+3; meta an F32 scale g of 256, 1.
constant int IP0 = TY == 8 ? 32 : TY == 30 ? 64 : 16, IP1 = TY == 13 ? 4 : TY == 14 ? 8 : 0, IMB = TY == 8 ? 2 : TY == 23 ? 8 : TY == 14 ? 20 : TY == 40 || TY == 30 ? 4 : 16, IMG = TY == 8 ? 1 : TY == 40 ? 2 : 8;
inline ulong itile(uint row, uint unit, uint units) { return (ulong(row / 64) * units + unit) * 64 + row % 64; }
inline uint islot(uint e) { return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3); }
inline uint4 inib(uint w) { return (uint4(w) >> uint4(0, 4, 8, 12)) & 0x000F000Fu; }
inline uint ispread1(uint b) { return (b & 0x5555u) | ((b & 0xAAAAu) << 15); }
inline uint ispread2(uint b) { return (b & 0x3333u) | ((b & 0xCCCCu) << 14); }
inline uint ipack(uint x) { return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u); }

// repack: GGUF rows into the image, one thread per (row, group). p0 the tensor, p1 the image; i0 G, i1 R, i2 row bytes.
kernel void repack(constant A &a [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    const uint G = a.i[0], R = a.i[1], Rp = (R + 63) & ~63u;
    if (id >= G * R) return;
    const uint n = id / G, g = id % G, b = g / IMG, j = g % IMG;
    device const uchar *blk = P(const uchar, 0) + (ulong)n * a.i[2] + (ulong)b * (TY == 8 ? 34 : TY == 12 ? 144 : TY == 13 ? 176 : TY == 14 ? 210 : TY == 40 ? 36 : TY == 30 ? 512 : 136);
    device uchar *o0 = P(uchar, 1) + itile(n, g, G) * IP0, *o1 = P(uchar, 1) + (ulong)Rp * G * IP0 + itile(n, g, G) * IP1;
    device uchar *mt = P(uchar, 1) + (ulong)Rp * G * (IP0 + IP1) + itile(n, b, G / IMG) * IMB;
    uchar lo[32], hi[32];
    if (TY == 12 || TY == 13) { // pair word c is qs words c and 4 + c; the fifth bits, bit j of qh, to slots 8 (k % 4) + 4 (k / 4)
        device const uint *qs = (device const uint *)(blk + (TY == 12 ? 16 : 48) + (j / 2) * 32);
        for (uint c = 0; c < 4; c++) ((device uint *)o0)[c] = ipack((qs[c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) | ipack((qs[4 + c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) << 8;
        if (TY == 13) {
            device const uint *qh = (device const uint *)(blk + 16); uint bits = 0;
            for (uint k = 0; k < 8; k++) bits |= ((((qh[k] >> j) & 0x01010101u) * 0x204081u) >> 21 & 0xFu) << (8 * (k % 4) + 4 * (k / 4));
            *(device uint *)o1 = bits;
        }
        if (j == 0) for (uint i = 0; i < 4; i++) ((device uint *)mt)[i] = ((device const uint *)blk)[i];
    } else if (TY == 14) {
        const uint hb = j / 4, qt = j % 4;
        for (uint e = 0; e < 32; e++) { lo[islot(e)] = (blk[64 * hb + 32 * (qt & 1) + e] >> (4 * (qt >> 1))) & 15; hi[islot(e)] = (blk[128 + 32 * hb + e] >> (2 * qt)) & 3; }
        for (uint c = 0; c < 4; c++) { uint w = 0; for (uint i = 0; i < 8; i++) w |= uint(lo[8 * c + i]) << ((i & 1) * 16 + 4 * (i >> 1)); ((device uint *)o0)[c] = w; }
        for (uint w = 0; w < 2; w++) { uint v = 0; for (uint i = 0; i < 16; i++) v |= uint(hi[16 * w + i]) << (2 * i); ((device uint *)o1)[w] = v; }
        if (j == 0) { for (uint i = 0; i < 16; i++) mt[i] = blk[192 + i]; mt[16] = blk[208]; mt[17] = blk[209]; mt[18] = mt[19] = 0; }
    } else if (TY == 23) {
        for (uint l = 0; l < 16; l++) { const uchar q = blk[8 + 16 * j + l]; lo[islot(l)] = q & 15; lo[islot(16 + l)] = q >> 4; }
        for (uint w = 0; w < 4; w++) { uint v = 0; for (uint i = 0; i < 8; i++) v |= uint(lo[8 * w + i]) << (4 * i); ((device uint *)o0)[w] = v; }
        if (j == 0) for (uint i = 0; i < 8; i++) mt[i] = blk[i];
    } else if (TY == 40) { // as Q4_K's codes: value e of group j at bits 4 j of byte e
        device const uint *qs = (device const uint *)(blk + 4);
        for (uint c = 0; c < 4; c++) ((device uint *)o0)[c] = ipack((qs[c] >> (4 * j)) & 0x0F0F0F0Fu) | ipack((qs[4 + c] >> (4 * j)) & 0x0F0F0F0Fu) << 8;
        if (j == 0) *(device uint *)mt = *(device const uint *)blk;
    } else if (TY == 30) {
        device const ushort *x = (device const ushort *)(blk + 64 * j);
        ushort v[32];
        for (uint e = 0; e < 32; e++) v[islot(e)] = x[e];
        for (uint w = 0; w < 16; w++) ((device uint *)o0)[w] = uint(v[2 * w]) | uint(v[2 * w + 1]) << 16;
        if (j == 0) *(device float *)mt = 1.f;
    } else if (TY == 8) {
        for (uint e = 0; e < 32; e++) lo[islot(e)] = blk[2 + e];
        for (uint w = 0; w < 8; w++) ((device uint *)o0)[w] = uint(lo[4 * w]) | uint(lo[4 * w + 1]) << 8 | uint(lo[4 * w + 2]) << 16 | uint(lo[4 * w + 3]) << 24;
        mt[0] = blk[0]; mt[1] = blk[1];
    }
}

// The value of a 4-bit linear code pair word, as Splash's staged_linear: 1024 + code exactly in half, then s code + m.
inline half2 ilin(uint pair, float s, float m, int zero) {
    const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + zero)));
    return zero ? half2(code * s) : half2(fma(code, float2(s), float2(m)));
}
// Chunk c of group g of image row n (Splash's loadChunk, loadMeta, coef and dequant_chunk): lo elements 4c..4c+3, hi
// 16+4c..16+4c+3, each rounded once to half. tl: IQ4_XS's pair table.
// ichunk_at: the same from the payload and meta tile indices t and mt (itile) of the row's group and meta unit.
// Its words apart (Splash's staged walk): the payload (ipay: chunk c and its high bits) of each group, the meta
// unit (imeta) once for its IMG groups; idec the values.
inline uint4 ipay(device const uchar *img, uint Rp, uint G, ulong t, uint c) {
    if (TY == 30) return *(device const uint4 *)(img + t * 64 + 16 * c);
    if (TY == 8) return uint4(*(device const uint2 *)(img + t * 32 + 8 * c), 0, 0);
    return uint4(*(device const uint *)(img + t * 16 + 4 * c),
                 TY == 13 ? img[(ulong)Rp * G * 16 + t * 4 + c] : TY == 14 ? *(device const ushort *)(img + (ulong)Rp * G * 16 + t * 8 + 2 * c) : 0, 0, 0);
}
struct IMeta { uint4 m; uint d; };
inline IMeta imeta(device const uchar *img, uint Rp, uint G, ulong mt) {
    device const uchar *m = img + (ulong)Rp * G * (IP0 + IP1) + mt * IMB;
    IMeta r;
    if (TY == 8) { r.m = uint4(*(device const ushort *)m, 0, 0, 0); r.d = 0; }
    else if (TY == 14) { r.m = *(device const uint4 *)m; r.d = *(device const ushort *)(m + 16); }
    else if (TY == 23) { r.m = uint4(*(device const uint2 *)m, 0, 0); r.d = 0; }
    else if (TY == 40) { r.m = uint4(*(device const uint *)m, 0, 0, 0); r.d = 0; }
    else if (TY == 30) { r.m = 0; r.d = 0; } // g = 1
    else { r.m = *(device const uint4 *)m; r.d = 0; }
    return r;
}
inline void idec(uint4 pw, IMeta mm, uint j, threadgroup const half2 *tl, thread half4 &lo, thread half4 &hi) {
    if (TY == 30) { lo = half4(as_type<bfloat4>(pw.xy)); hi = half4(as_type<bfloat4>(pw.zw)); }
    else if (TY == 8) {
        const half s = as_type<half>(ushort(mm.m.x));
        lo = half4(as_type<char4>(pw.x)) * s; hi = half4(as_type<char4>(pw.y)) * s;
    } else if (TY == 12 || TY == 13) {
        uint4 p = inib(pw.x);
        if (TY == 13) p |= ((uint4(ispread1(uchar(pw.y))) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4;
        const uint4 h = mm.m; uint sc, mn;
        if (j < 4) { sc = (h.y >> (8 * j)) & 63u; mn = (h.z >> (8 * j)) & 63u; }
        else { const uint sh = 8 * (j - 4), w = h.w >> sh; sc = (w & 0xFu) | (((h.y >> sh) >> 6) & 3u) << 4; mn = ((w >> 4) & 0xFu) | (((h.z >> sh) >> 6) & 3u) << 4; }
        const float s = float(as_type<half>(ushort(h.x & 0xFFFF))) * float(sc), m = -float(as_type<half>(ushort(h.x >> 16))) * float(mn);
        lo = half4(ilin(p.x, s, m, 0), ilin(p.y, s, m, 0)); hi = half4(ilin(p.z, s, m, 0), ilin(p.w, s, m, 0));
    } else if (TY == 40) {
        const uint4 p = inib(pw.x);
        const float s = float(as_type<half>(ushort(mm.m.x & 0xFFFF))), m = float(as_type<half>(ushort(mm.m.x >> 16)));
        lo = half4(ilin(p.x, s, m, 0), ilin(p.y, s, m, 0)); hi = half4(ilin(p.z, s, m, 0), ilin(p.w, s, m, 0));
    } else if (TY == 14) {
        const uint4 p = inib(pw.x) | (((uint4(ispread2(ushort(pw.y))) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4);
        const float d = float(as_type<half>(ushort(mm.d)));
        const uint wsc = mm.m[j / 2] >> (16 * (j % 2)); // scales 2 j, 2 j + 1
        const float s0 = d * float(as_type<char>(uchar(wsc))), s1 = d * float(as_type<char>(uchar(wsc >> 8)));
        lo = half4(ilin(p.x, s0, 0, 32), ilin(p.y, s0, 0, 32)); hi = half4(ilin(p.z, s1, 0, 32), ilin(p.w, s1, 0, 32));
    } else if (TY == 23) {
        const uchar4 b = as_type<uchar4>(pw.x);
        const uint2 h = mm.m.xy; const uint sh = h.x >> 16;
        const int ls = int((h.y >> (4 * j)) & 0xF) | int(((sh >> (2 * j)) & 3) << 4);
        const float s = float(as_type<half>(ushort(h.x & 0xFFFF))) * float(ls - 32);
        lo = half4(half2(float2(tl[b.x]) * s), half2(float2(tl[b.y]) * s)); hi = half4(half2(float2(tl[b.z]) * s), half2(float2(tl[b.w]) * s));
    }
}
inline void ichunk_at(device const uchar *img, uint Rp, uint G, ulong t, ulong mt, uint j, uint c, threadgroup const half2 *tl, thread half4 &lo, thread half4 &hi) {
    idec(ipay(img, Rp, G, t, c), imeta(img, Rp, G, mt), j, tl, lo, hi);
}
inline void ichunk(device const uchar *img, uint Rp, uint G, uint n, uint g, uint c, threadgroup const half2 *tl, thread half4 &lo, thread half4 &hi) {
    ichunk_at(img, Rp, G, itile(n, g, G), itile(n, g / IMG, G / IMG), g % IMG, c, tl, lo, hi);
}

// A group of image row n as Splash's column tile reads it (F::load, F::loadMeta, dequant32_chunks): the payload words
// (w, plane 0 then plane 1) and the meta unit (m), loaded ahead, then the 32 values, v[i] elements 4i..4i+3, as ichunk.
struct IGrp { uint4 w0, w1, w2, w3; uint4 m0; uint m1; }; // w2, w3: BF16's second 32 bytes
// iload_f, igroup_f: the same for a weight of format F (the expert passes' shared slices, NR; F folds when inlined).
inline IGrp iload_f(int F, device const uchar *img, uint Rp, uint G, uint n, uint g) {
    const int IP0 = F == 8 ? 32 : F == 30 ? 64 : 16, IP1 = F == 13 ? 4 : F == 14 ? 8 : 0, IMB = F == 8 ? 2 : F == 23 ? 8 : F == 14 ? 20 : F == 40 || F == 30 ? 4 : 16, IMG = F == 8 ? 1 : F == 40 ? 2 : 8;
    const ulong t = itile(n, g, G);
    device const uchar *m = img + (ulong)Rp * G * (IP0 + IP1) + itile(n, g / IMG, G / IMG) * IMB;
    IGrp q;
    q.w0 = *(device const uint4 *)(img + t * IP0);
    if (F == 30) {
        q.w1 = *(device const uint4 *)(img + t * 64 + 16); q.w2 = *(device const uint4 *)(img + t * 64 + 32); q.w3 = *(device const uint4 *)(img + t * 64 + 48);
        q.m0 = 0; q.m1 = 0;
        return q;
    }
    q.w1 = F == 8 ? *(device const uint4 *)(img + t * 32 + 16) : F == 13 ? uint4(*(device const uint *)(img + (ulong)Rp * G * 16 + t * 4), 0, 0, 0)
         : F == 14 ? uint4(*(device const uint2 *)(img + (ulong)Rp * G * 16 + t * 8), 0, 0) : uint4(0);
    if (F == 8) { q.m0 = uint4(*(device const ushort *)m, 0, 0, 0); q.m1 = 0; }
    else if (F == 23) { q.m0 = uint4(*(device const uint2 *)m, 0, 0); q.m1 = 0; }
    else if (F == 40) { q.m0 = uint4(*(device const uint *)m, 0, 0, 0); q.m1 = 0; }
    else if (F == 14) { q.m0 = *(device const uint4 *)m; q.m1 = *(device const ushort *)(m + 16); }
    else { q.m0 = *(device const uint4 *)m; q.m1 = 0; }
    return q;
}
inline void igroup_f(int F, thread const IGrp &q, uint g, threadgroup const half2 *tl, thread half4 (&v)[8]) {
    const uint j = g % (F == 8 ? 1 : F == 40 ? 2 : 8);
    if (F == 30) {
        const uint4 wc[4] = {q.w0, q.w1, q.w2, q.w3};
        UNROLL for (int c = 0; c < 4; c++) { v[c] = half4(as_type<bfloat4>(wc[c].xy)); v[4 + c] = half4(as_type<bfloat4>(wc[c].zw)); }
    } else if (F == 8) {
        const half s = as_type<half>(ushort(q.m0.x));
        const uint wl[8] = {q.w0.x, q.w0.y, q.w0.z, q.w0.w, q.w1.x, q.w1.y, q.w1.z, q.w1.w};
        UNROLL for (int c = 0; c < 4; c++) { v[c] = half4(as_type<char4>(wl[2 * c])) * s; v[4 + c] = half4(as_type<char4>(wl[2 * c + 1])) * s; }
    } else if (F == 12 || F == 13) {
        const uint4 h = q.m0; uint sc, mn;
        if (j < 4) { sc = (h.y >> (8 * j)) & 63u; mn = (h.z >> (8 * j)) & 63u; }
        else { const uint sh = 8 * (j - 4), w = h.w >> sh; sc = (w & 0xFu) | (((h.y >> sh) >> 6) & 3u) << 4; mn = ((w >> 4) & 0xFu) | (((h.z >> sh) >> 6) & 3u) << 4; }
        const float s = float(as_type<half>(ushort(h.x & 0xFFFF))) * float(sc), mm = -float(as_type<half>(ushort(h.x >> 16))) * float(mn);
        UNROLL for (int c = 0; c < 4; c++) {
            uint4 p = inib(q.w0[c]);
            if (F == 13) p |= ((uint4(ispread1((q.w1.x >> (8 * c)) & 0xFFu)) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4;
            v[c] = half4(ilin(p.x, s, mm, 0), ilin(p.y, s, mm, 0)); v[4 + c] = half4(ilin(p.z, s, mm, 0), ilin(p.w, s, mm, 0));
        }
    } else if (F == 40) {
        const float s = float(as_type<half>(ushort(q.m0.x & 0xFFFF))), mm = float(as_type<half>(ushort(q.m0.x >> 16)));
        UNROLL for (int c = 0; c < 4; c++) {
            const uint4 p = inib(q.w0[c]);
            v[c] = half4(ilin(p.x, s, mm, 0), ilin(p.y, s, mm, 0)); v[4 + c] = half4(ilin(p.z, s, mm, 0), ilin(p.w, s, mm, 0));
        }
    } else if (F == 14) {
        const float d = float(as_type<half>(ushort(q.m1)));
        const float s0 = d * float(as_type<char4>(q.m0[j / 2])[2 * (j % 2)]), s1 = d * float(as_type<char4>(q.m0[j / 2])[2 * (j % 2) + 1]);
        UNROLL for (int c = 0; c < 4; c++) {
            const uint hb = ((c < 2 ? q.w1.x : q.w1.y) >> (16 * (c % 2))) & 0xFFFFu;
            const uint4 p = inib(q.w0[c]) | (((uint4(ispread2(hb)) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4);
            v[c] = half4(ilin(p.x, s0, 0, 32), ilin(p.y, s0, 0, 32)); v[4 + c] = half4(ilin(p.z, s1, 0, 32), ilin(p.w, s1, 0, 32));
        }
    } else if (F == 23) {
        const uint sh = q.m0.x >> 16;
        const int ls = int((q.m0.y >> (4 * j)) & 0xF) | int(((sh >> (2 * j)) & 3) << 4);
        const float s = float(as_type<half>(ushort(q.m0.x & 0xFFFF))) * float(ls - 32);
        UNROLL for (int c = 0; c < 4; c++) {
            const uchar4 b = as_type<uchar4>(q.w0[c]);
            v[c] = half4(half2(float2(tl[b.x]) * s), half2(float2(tl[b.y]) * s)); v[4 + c] = half4(half2(float2(tl[b.z]) * s), half2(float2(tl[b.w]) * s));
        }
    }
}
inline IGrp iload(device const uchar *img, uint Rp, uint G, uint n, uint g) { return iload_f(TY, img, Rp, G, n, g); }
inline void igroup(thread const IGrp &q, uint g, threadgroup const half2 *tl, thread half4 (&v)[8]) { igroup_f(TY, q, g, tl, v); }

// Decode projections on the matrix units (as Splash's matrix tile, Apache-2.0, see NOTICE): y = W x for up to 16 rows,
// one 16-row fragment of matmul2d(16, 32, 16), the weights decoded from Splash's GGUF image into the right operand's
// registers, x rows in half precision read from device memory (i10; past row i3 they read as zeros) or, from F32 rows,
// staged group by group in threadgroup memory (both round x once to half). A row's sums do not depend on the other rows (a
// row of the product reads only its own row of x), so a verify row equals the same row computed alone: every row count
// takes this one kernel. Grid (K splits x column tiles of 32, expert tiles or 1), 256 threads: the 8 simdgroups take
// every 8th 32-value group of the split's part of K, and their sums meet in threadgroup memory in simdgroup order;
// splits store their partials and the last to arrive adds them in split order.
// p0 W's image, p1 x, p2 y, p3 aux, p4 W2's image (MD 4) or norm weights (MD 1, 2), p5 expert tiles (as mm64), p6 residual (MD 3) or
// inverse stream norms (MD 1, 2), p7 partials, p8 counters, p9 y in half too, or 0; i0 K, i1 N, i3 rows, i4 image rows
// (rounded up to 64), i5 splits, i6 x stride, i7 y stride, i8 aux, i10 x in half (not MD 1). Expert tiles read their
// rows of x and y from tile row t0 on.
// MD 0 plain; 1 hyper down of the four raw streams x, which each threadgroup norms (weights p4; threadgroup 0 stores the
// inverse norms to p6): /4, SiLU on columns < i8; 2 hyper up and stream mix: N / 4 output columns, each the mix of its
// four streams' columns with the normed streams, rebuilt from the raw ones aux (stride i8), p4 and p6; 3 added into the
// four streams of p6 with the gates aux (stride i8), twice; 4 SwiGLU of W and W2; 5 the up pass of a gate/up pair,
// SiLU of the gate pass's output aux (stride i8) times W x (Splash's _g epilogue, EpUpWithGate).
kernel void mx(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
               ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    // each simdgroup's rows of its current group in half precision (the K walk), then each simdgroup's sums
    threadgroup float parts[8][16][32];
    threadgroup half (*xst)[16][32] = (threadgroup half (*)[16][32])&parts[0][0][0];
    threadgroup half2 tl[256]; // IQ4_XS: the value pair of each index byte
    threadgroup uint arrival;
    threadgroup float inv[16][4], red[8][16][4];
    // TT: 1 x in F32 staged in threadgroup memory, 2 x in half (i10), the matrix tile; 3 x in half, 4 x in F32, the
    // column tile (Splash's at 2 rows or fewer: a lane a column, each row's FMAs in registers)
    const bool XH = TT == 2 || TT == 3, COL = TT >= 3;
    const int K = a.i[0], G = K / 32, S = a.i[5], NP = MD == 2 ? 4 : MD == 4 ? 2 : 1;
    int N = a.i[1];
    // CA the dispatch's column tiles (a fused projection's: all its segments'), the split's and the counter's unit
    const int CA = ((MD == 2 ? N / 4 : N) + 31) / 32, sp = tg.x / CA, cg = tg.x % CA;
    uint Rp = a.i[4]; // image rows (every expert's), rounded up to 64
    device const uchar *W = P(const uchar, 0), *W2 = P(const uchar, 4);
    device float *Y = P(float, 2);
    int ys = a.i[7], ts = 0;
    // a fused projection (Splash's gguf_matrix_fused, GGUF_SEGMENT_OF): i9 segments of the input's projections in one
    // dispatch, p3 their table (image, y, columns, y stride, image rows, first tile; 6 ulongs each, tiles in order); a
    // threadgroup's column tile picks its segment, whose weights it reads and whose y it stores
    if (MD == 0 && a.i[9]) {
        device const ulong *sd = P(const ulong, 3);
        int s = 0;
        while (s + 1 < a.i[9] && cg >= (int)sd[6 * (s + 1) + 5]) s++;
        sd += 6 * s;
        W = (device const uchar *)sd[0]; Y = (device float *)sd[1]; N = (int)sd[2]; ys = (int)sd[3]; Rp = (uint)sd[4]; ts = (int)sd[5];
    }
    const int NO = MD == 2 ? N / 4 : N, ct = cg - ts; // the segment's output columns and the tile within them
    device const float *x = P(const float, 1);
    int t0 = 0, nt = a.i[3], e0 = 0;
    if (a.p[5]) { // expert tile: its expert's rows t0 .. t0 + nt of x and y
        device const int *tb = P(const int, 5);
        if ((int)tg.y >= tb[0]) return;
        e0 = tb[1 + 3 * tg.y] * N; t0 = tb[2 + 3 * tg.y]; nt = tb[3 + 3 * tg.y];
    } else if (MD == 2) { t0 = tg.y * 16; nt = min(16, nt - t0); } // row group tg.y (past 16 rows)
    if (TY == 23) { tl[ti] = half2(KV4[ti & 15], KV4[ti >> 4]); threadgroup_barrier(mem_flags::mem_threadgroup); }
    if (!XH) x += (long)t0 * a.i[6];
    const int c0 = ct * 32, g0 = sp * G / S, g1 = (sp + 1) * G / S;
    const ushort2 co = mxcoord(ln);
    const uint ch = co.x / 4; // the chunk of each group the lane's elements hold
    constexpr auto desc = tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, false, tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    threadgroup half *xs = &xst[sg][0][0];
    auto xa = tensor(xs, extents<int, 16, 16>(), array<int, 2>{1, 32});
    auto xb = tensor(xs + 16, extents<int, 16, 16>(), array<int, 2>{1, 32});
    auto acc = op.template get_destination_cooperative_tensor<decltype(xa), decltype(first), float>();
    // NR fragments of 16 rows (Splash's _m32, _m48, _m64; x in half alone): a cooperative tensor is no array element,
    // so the fragments' sums are four tensors, those past NR unused
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(first), float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(first), float>();
    auto acc3 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(first), float>();
    if (MD == 1 && !XH) { // each row's four stream norms (8 simdgroups of 2 rows each, in a fixed order whatever the rows)
        for (int r = 0; r < 16; r++) {
            if (r >= nt) break;
            device const float4 *xv = (device const float4 *)(x + (long)r * a.i[6]);
            for (int s = 0; s < 4; s++) { float4 v0 = xv[s * 512 + sg * 64 + ln], v1 = xv[s * 512 + sg * 64 + 32 + ln]; float q = simd_sum(dot(v0, v0) + dot(v1, v1)); if (ln == 0) red[sg][r][s] = q; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ti < 64) { const int r = ti / 4, s = ti % 4; if (r < nt) { float q = 0; for (int k = 0; k < 8; k++) q += red[k][r][s]; inv[r][s] = rsqrt(q / 2048 + a.f[0]); if (tg.x == 0) P(float, 6)[r * 4 + s] = inv[r][s]; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float tot[4][2], gate[2], mix[2] = {0, 0}; // the thread's outputs: index ti and ti + 256 of each fragment's 16 x 32 tile
    for (int pl = 0; pl < NP; pl++) {
        // plane pl: MD 2 stream pl's columns, MD 4 the gate (0) and up (1) weights
        device const uchar *Wp = MD == 4 && pl ? W2 : W;
        const int rb = MD == 2 ? pl * NO : 0;
        // the lane's columns y + 8 j lie in one 64-row tile of the image (c0 a multiple of 32; rows past N are padding or
        // the next expert's, read but not stored): one tile index a group, column j 8 j rows on
        const uint row0 = e0 + rb + c0 + co.y;
        for (int e = 0; e < acc.get_capacity(); e++) { acc[e] = 0.f; if (NR > 1) acc1[e] = 0.f; if (NR > 2) acc2[e] = 0.f; if (NR > 3) acc3[e] = 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup); // the stage aliases the sums the plane before folded
        if (!XH) for (int r = nt; r < 16; r++) xs[r * 32 + ln] = 0; // rows past the live ones: zeros
        if (COL) {
            const uint n = e0 + rb + c0 + ln; // rows past N: padding, read but not stored
            float s0 = 0, s1 = 0;
            for (int g = g0 + sg; g < g1; g += 8) {
                const IGrp q = iload(Wp, Rp, G, n, g);
                half4 v[8];
                igroup(q, g, tl, v);
                UNROLL for (int r = 0; r < 2; r++) {
                    if (r >= nt) break;
                    float sum = 0.f;
                    UNROLL for (int i = 0; i < 8; i++) {
                        const float4 xv = TT == 3 ? float4(((device const half4 *)(P(const half, 1) + (long)r * a.i[6] + g * 32))[i])
                                                  : ((device const float4 *)(x + (long)r * a.i[6] + g * 32))[i];
                        sum += dot(float4(v[i]), xv);
                    }
                    if (r == 0) s0 += sum; else s1 += sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            parts[sg][0][ln] = s0; parts[sg][1][ln] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int g = g0 + sg; !COL && g < g1; g += 8) {
            UNROLL for (int j = 0; j < 4; j++) {
                half4 lo, hi;
                ichunk_at(Wp, Rp, G, itile(row0, g, G) + 8 * j, itile(row0, g / IMG, G / IMG) + 8 * j, g % IMG, ch, tl, lo, hi);
                UNROLL for (int i = 0; i < 4; i++) { first[4 * j + i] = lo[i]; second[4 * j + i] = hi[i]; }
            }
            if (XH) { // static extents, as Splash's matrix tile: no bounds to check; rows past nt are read (the buffers hold 16
                // rows from t0) but their sums, which no live row's depend on, are not stored
                device half *xh = P(half, 1) + (long)t0 * a.i[6] + g * 32;
                auto la = tensor(xh, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                auto lb = tensor(xh + 16, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                op.run(la, first, acc);
                op.run(lb, second, acc);
                if (NR > 1) {
                    const long fs = 16l * a.i[6];
                    auto la1 = tensor(xh + fs, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                    auto lb1 = tensor(xh + fs + 16, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                    op.run(la1, first, acc1);
                    op.run(lb1, second, acc1);
                    if (NR > 2) {
                        auto la2 = tensor(xh + 2 * fs, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                        auto lb2 = tensor(xh + 2 * fs + 16, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                        op.run(la2, first, acc2);
                        op.run(lb2, second, acc2);
                    }
                    if (NR > 3) {
                        auto la3 = tensor(xh + 3 * fs, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                        auto lb3 = tensor(xh + 3 * fs + 16, extents<int, 16, 16>(), array<int, 2>{1, a.i[6]});
                        op.run(la3, first, acc3);
                        op.run(lb3, second, acc3);
                    }
                }
                continue;
            }
            const int k0 = g * 32 + ln;
            if (MD == 1) { const float nw = P(const float, 4)[k0]; for (int r = 0; r < nt; r++) xs[r * 32 + ln] = (half)(x[(long)r * a.i[6] + k0] * inv[r][k0 >> 11] * nw); }
            else for (int r = 0; r < nt; r++) xs[r * 32 + ln] = (half)x[(long)r * a.i[6] + k0];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            op.run(xa, first, acc);
            op.run(xb, second, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int f = 0; f < NR; f++) { // each fragment's sums meet in threadgroup memory, in simdgroup order
            if (!COL) {
                const auto at = tensor(&parts[sg][0][0], extents<int, 32, 16>(), array<int, 2>{1, 32});
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (f == 0) acc.store(at); else if (f == 1) acc1.store(at); else if (f == 2) acc2.store(at); else acc3.store(at);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int o = 0; o < 2; o++) {
                const int idx = ti + 256 * o, r = idx / 32, c = idx % 32;
                float v = 0;
                for (int k = 0; k < 8; k++) v += parts[k][r][c];
                if (MD == 2) { // the mix needs no partials: MD 2 does not split (one fragment)
                    const int col = c0 + c;
                    if (r < nt && col < NO) mix[o] += P(const float, 3)[(long)(t0 + r) * a.i[8] + pl * NO + col] * P(const float, 6)[(t0 + r) * 4 + pl] * P(const float, 4)[pl * NO + col] * sig(v);
                } else if (MD == 4 && pl == 0) gate[o] = v;
                else tot[f][o] = v;
            }
        }
    }
    const int np = MD == 4 ? 2 : 1; // planes that reach the store (MD 2 stores its mix)
    if (MD != 2 && S > 1) { // partials [split][plane][16][NO]; the last split of the tile to arrive adds them in order
        // partials [split][plane][16 NR][32 CA], at the dispatch's column (a fused projection's segments side by side)
        const int FRW = 16 * NR, PW = 32 * CA, pc = 32 * ts;
        device float *pt = P(float, 7) + (long)tg.y * S * np * FRW * PW;
        for (int f = 0; f < NR; f++) for (int pl = 0; pl < np; pl++) for (int o = 0; o < 2; o++) {
            const int idx = ti + 256 * o, r = 16 * f + idx / 32, c = c0 + idx % 32;
            if (r < nt && c < NO) ((device coherent(device) float *)pt)[((long)(sp * np + pl) * FRW + r) * PW + pc + c] = MD == 4 && pl == 0 ? gate[o] : tot[f][o];
        }
        device atomic_uint *cnt = (device atomic_uint *)P(uint, 8) + tg.y * CA + cg;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_none);
        if (ti == 0) arrival = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (arrival != (uint)S - 1) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (int f = 0; f < NR; f++) for (int pl = 0; pl < np; pl++) for (int o = 0; o < 2; o++) {
            const int idx = ti + 256 * o, r = 16 * f + idx / 32, c = c0 + idx % 32;
            if (r >= nt || c >= NO) continue;
            const float own = MD == 4 && pl == 0 ? gate[o] : tot[f][o];
            float v = 0;
            for (int k = 0; k < S; k++) v += k == sp ? own : ((device coherent(device) float *)pt)[((long)(k * np + pl) * FRW + r) * PW + pc + c];
            if (MD == 4 && pl == 0) gate[o] = v; else tot[f][o] = v;
        }
        if (ti == 0) atomic_store_explicit(cnt, 0u, memory_order_relaxed);
    }
    device float *y = Y + (long)t0 * ys;
    device half *yh = a.p[9] ? P(half, 9) + (long)t0 * ys : 0; // the output in half too, for the next projection
    for (int f = 0; f < NR; f++) for (int o = 0; o < 2; o++) {
        const int idx = ti + 256 * o, r = 16 * f + idx / 32, c = c0 + idx % 32;
        if (r >= nt || c >= NO) continue;
        const float v = tot[f][o];
        float out = v;
        if (MD == 1) { const float u = v * 0.25f; out = c < a.i[8] ? silu(u) : u; }
        if (MD == 2) out = 0.25f * mix[o];
        if (MD == 4) out = silu(gate[o]) * tot[f][o];
        if (MD == 5) out = silu(P(const float, 3)[(long)(t0 + r) * a.i[8] + c]) * v;
        if (MD != 3) { y[(long)r * ys + c] = out; if (yh) yh[(long)r * ys + c] = (half)out; }
        if (MD == 3) {
            device const float *inj = P(const float, 3) + (long)r * a.i[8];
            device float *res = P(float, 6) + (long)r * 4 * N;
            for (int s = 0; s < 4; s++) res[s * N + c] += v * 2.f * sig(inj[s]);
        }
    }
}
// A short prompt's rows in half for mx (ops.c mm): row t of p0 (stride i1, i2 rows) to p1 (stride i0 = K); the rows
// from i2 up to the grid's, the last fragment's padding, as zeros. Grid 16 x fragments, 256 threads.
kernel void tohalf(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int K4 = a.i[0] / 4;
    device half4 *o = (device half4 *)(P(half, 1) + (long)t * a.i[0]);
    if ((int)t >= a.i[2]) { for (int k = ti; k < K4; k += 256) o[k] = half4(0); return; }
    device const float4 *x = (device const float4 *)(P(const float, 0) + (long)t * a.i[1]);
    for (int k = ti; k < K4; k += 256) o[k] = half4(x[k]);
}
// The MoE router and the shared expert's gate of a decode step, F32 weights [N][K] and [K] (p0, p3), as one projection
// of N + 1 columns: threadgroup (x, y) takes 8 columns of row y, a simdgroup a column, each dot product summed in a fixed
// order (a row's logits do not depend on the other rows). p1 x (stride i6), p2 logits (stride i7), p4 the gates; i0 K
// i1 N; p5, or 0, the weights as BF16 rows when every F32 value is one (Splash's NarrowToBfloat16: lossless, half
// the bytes). Grid ((N + 8) / 8, rows), 256 threads.
kernel void router(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort ln [[thread_index_in_simdgroup]]) {
    const int K4 = a.i[0] / 4, N = a.i[1], col = tg.x * 8 + sg, r = tg.y;
    if (col > N) return;
    device const float4 *x = (device const float4 *)(P(const float, 1) + (long)r * a.i[6]);
    float s = 0;
    if (a.p[5]) { // the weights as BF16 rows (p5: the N router rows, then the gate's), widened exactly
        device const ushort4 *w = (device const ushort4 *)(P(const ushort, 5) + (long)col * a.i[0]);
        for (int i = ln; i < K4; i += 32) {
            const uint4 u = uint4(w[i]) << 16;
            s += dot(float4(as_type<float>(u.x), as_type<float>(u.y), as_type<float>(u.z), as_type<float>(u.w)), x[i]);
        }
    } else {
        device const float4 *w = (device const float4 *)(col < N ? P(const float, 0) + (long)col * a.i[0] : P(const float, 3));
        for (int i = ln; i < K4; i += 32) s += dot(w[i], x[i]);
    }
    s = simd_sum(s);
    if (ln == 0) { if (col < N) P(float, 2)[(long)r * a.i[7] + col] = s; else P(float, 4)[r] = s; }
}

// One 8x8x8 simdgroup_matrix MMA on operands held in plain registers (Splash's sgmatrix::mma_acc): c += a b, a lane
// holding elements [fm][fn] and [fm][fn + 1] of each (mxlane).
inline ushort2 mxlane(ushort ln) { const ushort q = ln >> 2; return ushort2((q & 4) | ((ln >> 1) & 3), ((q & 2) << 1) | ((ln & 1) << 1)); }
inline void mma8(thread float2 &c, float2 a, float2 b) {
    simdgroup_matrix<float, 8, 8> A, B, C, Dm;
    reinterpret_cast<thread float2 &>(A.thread_elements()) = a;
    reinterpret_cast<thread float2 &>(B.thread_elements()) = b;
    reinterpret_cast<thread float2 &>(C.thread_elements()) = c;
    simdgroup_multiply_accumulate(Dm, A, B, C);
    c = reinterpret_cast<thread float2 &>(Dm.thread_elements());
}
// The router and the shared gate from their BF16 rows (p5: N router rows, then the gate's; exact widening) as Splash's
// float projection (gguf_float_bf16_f32, Apache-2.0, see NOTICE): threadgroup (x, y) takes columns 8 x .. 8 x + 7 of
// rows 32 y .. 32 y + 31 (four 8-row fragments) on 8x8 MMAs with exact fp32 operands, so every weight is read once for
// all the rows; K runs in steps of 64 inputs, simdgroup s taking part s of the steps for every fragment, then simdgroup
// f adds fragment f's parts in order (a row's sums depend neither on the grid nor on the rows). Even and odd MMAs
// accumulate apart. p1 x (stride i6), p2 logits (stride i7), p4 the gates; i0 K, i1 N, i3 rows. Grid ((N + 8) / 8,
// (rows + 31) / 32), 256 threads.
kernel void routerm(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float2 parts[8 * 4 * 32];
    const ushort2 l = mxlane(ln); // (fm, fn)
    const int K = a.i[0], N = a.i[1], runs = K / 8, col = tg.x * 8 + l.y, row0 = tg.y * 32, live = min(32, a.i[3] - row0);
    const int steps = (K + 63) / 64, first = sg * steps / 8, last = (sg + 1) * steps / 8;
    device const uint4 *w0 = (device const uint4 *)(P(const ushort, 5) + (long)min(col, N) * K);
    device const uint4 *w1 = (device const uint4 *)(P(const ushort, 5) + (long)min(col + 1, N) * K);
    const bool c0 = col <= N, c1 = col + 1 <= N; // N + 1 columns: the router's, then the gate
    float2 acc[4][2];
    for (int f = 0; f < 4; f++) acc[f][0] = acc[f][1] = 0;
    uint4 nb0 = 0, nb1 = 0;
    { const int run = first * 8 + l.x; if (run < runs) { if (c0) nb0 = w0[run]; if (c1) nb1 = w1[run]; } }
    for (int step = first; step < last; step++) {
        const uint4 b0 = nb0, b1 = nb1;
        if (step + 1 < last) { const int run = (step + 1) * 8 + l.x; nb0 = nb1 = 0; if (run < runs) { if (c0) nb0 = w0[run]; if (c1) nb1 = w1[run]; } }
        float wb0[8], wb1[8];
        for (int i = 0; i < 4; i++) {
            wb0[2 * i] = as_type<float>(b0[i] << 16); wb0[2 * i + 1] = as_type<float>(b0[i] & 0xFFFF0000u);
            wb1[2 * i] = as_type<float>(b1[i] << 16); wb1[2 * i + 1] = as_type<float>(b1[i] & 0xFFFF0000u);
        }
        const int run = step * 8 + l.y;
        // fragments past the live rows are skipped with continue, as Splash's (a break left later fragments' MMAs under
        // a loop exit the compiler cannot prove uniform)
        for (int f = 0; f < 4; f++) {
            if (f * 8 >= live) continue;
            const int row = f * 8 + l.x;
            device const float4 *x = (device const float4 *)(P(const float, 1) + (long)(row0 + row) * a.i[6]);
            float4 a0l = 0, a0h = 0, a1l = 0, a1h = 0;
            if (row < live && run < runs) { a0l = x[run * 2]; a0h = x[run * 2 + 1]; }
            if (row < live && run + 1 < runs) { a1l = x[run * 2 + 2]; a1h = x[run * 2 + 3]; }
            for (int j = 0; j < 8; j++)
                mma8(acc[f][j % 2], float2(j < 4 ? a0l[j] : a0h[j - 4], j < 4 ? a1l[j] : a1h[j - 4]), float2(wb0[j], wb1[j]));
        }
    }
    for (int f = 0; f < 4; f++) parts[(sg * 4 + f) * 32 + ln] = acc[f][0] + acc[f][1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int f = sg, row = f * 8 + l.x;
    if (f >= 4 || row >= live) return;
    float2 t = 0;
    for (int s = 0; s < 8; s++) t += parts[(s * 4 + f) * 32 + ln];
    const long r = row0 + row;
    for (int e = 0; e < 2; e++) {
        const int c = col + e;
        if (c < N) P(float, 2)[r * a.i[7] + c] = t[e]; else if (c == N) P(float, 4)[r] = t[e];
    }
}

// The normed streams of a hyper-connection row in half for its down projection (mx MD 1 with i10), as Splash's
// hyper_connection_combine_norm: row tg of the four raw streams p0 (stride i0), times their inverse norms (to p1) and
// the norm weights p2, to p3 (stride i0). Grid T, 256 threads.
kernel void hcnormh(constant A &a [[buffer(0)]], uint tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[8][4], inv[4];
    device const float4 *x = (device const float4 *)(P(const float, 0) + (long)tg * a.i[0]);
    float4 v[4][2];
    for (int s = 0; s < 4; s++) {
        v[s][0] = x[s * 512 + ti]; v[s][1] = x[s * 512 + 256 + ti];
        const float q = simd_sum(dot(v[s][0], v[s][0]) + dot(v[s][1], v[s][1]));
        if (ln == 0) red[sg][s] = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < 4) { float q = 0; for (int k = 0; k < 8; k++) q += red[k][ti]; inv[ti] = rsqrt(q / 2048 + a.f[0]); P(float, 1)[tg * 4 + ti] = inv[ti]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float4 *nw = (device const float4 *)P(const float, 2);
    device half4 *y = (device half4 *)(P(half, 3) + (long)tg * a.i[0]);
    for (int s = 0; s < 4; s++) for (int h = 0; h < 2; h++) { const int k = s * 512 + h * 256 + ti; y[k] = half4(v[s][h] * inv[s] * nw[k]); }
}

// Splash's hyper_connection_norm_quarters (kernels/shared/hyper_connection.metal, hyper_norm_quarter_row; Apache-2.0,
// see NOTICE): a threadgroup of 1024 threads a row, whose quarter q stands for stream q in the stream's sum and in
// injection dot q: each thread sums its 8 values of stream q, then runs dot q over every stream's normed values in
// order, and writes stream q's normed values. Row tg of the four raw streams p0 (stride i0), their inverse norms to p1,
// the norm weights p2, the normed streams in half to p3 (stride i0); p4 the injection weights [4][i0] in F32 or 0 (no
// injection): the dots / 4 to columns 256 to 259 of p5 (stride i1). Grid T, 1024 threads.
kernel void hcnormq(constant A &a [[buffer(0)]], uint tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32], scales[4];
    const int q = ti / 256, tid = ti % 256;
    device const float *x = P(const float, 0) + (long)tg * a.i[0];
    float mine[8];
    for (int i = 0; i < 8; i++) mine[i] = x[q * 2048 + tid + i * 256];
    float sum = 0.0f;
    for (int i = 0; i < 8; i++) sum += mine[i] * mine[i];
    sum = simd_sum(sum);
    if (ln == 0) scratch[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (int g = 0; g < 8; g++) total += scratch[q * 8 + g];
        scales[q] = rsqrt(total / 2048 + a.f[0]);
        P(float, 1)[tg * 4 + q] = scales[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *nw = P(const float, 2);
    device half *out = P(half, 3) + (long)tg * a.i[0];
    if (!a.p[4]) {
        for (int i = 0; i < 8; i++) { const int c = q * 2048 + tid + i * 256; out[c] = half(mine[i] * scales[q] * nw[c]); }
        return;
    }
    device const float *w = P(const float, 4) + (long)q * a.i[0];
    float dot = 0.0f;
    for (int s = 0; s < 4; s++) {
        const float scale = scales[s];
        float xv[8], ns[8], ws[8];
        for (int i = 0; i < 8; i++) { const int c = s * 2048 + tid + i * 256; xv[i] = x[c]; ns[i] = nw[c]; ws[i] = w[c]; }
        for (int i = 0; i < 8; i++) {
            const int c = s * 2048 + tid + i * 256;
            const float v = xv[i] * scale * ns[i];
            if (s == q) out[c] = half(v);
            dot += ws[i] * v;
        }
    }
    dot = simd_sum(dot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) scratch[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float total = 0.0f;
    for (int g = 0; g < 8; g++) total += scratch[q * 8 + g];
    P(float, 5)[(long)tg * a.i[1] + 256 + q] = total * 0.25f;
}

// A decode step's routed experts, as Splash's staged expert tile (moe_gguf.metal, gguf_staged_tile.h; Apache-2.0, see
// NOTICE): threadgroup (x, y) takes the 32 columns x of expert tile y (as mx's p5), a simdgroup for each projection
// (MD 4: gate, up; MD 0: the one) and each contiguous half of K, the halves' sums added in order. For each group of 32
// inputs, lane l decodes column l's group from the image into threadgroup memory (in half) while the next group loads,
// and one matmul2d 16x32x32 multiplies the tile's rows by it. x: the tile's rows in half from row t0 (p1, stride i6).
// p0 W's image, p4 up's image (MD 4), p2 y (stride i7), p9 y in half too or 0; i0 K, i1 N, i4 image rows. MD 4 writes
// SiLU(gate) up. Grid (N / 32, tiles), from rgroup's tile count when dispatched indirectly; 128 threads (MD 4) or 64.
// Splash's shared slices (moe_gguf_segment): with p3, tiles of expert i9 and on run the shared expert, a slice of the
// routed experts' width, from its own images p3 (gate or down) and p7 (up), of format NR and image rows i8.
// R rows a tile, PN parts of K: mxe 16 and 2 (a decode step's), mxe32 32 and 1 (a prompt's, as Splash's m32 passes:
// 64 threads (MD 4) or 32; p2 may be 0 with p9).
template <int R, int PN>
inline void mxe_tile(constant A &a, uint2 tg, ushort ti, ushort sg, ushort ln, threadgroup float (*sm)[R][32], threadgroup half2 *tl) {
    // CH: a single pass's threadgroup takes 64 columns, a simdgroup each 32 (Splash's down pass, moe_gguf_expert_tile)
    const int CH = PN == 1 && MD != 4 ? 2 : 1;
    const int NS = (MD == 4 ? 2 : 1) * PN * CH, K = a.i[0], N = a.i[1], G = K / 32;
    device const int *tb = P(const int, 5);
    if ((int)tg.y >= tb[0]) return;
    // a shared slice's tile (expert id i9 on, with p3): its own images (p3, p7 up) of format NR and image rows i8
    const bool sh = a.p[3] && tb[1 + 3 * tg.y] >= a.i[9];
    const uint Rp = sh ? a.i[8] : a.i[4];
    const int e0 = sh ? 0 : tb[1 + 3 * tg.y] * N, t0 = tb[2 + 3 * tg.y], nt = tb[3 + 3 * tg.y];
    if (TY == 23 || (a.p[3] && NR == 23)) { for (int i = ti; i < 256; i += 32 * NS) tl[i] = half2(KV4[i & 15], KV4[i >> 4]); threadgroup_barrier(mem_flags::mem_threadgroup); }
    const int pl = MD == 4 ? sg % 2 : 0, part = CH == 2 ? 0 : MD == 4 ? sg / 2 : sg; // projection, K part
    device const uchar *W = sh ? (pl ? P(const uchar, 7) : P(const uchar, 3)) : pl ? P(const uchar, 4) : P(const uchar, 0);
    const int c = (tg.x * CH + (CH == 2 ? sg : 0)) * 32 + ln, g0 = part * G / PN, g1 = (part + 1) * G / PN;
    { // Splash's staged matrix tile at every row count (faster here than its column tile even at 1 row, and a row's
        // sums do not depend on the tile's other rows): lane l stages column l's group of 32 in half, then
        // matmul2d(16, 32, 32) of the tile's rows by the stage; the next group's words load under it
        // (gguf_staged_pair_steps)
        constexpr auto desc = tensor_ops::matmul2d_descriptor(R, 32, 32, false, true, false, tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        tensor_ops::matmul2d<desc, execution_simdgroup> op;
        threadgroup half *st = (threadgroup half *)&sm[sg][0][0]; // the simdgroup's sums, after
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(st, dextents<int, 2>(32, 32), array<int, 2>{1, 32});
        // x rows from t0 (the gathered rows), or with p6 the step's rows in place (all of them, at most 16, as Splash's
        // narrow steps: no gather); static extents, as Splash's tiles: the rows past the live ones are read, not stored
        device half *xh = P(half, 1) + (a.p[6] ? 0l : (long)t0 * a.i[6]);
        auto l0 = tensor(xh, extents<int, 32, R>(), array<int, 2>{1, a.i[6]});
        auto acc = op.template get_destination_cooperative_tensor<decltype(l0), decltype(bt), float>();
        for (int e = 0; e < acc.get_capacity(); e++) acc[e] = 0.f;
        const uint n = e0 + c; // rows past N: padding or the next expert's, read but not stored
        auto walk = [&](int F) { // the K loop in format F
            IGrp q = iload_f(F, W, Rp, G, n, g0);
            for (int g = g0; g < g1; g++) {
                half4 v[8];
                igroup_f(F, q, g, tl, v);
                if (g + 1 < g1) q = iload_f(F, W, Rp, G, n, g + 1);
                UNROLL for (int i = 0; i < 8; i++) ((threadgroup half4 *)(st + ln * 32))[i] = v[i];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto la = tensor(xh + g * 32, extents<int, 32, R>(), array<int, 2>{1, a.i[6]});
                op.run(la, bt, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        };
        if (sh) walk(NR);
        else walk(TY);
        // a full tile of one pass in place (Splash's down pass: each element to the output, no park), in half
        if (CH == 2 && nt == R && !a.p[6] && !a.p[2] && (tg.x * 2 + sg) * 32 + 32 <= (uint)N) {
            device half *yo = P(half, 9) + (long)t0 * a.i[7] + (tg.x * 2 + sg) * 32;
            for (ushort e = 0; e < acc.get_capacity(); e++) {
                if (!acc.is_valid_element(e)) continue;
                const auto ix = acc.get_multidimensional_index(e);
                yo[(long)ix[1] * a.i[7] + ix[0]] = (half)acc[e];
            }
            return;
        }
        acc.store(tensor(&sm[sg][0][0], extents<int, 32, R>(), array<int, 2>{1, 32}));
    }
    device float *y = a.p[2] ? P(float, 2) + (long)t0 * a.i[7] : 0;
    device half *yh = a.p[9] ? P(half, 9) + (long)t0 * a.i[7] : 0;
    if (CH == 2) { // each simdgroup its own 32 columns' sums
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < min(nt, R); r++) {
            const int col = (tg.x * 2 + sg) * 32 + ln;
            if (col >= N) break;
            const int sr = a.p[6] ? P(const int, 6)[t0 + r] : r;
            const float out = sm[sg][sr][ln];
            if (y) y[(long)r * a.i[7] + col] = out;
            if (yh) yh[(long)r * a.i[7] + col] = (half)out;
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = ti; idx < R * 32; idx += 32 * NS) {
        const int r = idx / 32, cc = idx % 32, col = tg.x * 32 + cc;
        if (r >= nt || col >= N) continue;
        const int sr = a.p[6] ? P(const int, 6)[t0 + r] : r; // the sums' row: the place's step row in place
        float gs = 0, us = 0; // the parts' sums in order
        for (int k = 0; k < PN; k++) { gs += sm[(MD == 4 ? 2 : 1) * k][sr][cc]; if (MD == 4) us += sm[2 * k + 1][sr][cc]; }
        const float out = MD == 4 ? silu(gs) * us : gs;
        if (y) y[(long)r * a.i[7] + col] = out;
        if (yh) yh[(long)r * a.i[7] + col] = (half)out;
    }
}
kernel void mxe(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float sm[4][16][32];
    threadgroup half2 tl[256];
    mxe_tile<16, 2>(a, tg, ti, sg, ln, sm, tl);
}
kernel void mxe32(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float sm[2][32][32];
    threadgroup half2 tl[256];
    // the matmul that holds the tile's live rows (Splash's moe_live_rows): an expert's last tile is mostly partial
    device const int *tb = P(const int, 5);
    if ((int)tg.y < tb[0] && tb[3 + 3 * tg.y] <= 16) mxe_tile<16, 1>(a, tg, ti, sg, ln, (threadgroup float (*)[16][32])sm, tl);
    else mxe_tile<32, 1>(a, tg, ti, sg, ln, sm, tl);
}

#pragma METAL fp math_mode(relaxed)

// RMS norm of rows of i0 values: y = x / rms * w[(row % i1)]. p0 x, p1 y (row stride i2, default i0), p2 w; p7 y in half
// too (stride i0), or 0. 128 threads.
kernel void rms(constant A &a [[buffer(0)]], uint row [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    const int D = a.i[0];
    device const float *x = P(const float, 0) + row * D, *w = P(const float, 2) + (row % a.i[1]) * D;
    device float *y = P(float, 1) + row * (a.i[2] ? a.i[2] : D);
    if (!a.p[3] && D % 512 == 0 && D <= 4096) { // the row and its weights loaded at once, a float4 a thread each step
        device const float4 *x4 = (device const float4 *)x, *w4 = (device const float4 *)w;
        device float4 *y4 = (device float4 *)y;
        const int nv = D / 512;
        float4 xv[8], wv[8];
        float s = 0;
        UNROLL for (int k = 0; k < 8; k++) if (k < nv) { xv[k] = x4[ti + k * 128]; wv[k] = w4[ti + k * 128]; }
        UNROLL for (int k = 0; k < 8; k++) if (k < nv) s += dot(xv[k], xv[k]);
        const float r = rsqrt(tg_sum(s, red, sg, ln, 4) / D + a.f[0]);
        UNROLL for (int k = 0; k < 8; k++) if (k < nv) y4[ti + k * 128] = xv[k] * r * wv[k];
        if (a.p[7]) { device half4 *h4 = (device half4 *)(P(half, 7) + row * D); UNROLL for (int k = 0; k < 8; k++) if (k < nv) h4[ti + k * 128] = half4(xv[k] * r * wv[k]); }
        return;
    }
    float s = 0;
    for (int i = ti; i < D; i += 128) s += x[i] * x[i];
    float r = rsqrt(tg_sum(s, red, sg, ln, 4) / D + a.f[0]);
    if (a.p[3]) { // and the int8 copy for the next projection (as q8act): row t = row / i1 of K = i1 D values, i3 rows
        const int t = row / a.i[1];
        if (a.p[5] && ti == 0) P(float, 5)[row] = r;
        device char *q = P(char, 3) + (long)row * D;
        device float *sc = P(float, 4) + t;
        for (int g = sg; g < D / 32; g += 4) {
            const int i = g * 32 + ln;
            const float v = x[i] * r * w[i], m = simd_max(fabs(v)), sv = m / 127.f;
            if (!a.p[5]) y[i] = v; // p5: the row's inverse norm instead of the normed row
            q[i] = (char)(sv > 0 ? (int)rint(v / sv) : 0);
            if (ln == 0) sc[(long)((row % a.i[1]) * (D / 32) + g) * a.i[3]] = sv;
        }
        return;
    }
    for (int i = ti; i < D; i += 128) y[i] = x[i] * r * w[i];
    if (a.p[7]) for (int i = ti; i < D; i += 128) P(half, 7)[row * D + i] = half(x[i] * r * w[i]);
}

// Greedy pick of each row among its first i0 logits. Grid rows, 1024 threads. p0 logits [rows], stride i3; p1 destination [rows], or with i1 the
// tokens: the pick of row t (table row t + i2) goes after that row's position in its session.
kernel void argmax(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32]; threadgroup int bi[32];
    float b = -INFINITY; int id = 0;
    for (int i = ti; i < a.i[0]; i += 1024) { float v = P(const float, 0)[(long)t * a.i[3] + i]; if (v > b) { b = v; id = i; } }
    float m = simd_max(b); id = simd_min(b == m ? id : INT_MAX);
    if (ln == 0) { bv[sg] = m; bi[sg] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    b = bv[ln]; id = bi[ln]; m = simd_max(b); id = simd_min(b == m ? id : INT_MAX);
    if (ln) return;
    if (a.i[1]) SES(a.p[1], int, t + a.i[2])[ROW(t + a.i[2]).y + 1] = id;
    else P(int, 1)[t] = id;
}

// The pick of each row of a target head, by its session's sampler (p2: per session, 8 words: temperature, top_k,
// top_p, min_p, seed low, seed high, min length, 0); destination as argmax. Temperature 0 is greedy. Otherwise:
// temperature, then top_k, min_p and top_p over the best tokens (by logit, then token), then inverse-CDF with one
// uniform from the seed and the position, so the pick is a function of the distribution, the seed and the position
// alone; with no cut it runs over the whole vocabulary in token order. Without top_k the cuts look at the best 2048
// tokens. A turn end (i4, i5) the session may not take yet weighs nothing. Grid rows, 1024 threads. i0 logits, i3 stride.
inline ulong mix64(ulong z) {
    z += 0x9e3779b97f4a7c15ul; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul; z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}
inline uint fkey(float v) { uint u = as_type<uint>(v); return u & 0x80000000u ? ~u : u | 0x80000000u; } // order-keeping
kernel void pick(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float fv[32], seg[1024];
    threadgroup int iv[32];
    threadgroup uint ck[2048];
    threadgroup atomic_uint hist[256];
    threadgroup int cid[2048];
    threadgroup atomic_uint ncand;
    threadgroup uint thr[3]; // radix select: key prefix, the count above it, the rank still wanted
    const int nv = a.i[0], row = t + a.i[2], pos = ROW(row).y + 1, per = (nv + 1023) / 1024, b0 = ti * per, b1 = min(nv, b0 + per);
    device const float *lg = P(const float, 0) + (long)t * a.i[3];
    device const float *sp = P(const float, 2) + ROW(row).x * 8;
    const float temp = sp[0], top_p = sp[2], min_p = sp[3];
    const int top_k = as_type<int>(sp[1]), until = as_type<int>(sp[6]);
    const bool noend = pos < until;
    auto ok = [&](int i) { return !(noend && (i == a.i[4] || i == a.i[5])); };
    // the best allowed token (lowest id among equals)
    float b = -INFINITY; int id = INT_MAX;
    for (int i = b0; i < b1; i++) if (ok(i) && lg[i] > b) { b = lg[i]; id = i; }
    float m = simd_max(b); id = simd_min(b == m ? id : INT_MAX);
    if (ln == 0) { fv[sg] = m; iv[sg] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    b = fv[ln]; id = iv[ln]; m = simd_max(b); id = simd_min(b == m ? id : INT_MAX);
    const float mx = m; int res = id;
    if (temp > 0) {
        const float inv = 1 / temp;
        const ulong h = mix64(as_type<ulong>(uint2(as_type<uint>(sp[4]), as_type<uint>(sp[5]))) ^ mix64((ulong)pos));
        const float u = ((float)(h >> 40) + 0.5f) * 0x1.0p-24f;
        const bool cuts = top_k > 0 || (top_p > 0 && top_p < 1) || min_p > 0;
        float Z = 0; // the mass of the whole vocabulary, which top_k does not need
        if (top_k <= 0) {
            float z = 0;
            for (int i = b0; i < b1; i++) if (ok(i)) z += exp((lg[i] - mx) * inv);
            seg[ti] = z;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ti == 0) { float c = 0; for (int i = 0; i < 1024; i++) { float v = seg[i]; seg[i] = c; c += v; } fv[0] = c; } // exclusive prefix
            threadgroup_barrier(mem_flags::mem_threadgroup);
            Z = fv[0];
        }
        if (!cuts) { // the whole vocabulary in token order
            const float want = u * Z, lo = seg[ti], hi = ti < 1023 ? seg[ti + 1] : Z;
            if (ti == 0) iv[0] = -1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lo < want && want <= hi) {
                float acc = lo; int last = -1;
                for (int i = b0; i < b1; i++) if (ok(i)) { last = i; if ((acc += exp((lg[i] - mx) * inv)) >= want) break; }
                iv[0] = last;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            res = iv[0] >= 0 ? iv[0] : ok(nv - 1) ? nv - 1 : nv - 2; // past the end by rounding: the last allowed token
        } else {
            const int K = top_k > 0 ? min(top_k, 2048) : 2048;
            // radix select of the K-th best key, 8 bits a pass
            if (ti == 0) { thr[0] = 0; thr[1] = 0; thr[2] = K; }
            for (int pass = 0; pass < 4; pass++) {
                const int sh = 24 - 8 * pass; const uint mask = pass ? 0xffffffffu << (sh + 8) : 0;
                if (ti < 256) atomic_store_explicit(&hist[ti], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint pre = thr[0];
                for (int i = b0; i < b1; i++) if (ok(i)) { uint k = fkey(lg[i]); if ((k & mask) == pre) atomic_fetch_add_explicit(&hist[(k >> sh) & 255], 1, memory_order_relaxed); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ti == 0) {
                    uint want = thr[2], c = 0; int d = 255;
                    for (; d > 0; d--) { uint hd = atomic_load_explicit(&hist[d], memory_order_relaxed); if (c + hd >= want) break; c += hd; }
                    thr[0] = pre | ((uint)d << sh); thr[1] += c; thr[2] = want - c;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint tk = thr[0]; // the K-th best key: every key above it, and the first of its equals by token
            if (ti == 0) atomic_store_explicit(&ncand, 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = b0; i < b1; i++) if (ok(i)) { uint k = fkey(lg[i]); if (k >= tk) { uint j = atomic_fetch_add_explicit(&ncand, 1, memory_order_relaxed); if (j < 2048) { ck[j] = k; cid[j] = i; } } }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int nc = min((int)atomic_load_explicit(&ncand, memory_order_relaxed), 2048);
            int n2 = 2; while (n2 < nc) n2 <<= 1;
            for (int j = ti; j < n2; j += 1024) if (j >= nc) { ck[j] = 0; cid[j] = INT_MAX; }
            // bitonic sort of the candidates: key descending, then token ascending
            for (int k2 = 2; k2 <= n2; k2 <<= 1) for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = ti; i < n2; i += 1024) {
                    int l = i ^ j2;
                    if (l > i) {
                        bool desc = (i & k2) == 0;
                        bool after = ck[i] < ck[l] || (ck[i] == ck[l] && cid[i] > cid[l]); // i belongs after l
                        if (after == desc) { uint x = ck[i]; ck[i] = ck[l]; ck[l] = x; int y = cid[i]; cid[i] = cid[l]; cid[l] = y; }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int n = min(K, nc);
            if (ti == 0) {
                const float l0 = lg[cid[0]];
                float tot = 0;
                for (int i = 0; i < n; i++) tot += exp((lg[cid[i]] - l0) * inv);
                const float zz = top_k > 0 ? tot : Z;
                int mm = n; float cum = 0;
                for (int i = 0; i < n; i++) {
                    float wi = exp((lg[cid[i]] - l0) * inv);
                    if (i && min_p > 0 && wi < min_p) { mm = i; break; }
                    cum += wi / zz;
                    if (top_p > 0 && top_p < 1 && cum >= top_p) { mm = i + 1; break; }
                }
                float kept = 0;
                for (int i = 0; i < mm; i++) kept += exp((lg[cid[i]] - l0) * inv);
                float acc = 0, want = u * kept; int r = cid[mm - 1];
                for (int i = 0; i < mm; i++) if ((acc += exp((lg[cid[i]] - l0) * inv)) >= want) { r = cid[i]; break; }
                iv[0] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            res = iv[0];
        }
    }
    if (ti) return;
    if (a.i[1]) SES(a.p[1], int, row)[pos] = res;
    else P(int, 1)[t] = res;
}
// pick's greedy rows over the whole GPU, as Splash's decode_sample_argmax_sharded and _reduce (kernels/decode/
// sampling.metal; Apache-2.0, see NOTICE): pickg, grid (16 shards, rows) of 256 threads, shard s of row t the tokens
// s 256 + ti + 4096 k, each thread's best in token order then the threadgroup's (lowest id among equals) to the
// partials p3 (values) and p4 (ids); pickr, grid rows of 32 threads, the row's pick from its 16 partials, stored as
// pick stores it. Arguments as pick's; a turn end the session may not take yet is not selectable.
kernel void pickg(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float gv[8]; threadgroup uint gi[8];
    const int t = tg.y, row = t + a.i[2], pos = ROW(row).y + 1, nv = a.i[0];
    device const float *lg = P(const float, 0) + (long)t * a.i[3];
    const int until = as_type<int>(P(const float, 2)[ROW(row).x * 8 + 6]);
    const bool noend = pos < until;
    float best = -INFINITY; uint bi = 0xffffffffu;
    for (int i = tg.x * 256 + ti; i < nv; i += 16 * 256) {
        if (noend && (i == a.i[4] || i == a.i[5])) continue;
        const float v = lg[i];
        if (v > best || (v == best && (uint)i < bi)) { best = v; bi = i; }
    }
    const float m = simd_max(best); const uint mi = simd_min(best == m ? bi : 0xffffffffu);
    if (ln == 0) { gv[sg] = m; gi[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    const float v = ln < 8 ? gv[ln] : -INFINITY, b = simd_max(v);
    const uint id = simd_min(ln < 8 && v == b ? gi[ln] : 0xffffffffu);
    if (ln == 0) { P(float, 3)[t * 16 + tg.x] = b; P(uint, 4)[t * 16 + tg.x] = id; }
}
kernel void pickr(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ln [[thread_index_in_threadgroup]]) {
    const int row = t + a.i[2], pos = ROW(row).y + 1;
    const float v = ln < 16 ? P(const float, 3)[t * 16 + ln] : -INFINITY, b = simd_max(v);
    const uint id = simd_min(ln < 16 && v == b ? P(const uint, 4)[t * 16 + ln] : 0xffffffffu);
    if (ln) return;
    if (a.i[1]) SES(a.p[1], int, row)[pos] = (int)id;
    else P(int, 1)[t] = (int)id;
}

// Y[t][n] = sum_k X[t][k] W[n][k] on the matrix units: a tile of 64 weight rows (dequantized to half in threadgroup
// memory, 64 values of K at a time) times NT token rows read from device memory. p0 W, p1 X, p2 Y, p5 tile table
// (count, then expert, first row, rows per tile) or 0; i0 K, i1 N, i2 row bytes, i3 T, i4 expert bytes, i6 x stride,
// i7 y stride. (Double-buffering the weight tile, a K step of 128, and int8 activations on int8 matrix units were
// tried: no faster, slower, and 4% faster at twice the drift from exact logits.)
// The prompt tile's weights in two halves, as Splash's staged tile: raw32 loads the bytes 32 values of a row need
// into registers (the next step's, while the current step's matmul runs), dec32 decodes them; the values are those of
// deq32. Formats other than these take deq32 at decode time.
struct Raw { uint4 v[5]; };
inline bool raw_ok() { return TY == 8 || TY == 12 || TY == 13 || TY == 14 || TY == 23; }
inline void raw32(device const uchar *w, int c, thread Raw &r) {
    const int j = c & 7;
    if (TY == 8) { // 34-byte blocks, 2-byte aligned: d then 32 codes as 16 ushorts
        device const ushort *b = (device const ushort *)(w + c * 34);
        // the 16 code ushorts packed as 8 uints in v[0..1], d in v[2].x
        uint u[8]; for (int i = 0; i < 8; i++) u[i] = b[1 + 2 * i] | (uint)b[2 + 2 * i] << 16;
        r.v[0] = uint4(u[0], u[1], u[2], u[3]); r.v[1] = uint4(u[4], u[5], u[6], u[7]); r.v[2].x = b[0];
    } else if (TY == 12 || TY == 13) { // 16-byte aligned: header (d, dmin, scales), then qh (Q5_K), then qs
        device const uint4 *b = (device const uint4 *)(w + (c >> 3) * (TY == 12 ? 144 : 176));
        r.v[0] = b[0];
        const int q = (TY == 12 ? 1 : 3) + 2 * (j >> 1);
        r.v[1] = b[q]; r.v[2] = b[q + 1];
        if (TY == 13) { r.v[3] = b[1]; r.v[4] = b[2]; }
    } else if (TY == 14) { // 210-byte blocks, 2-byte aligned: 16 ushorts of ql, 16 of qh, then the two scales and d
        device const uchar *b = w + (c >> 3) * 210; const int h = j >> 2, p = j & 3;
        device const ushort *l2 = (device const ushort *)(b + 64 * h + 32 * (p & 1)), *h2 = (device const ushort *)(b + 128 + 32 * h);
        uint u[16]; for (int i = 0; i < 8; i++) { u[i] = l2[2 * i] | (uint)l2[2 * i + 1] << 16; u[8 + i] = h2[2 * i] | (uint)h2[2 * i + 1] << 16; }
        r.v[0] = uint4(u[0], u[1], u[2], u[3]); r.v[1] = uint4(u[4], u[5], u[6], u[7]);
        r.v[2] = uint4(u[8], u[9], u[10], u[11]); r.v[3] = uint4(u[12], u[13], u[14], u[15]);
        device const ushort *sc = (device const ushort *)(b + 192 + 8 * h + 2 * p);
        r.v[4].x = sc[0]; r.v[4].y = *(device const ushort *)(b + 208);
    } else if (TY == 23) { // 136-byte blocks, 8-byte aligned: d, the high scale bits, the low ones, then 16 bytes of qs
        device const uchar *b = w + (c >> 3) * 136;
        device const uint2 *q = (device const uint2 *)(b + 8 + 16 * j);
        uint2 a0 = q[0], a1 = q[1];
        r.v[0] = uint4(a0.x, a0.y, a1.x, a1.y);
        r.v[1].x = *(device const uint *)b; r.v[1].y = b[4 + (j >> 1)];
    }
}
inline void dec32(thread const Raw &r, int c, thread float *o) {
    const int j = c & 7;
    if (TY == 8) {
        const float d = (float)as_type<half>((ushort)r.v[2].x);
        uint u[8] = {r.v[0].x, r.v[0].y, r.v[0].z, r.v[0].w, r.v[1].x, r.v[1].y, r.v[1].z, r.v[1].w};
        for (int i = 0; i < 8; i++) for (int k = 0; k < 4; k++) o[4 * i + k] = d * (float)(char)((u[i] >> (8 * k)) & 255);
    } else if (TY == 12 || TY == 13) {
        const uint4 hd = r.v[0];
        uchar s[12]; uint hw[3] = {hd.y, hd.z, hd.w};
        for (int i = 0; i < 12; i++) s[i] = (hw[i >> 2] >> (8 * (i & 3))) & 255;
        int sc, mn;
        if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; }
        else { sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
        const float d = (float)as_type<half>((ushort)(hd.x & 0xffff)) * sc, m = (float)as_type<half>((ushort)(hd.x >> 16)) * mn;
        const int sh = (j & 1) * 4;
        uint qv[8] = {r.v[1].x, r.v[1].y, r.v[1].z, r.v[1].w, r.v[2].x, r.v[2].y, r.v[2].z, r.v[2].w};
        uint hv[8] = {r.v[3].x, r.v[3].y, r.v[3].z, r.v[3].w, r.v[4].x, r.v[4].y, r.v[4].z, r.v[4].w};
        for (int i = 0; i < 8; i++) {
            uint u = (qv[i] >> sh) & 0x0f0f0f0fu;
            if (TY == 13) u |= ((hv[i] >> j) & 0x01010101u) << 4;
            for (int k = 0; k < 4; k++) o[4 * i + k] = d * (float)((u >> (8 * k)) & 255) - m;
        }
    } else if (TY == 14) {
        const int p = j & 3;
        const float d = (float)as_type<half>((ushort)r.v[4].y);
        const float ds0 = d * (float)as_type<char>((uchar)(r.v[4].x & 255)), ds1 = d * (float)as_type<char>((uchar)(r.v[4].x >> 8));
        uint l[8] = {r.v[0].x, r.v[0].y, r.v[0].z, r.v[0].w, r.v[1].x, r.v[1].y, r.v[1].z, r.v[1].w};
        uint hh[8] = {r.v[2].x, r.v[2].y, r.v[2].z, r.v[2].w, r.v[3].x, r.v[3].y, r.v[3].z, r.v[3].w};
        for (int i = 0; i < 16; i++) {
            uint lv = (l[i >> 1] >> (16 * (i & 1))) & 0xffff, hv = (hh[i >> 1] >> (16 * (i & 1))) & 0xffff;
            uint u = ((lv >> (4 * (p >> 1))) & 0x0f0fu) | (((hv >> (2 * p)) & 0x0303u) << 4);
            const float ds = i < 8 ? ds0 : ds1;
            o[2 * i] = ds * ((int)(u & 255) - 32); o[2 * i + 1] = ds * ((int)(u >> 8) - 32);
        }
    } else if (TY == 23) {
        const uint h0 = r.v[1].x; const ushort sh = h0 >> 16;
        const int ls = (((int)r.v[1].y >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4);
        const float d = (float)as_type<half>((ushort)(h0 & 0xffff)) * (ls - 32);
        uint qv[4] = {r.v[0].x, r.v[0].y, r.v[0].z, r.v[0].w};
        for (int i = 0; i < 4; i++) for (int k = 0; k < 4; k++) {
            uint q = (qv[i] >> (8 * k)) & 255; o[4 * i + k] = d * KV4[q & 15]; o[4 * i + k + 16] = d * KV4[q >> 4];
        }
    }
}

// NT rows a tile; XT the type of X; GU: a gate/up pair (p3 the up weights, of the gate's format and shape), the tile's
// 64 rows 32 gate rows and the same 32 up rows, its store the SwiGLU silu(gate) up in half precision (Y half, 32
// columns a tile).
template <int NT, typename XT, int GU>
kernel void mm(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
               ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup half sa[2 * 64 * 64];
    const int K = a.i[0], N = a.i[1], r0 = tg.y * (GU ? 32 : 64);
    device const uchar *W = P(const uchar, 0), *WU = P(const uchar, 3);
    int t0, nt;
    if (a.p[5]) {
        device const int *tb = P(const int, 5);
        if ((int)tg.x >= tb[0]) return;
        W += (long)tb[1 + 3 * tg.x] * a.i[4]; WU += (long)tb[1 + 3 * tg.x] * a.i[4]; t0 = tb[2 + 3 * tg.x]; nt = tb[3 + 3 * tg.x];
    } else { t0 = tg.x * NT; nt = min(NT, a.i[3] - t0); }
    device XT *X = P(XT, 1) + (long)t0 * a.i[6];
    device float *Y = P(float, 2) + (long)t0 * a.i[7] + r0;
    // as Splash's staged tile: each simdgroup its own NT / 4 rows of X against the shared weight tile
    constexpr int NS = NT / 4;
    const int ns = clamp(nt - (int)sg * NS, 0, NS);
    X += (long)sg * NS * a.i[6]; Y += (long)sg * NS * a.i[7];
    tensor_ops::matmul2d<tensor_ops::matmul2d_descriptor(NS, 64, 64, false, true, true,
        tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<1>> op;
    auto tA = tensor(sa, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
    auto tA1 = tensor(sa + 64 * 64, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
    auto tB0 = tensor(X, dextents<int32_t, 2>(64, max(ns, 1)), array<int, 2>({1, a.i[6]}));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    const int row = ti >> 1, half_ = ti & 1;
    device const uchar *wr = GU ? (row < 32 ? W : WU) + (long)(r0 + row % 32) * a.i[2] : W + (long)(r0 + row) * a.i[2];
    // two stages: step k's dequantized weights go to stage (k / 64) & 1, so one barrier a step keeps every
    // simdgroup's matmul of the step before (on the other stage) ahead of the next write to it
    const bool live = r0 + (GU ? row % 32 : row) < N;
    Raw rw;
    if (raw_ok() && live) raw32(wr, half_, rw);
    for (int k = 0, b = 0; k < K; k += 64, b ^= 1) {
        float w[32];
        if (!live) for (int i = 0; i < 32; i++) w[i] = 0;
        else if (raw_ok()) { dec32(rw, k / 32 + half_, w); if (k + 64 < K) raw32(wr, (k + 64) / 32 + half_, rw); }
        else deq32(wr, k / 32 + half_, w);
        threadgroup half *st = sa + b * 64 * 64 + row * 64 + half_ * 32;
        for (int i = 0; i < 32; i++) st[i] = (half)w[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tB = tensor(X + k, dextents<int32_t, 2>(64, max(ns, 1)), array<int, 2>({1, a.i[6]}));
        if (ns > 0) { if (b) op.run(tB, tA1, cT); else op.run(tB, tA, cT); }
    }
    if (ns <= 0 && !GU) return;
    if (GU) { // through threadgroup memory, each simdgroup its NS x 64 sums, gate column c beside up column c
        threadgroup_barrier(mem_flags::mem_threadgroup); // every simdgroup is done with the stages (all reach it)
        if (ns <= 0) return;
        threadgroup float *tf = (threadgroup float *)sa + sg * NS * 64;
        auto tT = tensor(tf, dextents<int32_t, 2>(64, NS), array<int, 2>({1, 64}));
        cT.store(tT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *H = (device half *)P(half, 2) + ((long)t0 + sg * NS) * a.i[7] + r0;
        const int nc = min(32, N - r0);
        for (int i = ln; i < ns * 32; i += 32) {
            const int r = i / 32, c = i % 32;
            if (c < nc) H[(long)r * a.i[7] + c] = (half)(silu(tf[r * 64 + c]) * tf[r * 64 + 32 + c]);
        }
        return;
    }
    auto tD = tensor(Y, dextents<int32_t, 2>(min(64, N - r0), ns), array<int, 2>({1, a.i[7]}));
    cT.store(tD);
}
typedef decltype(mm<128, float, 0>) mm_t;
template [[host_name("mm128")]] kernel mm_t mm<128, float, 0>;
template [[host_name("mm64")]] kernel mm_t mm<64, float, 0>;
template [[host_name("mm64h")]] kernel mm_t mm<64, half, 0>;
template [[host_name("mm64gu")]] kernel mm_t mm<64, half, 1>;

// Elementwise epilogues of the prompt path, one thread per output. i0 count.
// MD1 p0 [T][260] in place: /4, SiLU on the first 256. MD2 p0 up [T][8192], p1 xn, p2 mix [T][2048].
// MD3 p0 out [T][2048], p1 injection (stride 260), p2 residual. MD4 p0 gate, p1 up, p2 SwiGLU.
kernel void epi(constant A &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= a.i[0]) return;
    if (MD == 1) { float v = P(float, 0)[i] * 0.25f; P(float, 0)[i] = i % 260 < 256 ? silu(v) : v; }
    if (MD == 2) {
        int t = i / 2048, c = i % 2048; float m = 0;
        for (int s = 0; s < 4; s++) m += P(const float, 1)[t * 8192 + s * 2048 + c] * sig(P(const float, 0)[t * 8192 + s * 2048 + c]);
        P(float, 2)[i] = 0.25f * m;
    }
    if (MD == 3) {
        int t = i / 2048, c = i % 2048; float v = P(const float, 0)[i] * 2.f;
        for (int s = 0; s < 4; s++) P(float, 2)[t * 8192 + s * 2048 + c] += v * sig(P(const float, 1)[t * 260 + s]);
    }
    if (MD == 4) P(float, 2)[i] = silu(P(const float, 0)[i]) * P(const float, 1)[i];
}

// Prompt path on int8 matrix units, for Q8_0 weights: y[m][n] = sum_g sa_g[m] d_g[n] sum_{k in g} qa[m][k] q[n][k] over
// the 32-value groups g, with the activations quantized per row and group (q8act) and the weights' codes and scales
// read from their blocks as stored. The fragment layout (lane coordinates of matmul2d's int8 16x16 fragments) follows
// Splash's prefill_int8_coord (Apache-2.0, see NOTICE).
// q8act: grid rows, 256 threads; p0 X (float, row stride i1), p1 codes [rows][K] int8, p2 scales [rows][K/32]; i0 K.
kernel void q8act(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    const int K = a.i[0];
    device const float *x = P(const float, 0) + (long)t * a.i[1];
    device char *q = P(char, 1) + (long)t * K;
    device float *sc = P(float, 2) + t; // scales [K / 32][rows i2]: a group's scales of neighbouring rows side by side
    for (int g = sg; g < K / 32; g += 8) {
        float v = x[g * 32 + ln], m = simd_max(fabs(v)), s = m / 127.f;
        q[g * 32 + ln] = (char)(s > 0 ? (int)rint(v / s) : 0);
        if (ln == 0) sc[(long)g * a.i[2]] = s;
    }
}
inline short2 i8coord(ushort lane) { const short qid = lane >> 2; return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3)); }
// q8pack: a Q8_0 weight's planes for mmq8: its codes [N][K] int8, then its scales [K/32][N] half. Grid N, 128 threads;
// p0 W, p1 planes; i0 K, i1 N, i2 row bytes.
kernel void q8pack(constant A &a [[buffer(0)]], uint n [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int K = a.i[0], N = a.i[1];
    device const uchar *w = P(const uchar, 0) + (long)n * a.i[2];
    // codes as Splash's planes: [column tile of 64][32-group][64 columns][32], so a step's codes of a tile are one
    // contiguous run; then the scales [K / 32][N], after the codes of N rounded up to 64 columns
    const int G = K / 32, Np = (N + 63) & ~63, W = N / 4;
    const int pn = a.i[3] ? (int)(n % W) * 4 + (int)(n / W) : (int)n; // i3: the four streams' columns interleaved
    device char *c = P(char, 1) + (long)(pn / 64) * G * 2048 + (pn % 64) * 32;
    device half *d = (device half *)(P(char, 1) + (long)Np * K);
    for (int i = ti; i < K; i += 128) c[(long)(i / 32) * 2048 + i % 32] = (char)w[(i / 32) * 34 + 2 + i % 32];
    for (int g = ti; g < K / 32; g += 128) d[(long)g * N + pn] = *(device const half *)(w + g * 34);
}
// mmq8: grid (token tiles of 32, weight row tiles of 64), 64 threads: simdgroup s takes rows s * 32 .. of the tile,
// for the tile's 32 tokens. In fragment step s of a 32-group, the lane's 4 values of K are inputs 2 co.x + 4 s .. +3
// of the group, so one 8-byte load of a row gives both steps. p0 planes (q8pack), p1 codes, p2 Y, p3 scales; i0 K,
// i1 N, i3 T, i7 y stride.
kernel void mmq8(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort ln [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const int K = a.i[0], N = a.i[1], T = a.i[3], G = K / 32;
    const short2 co = i8coord(ln);
    // Splash's walk: the grid is 16 wide; tiles go in blocks of 16 row tiles (32 tokens each), each block's row tiles
    // down every column tile (64 weight rows) in turn, so a block's int8 rows stay in cache while each column tile's
    // weights stream once per block
    const int rt = (T + 31) / 32, ct = (N + 63) / 64, at = tg.y * 16 + tg.x;
    if (at >= rt * ct) return;
    const int blk = at / (16 * ct), hgt = min(16, rt - blk * 16), wi = at - blk * 16 * ct;
    const int tr = blk * 16 + wi % hgt, tc = wi / hgt;
    const int m0 = tr * 32 + co.y, n0 = tc * 64 + sg * 32; // the lane's first token; the simdgroup's first weight row
    constexpr auto dacc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dset = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dacc, execution_simdgroup> op;
    matmul2d<dset, execution_simdgroup> op0;
    auto ca = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), int32_t>();
    float cf[2][16];
    for (int i = 0; i < 2; i++) for (int e = 0; e < 16; e++) cf[i][e] = 0;
    device const char *wc = P(const char, 0), *codes = P(const char, 1);
    device const half *wd = (device const half *)(wc + (long)((N + 63) & ~63) * K) + n0 + co.x;
    device const float *sa = P(const float, 3);
    device const char *wr[4]; // the lane's weight rows for operand runs q: n0 + co.y + 8 (q & 1) + 16 (q >> 1)
    for (int q = 0; q < 4; q++) { const int n = n0 + co.y + 8 * (q & 1) + 16 * (q >> 1); wr[q] = wc + (long)(n / 64) * G * 2048 + (n % 64) * 32 + 2 * co.x; }
    int mr[4]; // the lane's token rows: fragment hf, half r
    for (int i = 0; i < 4; i++) mr[i] = min(m0 + (i >> 1) * 16 + (i & 1) * 8, T - 1);
    device const char *ar[4];
    for (int i = 0; i < 4; i++) ar[i] = codes + (long)mr[i] * K + 2 * co.x;
    uint2 nw[4], na[4]; // the next group's codes, loaded while this one's products run
    UNROLL for (int q = 0; q < 4; q++) nw[q] = *(device const uint2 *)(wr[q]);
    UNROLL for (int i = 0; i < 4; i++) na[i] = *(device const uint2 *)(ar[i]);
    for (int g = 0; g < G; g++) {
        uint2 wv[4], av[4];
        UNROLL for (int q = 0; q < 4; q++) wv[q] = nw[q];
        UNROLL for (int i = 0; i < 4; i++) av[i] = na[i];
        if (g + 1 < G) {
            UNROLL for (int q = 0; q < 4; q++) nw[q] = *(device const uint2 *)(wr[q] + (long)(g + 1) * 2048);
            UNROLL for (int i = 0; i < 4; i++) na[i] = *(device const uint2 *)(ar[i] + (g + 1) * 32);
        }
        UNROLL for (int s = 0; s < 2; s++) {
            UNROLL for (int q = 0; q < 4; q++) {
                const char4 c = as_type<char4>(s ? wv[q].y : wv[q].x);
                const int base = (q >> 1) * 8 + (q & 1) * 4;
                cb[base] = c.x; cb[base + 1] = c.y; cb[base + 2] = c.z; cb[base + 3] = c.w;
            }
            UNROLL for (int hf = 0; hf < 2; hf++) {
                UNROLL for (int r = 0; r < 2; r++) {
                    const char4 c = as_type<char4>(s ? av[hf * 2 + r].y : av[hf * 2 + r].x);
                    ca[r * 4] = c.x; ca[r * 4 + 1] = c.y; ca[r * 4 + 2] = c.z; ca[r * 4 + 3] = c.w;
                }
                if (s == 0) { if (hf) op0.run(ca, cb, acc1); else op0.run(ca, cb, acc0); }
                else { if (hf) op.run(ca, cb, acc1); else op.run(ca, cb, acc0); }
            }
        }
        const half4 d0 = *(device const half4 *)(wd + (long)g * N), d1 = *(device const half4 *)(wd + (long)g * N + 16);
        float s4[4];
        UNROLL for (int i = 0; i < 4; i++) s4[i] = sa[(long)g * T + mr[i]];
        UNROLL for (int e = 0; e < 16; e++) {
            const int r = (e & 7) >> 2;
            const float d = float((e >> 3) ? d1[e & 3] : d0[e & 3]);
            cf[0][e] = fma(s4[r] * d, float(acc0[e]), cf[0][e]);
            cf[1][e] = fma(s4[2 + r] * d, float(acc1[e]), cf[1][e]);
        }
    }
    device float *Y = P(float, 2);
    if (a.i[8] == 2) { // a hyper-connection mix (planes interleaved): Y[m][c] = sum_s xn[m][s W + c] sig(y[m][4 c + s]) / 4
        const int W = N / 4;
        device const float *xn = P(const float, 4);
        UNROLL for (int hf = 0; hf < 2; hf++) UNROLL for (int e = 0; e < 16; e += 4) {
            const int m = m0 + hf * 16 + ((e & 7) >> 2) * 8, c = (n0 + co.x + 16 * (e >> 3)) >> 2;
            if (m >= T || c >= W) continue;
            float s = 0;
            if (a.p[5]) // xn: the streams before their norm, normed here (p5 a row's inverse norms, p6 the norm weights)
                UNROLL for (int k = 0; k < 4; k++)
                    s += xn[(long)m * N + k * W + c] * P(const float, 5)[m * 4 + k] * P(const float, 6)[k * W + c] * sig(cf[hf][e + k]);
            else UNROLL for (int k = 0; k < 4; k++) s += xn[(long)m * N + k * W + c] * sig(cf[hf][e + k]);
            Y[(long)m * a.i[7] + c] = 0.25f * s;
        }
        return;
    }
    if (a.i[8] == 3) { // an output projection added into the four streams: Y[m][s 2048 + n] += 2 y sig(aux[m][s])
        device const float *g = P(const float, 4);
        UNROLL for (int hf = 0; hf < 2; hf++) UNROLL for (int e = 0; e < 16; e++) {
            const int m = m0 + hf * 16 + ((e & 7) >> 2) * 8, n = n0 + co.x + (e & 3) + 16 * (e >> 3);
            if (m >= T || n >= N) continue;
            const float v = 2.f * cf[hf][e];
            UNROLL for (int s = 0; s < 4; s++) Y[(long)m * a.i[7] + s * N + n] += v * sig(g[(long)m * 260 + s]);
        }
        return;
    }
    if (a.i[8] == 4) { // bf16 outputs, as Splash's prompt projections hand on the recurrent layers' packed rows
        device bfloat *Yb = P(bfloat, 2);
        UNROLL for (int hf = 0; hf < 2; hf++) UNROLL for (int e = 0; e < 16; e++) {
            const int m = m0 + hf * 16 + ((e & 7) >> 2) * 8, n = n0 + co.x + (e & 3) + 16 * (e >> 3);
            if (m < T && n < N) Yb[(long)m * a.i[7] + n] = bfloat(cf[hf][e]);
        }
        return;
    }
    UNROLL for (int hf = 0; hf < 2; hf++) UNROLL for (int e = 0; e < 16; e++) {
        const int m = m0 + hf * 16 + ((e & 7) >> 2) * 8, n = n0 + co.x + (e & 3) + 16 * (e >> 3);
        if (m < T && n < N) Y[(long)m * a.i[7] + n] = cf[hf][e];
    }
}
