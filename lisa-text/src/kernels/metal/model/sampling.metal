// lisa-core Metal kernels: the pick of each row of a head, greedy or by its session's sampler.
#include "kernels/metal/common/prelude.h"
#pragma METAL fp math_mode(relaxed)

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
// temperature, then min_p, top_k and top_p (Splash's order) over the best tokens (by logit, then token), then inverse-CDF with one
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
                // Splash's distribution_end: min_p against the heaviest, then top_k, then the top_p nucleus of the mass
                // those two keep, ending at the first token past it (walked > nucleus)
                int mm = n; float mass = 0;
                for (int i = 1; min_p > 0 && i < n; i++) if (exp((lg[cid[i]] - l0) * inv) < min_p) { mm = i; break; }
                for (int i = 0; i < mm; i++) mass += exp((lg[cid[i]] - l0) * inv);
                const float zz = top_k > 0 || min_p > 0 ? mass : Z;
                if (top_p > 0 && top_p < 1) {
                    float walked = 0;
                    for (int i = 0; i < mm; i++) if ((walked += exp((lg[cid[i]] - l0) * inv)) > top_p * zz) { mm = i + 1; break; }
                }
                float kept = 0;
                for (int i = 0; i < mm; i++) kept += exp((lg[cid[i]] - l0) * inv);
                float acc = 0, want = u * kept; int r = cid[mm - 1];
                for (int i = 0; i < mm; i++) if ((acc += exp((lg[cid[i]] - l0) * inv)) >= want) { r = cid[i]; break; }
                iv[0] = r; iv[2] = mm; fv[2] = kept; fv[3] = l0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            res = iv[0];
        }
        // A verify row with the children its draft drew (p3: dtree's DT_CH rows, 40 words a row: the draft's 16
        // candidates, their q, the draws in order, a uniform each): Splash's vocabulary_draw, recursive rejection
        // sampling without replacement. Child i is taken with probability min(1, p_i / q_i); after each rejection the
        // target becomes its residual max(p - q, 0) and the draft loses the child, both renormalized; with none taken
        // the row draws from the last residual, a candidate or past them a kept token outside them.
        device const int *ch = a.p[3] && t < 16 ? P(const int, 3) + t * 40 : 0;
        if (ch && ch[32] >= 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ti == 0) {
                const float total = cuts ? fv[2] : Z, top = cuts ? fv[3] : mx;
                const int mm = cuts ? iv[2] : 0;
                float w[16], p[16], q[16], inw = 0;
                for (int k = 0; k < 16; k++) {
                    const int x = ch[k];
                    float wk = 0;
                    if (x >= 0 && x < nv && ok(x)) {
                        bool kept = !cuts;
                        for (int j = 0; j < mm && !kept; j++) kept = cid[j] == x;
                        if (kept) wk = exp((lg[x] - top) * inv);
                    }
                    w[k] = wk; inw += wk; p[k] = total > 0 ? wk / total : 0; q[k] = as_type<float>(ch[16 + k]);
                }
                const float outw = max(total - inw, 0.0f);
                float outside = total > 0 ? outw / total : 0;
                int sel = -1;
                for (int c = 0; c < 4 && sel < 0; c++) {
                    const int d = ch[32 + c];
                    if (d < 0) break;
                    if (as_type<float>(ch[36 + c]) * q[d] < p[d]) { sel = ch[d]; break; }
                    float residual = outside;
                    for (int i = 0; i < 16; i++) residual += max(p[i] - q[i], 0.0f);
                    if (!(residual > 0.0f)) break;
                    for (int i = 0; i < 16; i++) p[i] = max(p[i] - q[i], 0.0f) / residual;
                    outside /= residual;
                    q[d] = 0.0f;
                    float rest = 0.0f;
                    for (int i = 0; i < 16; i++) rest += q[i];
                    for (int i = 0; rest > 0.0f && i < 16; i++) q[i] /= rest;
                }
                iv[1] = 0;
                if (sel < 0) {
                    float inside = 0;
                    for (int i = 0; i < 16; i++) inside += p[i];
                    const float point = u * (inside + outside);
                    float cum = 0; int last = 16;
                    for (int i = 0; i < 16 && !(point < cum); i++) if (p[i] > 0.0f) { last = i; cum += p[i]; }
                    if (last < 16 && (point < cum || !(outside > 0.0f))) sel = ch[last];
                    else {
                        const float want = (point - inside) / outside * outw; // past the candidates, in weights
                        auto cand = [&](int x) { for (int k = 0; k < 16; k++) if (ch[k] == x) return true; return false; };
                        if (cuts) {
                            float acc = 0; int r = -1;
                            for (int j = 0; j < mm; j++) {
                                if (cand(cid[j])) continue;
                                r = cid[j];
                                if ((acc += exp((lg[r] - top) * inv)) >= want) break;
                            }
                            sel = r;
                        } else { // the segment the point lies in, the candidates' weights out of theirs
                            float cs = 0; int sg2 = 0; float into = want;
                            for (int i = 0; i < 1024; i++) {
                                float wi = (i < 1023 ? seg[i + 1] : Z) - seg[i];
                                for (int k = 0; k < 16; k++) if (ch[k] >= 0 && ch[k] < nv && ch[k] / per == i) wi -= w[k];
                                if (!(wi > 0.0f)) continue;
                                sg2 = i; into = want - cs; cs += wi;
                                if (cs > want) break;
                            }
                            iv[1] = 1; iv[3] = sg2; fv[5] = into;
                        }
                    }
                }
                iv[0] = sel;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (iv[1] == 1 && ti == iv[3]) {
                float acc = 0; int last = -1;
                for (int i = b0; i < b1; i++) {
                    if (!ok(i)) continue;
                    bool c = false;
                    for (int k = 0; k < 16; k++) c |= ch[k] == i;
                    if (c) continue;
                    last = i;
                    if ((acc += exp((lg[i] - mx) * inv)) >= fv[5]) break;
                }
                iv[0] = last;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (iv[0] >= 0) res = iv[0];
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
