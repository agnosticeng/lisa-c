// lisa-core Metal kernels for Qwen 4: embeddings, gated delta rule, attention, experts, PLE, verify rollback, QSA.

// Token embedding into the four streams. p0 table, p1 tokens, p2 residual; i1 row bytes.
kernel void embed(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]]) {
    int tok = SES(a.p[1], const int, t)[RCELL(t)];
    float w[32];
    deq32(P(const uchar, 0) + (long)tok * a.i[1], c, w);
    device float *r = P(float, 2) + t * 8192 + c * 32;
    for (int s = 0; s < 4; s++) for (int i = 0; i < 32; i++) r[s * 2048 + i] = w[i];
}
// Kernels whose code depends on the number of rows (a row-count specialization or a loop over rows) compile in safe
// math: relaxed mode may contract each specialization or loop version differently, and verify rows must equal serial rows.
#pragma METAL fp math_mode(safe)

// Gated delta rule, one value head per threadgroup of 512 threads, rows in order, each run of rows on its session's state.
// p0 qkvz [T][12288], p1 beta|alpha [T][64], p2 conv w [8192][4], p3 conv state [3][12288], p4 state [32][128][128],
// p5 out [T][4096], p6 dt bias, p7 A, p8 norm, p9 per-row states (state, then conv) or 0; i0 T, i1 where out is
// written in half too, in floats from p5 (0: not); f0 eps.
kernel void gdn(constant A &a [[buffer(0)]], uint h [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float qkv[384], red[16];
    threadgroup float tkv[16][256], tgb[16][3]; // a verify tree's rows: k and v, then g, beta and the k norm (a tape)
    const int hk = h % 16, j = ti >> 2, part = ti & 3, role = ti >> 7, cj = ti & 127, T = a.i[0];
    const int ch = role == 0 ? hk * 128 + cj : role == 1 ? 2048 + hk * 128 + cj : 4096 + h * 128 + cj;
    // value heads h and h + 16 share their q/k channels; each keeps its own copy of their history (heads 16-31 at
    // 8192 + channel), so no threadgroup reads conv state that another one rewrites
    const int sc = role < 2 && h >= 16 ? 8192 + ch : ch;
    device const float *cw = P(const float, 2) + ch * 4;
    const float eps = a.f[0], dt = P(const float, 6)[h], Ah = P(const float, 7)[h], nw = P(const float, 8)[j];
    for (int t0 = 0, t1; t0 < T; t0 = t1) {
        for (t1 = t0 + 1; t1 < T && ROW(t1).x == ROW(t0).x; t1++) {}
        device float *cs = SES(a.p[3], float, t0), *S = SES(a.p[4], float, t0) + h * 16384 + j * 128 + part * 32;
        float h0 = 0, h1 = 0, h2 = 0, M[32];
        if (role < 3) { h0 = cs[sc]; h1 = cs[12288 + sc]; h2 = cs[24576 + sc]; }
        for (int i = 0; i < 32; i++) M[i] = S[i];
        for (int t = t0; t < t1; t++) {
            const int par = TPAR(t);
            if (TON && t > t0 && par != t - 1) { // a tree row whose parent is not the row before: the parent's state, from
                // the session's through its path's rows (Splash: no state per row), and its path's last inputs
                for (int i = 0; i < 32; i++) M[i] = S[i];
                const int d = par < 0 ? 0 : ROW(t).y - TBASE;
                if (role < 3) {
                    float hs[3] = {cs[sc], cs[12288 + sc], cs[24576 + sc]};
                    for (int e = max(0, d - 3); e < d; e++) { hs[0] = hs[1]; hs[1] = hs[2]; hs[2] = P(const float, 0)[TANC(t, e) * 12288 + ch]; }
                    h0 = hs[0]; h1 = hs[1]; h2 = hs[2];
                }
                for (int e = 0; e < d; e++) { // each path row's update, as below
                    const int r = TANC(t, e);
                    const float gr = tgb[r][0], br = tgb[r][1], knr = tgb[r][2];
                    float sk = 0;
                    for (int i = 0; i < 32; i++) { M[i] *= gr; sk += M[i] * tkv[r][part * 32 + i]; }
                    sk = (sk + simd_shuffle_xor(sk, 1)); sk += simd_shuffle_xor(sk, 2);
                    const float dr = (tkv[r][128 + j] - sk * knr) * br;
                    for (int i = 0; i < 32; i++) M[i] += tkv[r][part * 32 + i] * knr * dr;
                }
            }
            device const float *x = P(const float, 0) + t * 12288;
            float v = 0;
            if (role < 3) {
                float x3 = x[ch];
                v = silu(cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * x3);
                h0 = h1; h1 = h2; h2 = x3;
                qkv[ti] = v;
                if (TON && role) tkv[t][ti - 128] = v;
            }
            float sq = simd_sum(role < 2 ? v * v : 0.f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ln == 0) red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float qn = rsqrt(red[0] + red[1] + red[2] + red[3] + eps), kn = rsqrt(red[4] + red[5] + red[6] + red[7] + eps);
            device const float *ba = P(const float, 1) + t * 64;
            float al = ba[32 + h] + dt, g = exp((al > 20.f ? al : log(1.f + exp(al))) * Ah), beta = sig(ba[h]);
            if (TON && ti == 0) { tgb[t][0] = g; tgb[t][1] = beta; tgb[t][2] = kn; }
            float sk = 0;
            for (int i = 0; i < 32; i++) { M[i] *= g; sk += M[i] * qkv[128 + part * 32 + i]; }
            sk = (sk + simd_shuffle_xor(sk, 1)); sk += simd_shuffle_xor(sk, 2);
            float d = (qkv[256 + j] - sk * kn) * beta, o = 0;
            for (int i = 0; i < 32; i++) { M[i] += qkv[128 + part * 32 + i] * kn * d; o += M[i] * qkv[part * 32 + i]; }
            o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2);
            o *= qn * 0.08838834764831845f;
            float ss = simd_sum(part == 0 ? o * o : 0.f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ln == 0) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0;
            for (int i = 0; i < 16; i++) tot += red[i];
            if (part == 0) {
                const float y = o * rsqrt(tot / 128 + eps) * nw * sig(x[8192 + h * 128 + j]);
                P(float, 5)[t * 4096 + h * 128 + j] = y;
                if (a.i[1]) ((device half *)(P(float, 5) + a.i[1]))[t * 4096 + h * 128 + j] = (half)y; // in half too (i1 floats on)
            }
            if (a.p[9] && !TON && t < T - 1) { // state after this row, to roll back rejected draft rows (single session)
                device float *sn = P(float, 9) + (long)t * (32 * 16384 + 3 * 12288);
                for (int i = 0; i < 32; i++) sn[h * 16384 + j * 128 + part * 32 + i] = M[i];
                if (role < 3) { sn[524288 + sc] = h0; sn[524288 + 12288 + sc] = h1; sn[524288 + 24576 + sc] = h2; }
            }
        }
        if (TON) continue; // a verify tree leaves the session's state as it was: gdnfold folds its kept path in
        for (int i = 0; i < 32; i++) S[i] = M[i];
        if (role < 3) { cs[sc] = h0; cs[12288 + sc] = h1; cs[24576 + sc] = h2; }
    }
}

// A verify tree's rows of one value head, as Splash's verify_gdn_fused (Apache-2.0, see NOTICE): no row replays its path
// through the state. A simdgroup a row computes its conv (taps along its path: its ancestors' inputs, then the session's
// conv state), norms and gates; then transforms its query up its path (gdn_decode_transform): with S_j the state after
// the j-th row of the path, S_j z = S_j-1 (g_j (z - c k_j)) + c v_j for c = beta_j (k_j . z), so the row's output is
// S z' + sum c_j v_j over the session's state S. As Splash's decode GDN, the state is read once: into registers (a
// thread a half state row), the previous step's kept path folded in there (its pending rows: their k, v and gates from
// that step's tape; the conv state advanced by their inputs) and written back, then every row's output scanned from
// the registers, a row's dot in one shuffle. The state the step leaves is the one before its own rows, whose k, v and
// gates go on its tape for the next step; gdnfold folds a path alone (fold_now). fp32 throughout,
// lisa's norms and gates (gdn's arithmetic, in another order). Arguments as gdn's, but p9: the layer's tape table (ulong:
// this step's k|v|gates tape, the previous step's, its input rows, the kept path's rows, and their count) and i2: fold
// that path first; one session. Tape rows: k normed [2048] (key heads), v [4096], gates [32], betas [32]. Grid 32 value heads, 256.
constant int GT_ROW = 6208;
kernel void gdnt(constant A &a [[buffer(0)]], uint h [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float qs[16][128], ks[16][128], vs[128][16], co[16][16], dec[16], bet[16]; // ks: then the rows' outputs
    threadgroup uint pth[16];
    const int T = a.i[0], hk = h % 16;
    device const float *X = P(const float, 0), *cw = P(const float, 2);
    device float *cs = SES(a.p[3], float, 0);
    const float eps = a.f[0], dt = P(const float, 6)[h], Ah = P(const float, 7)[h];
    device const ulong *ft = P(const ulong, 9);
    device float *kvc = (device float *)ft[0];
    device const float *kvp = (device const float *)ft[1], *Xp = (device const float *)ft[2];
    device const int *prow = (device const int *)ft[3];
    const int np = a.i[2] ? ((device const int *)ft[4])[0] : 0;
    // the state in registers, a thread a half state row (64 columns): row v, columns 64 part on; the fold and the scan
    // each take a row's dot in one shuffle
    const int v = sg * 16 + (ln >> 1), part = ln & 1;
    device float4 *S4 = (device float4 *)(SES(a.p[4], float, 0) + h * 16384 + v * 128 + part * 64);
    float4 m[16];
    for (int i = 0; i < 16; i++) m[i] = S4[i];
    if (np > 0) { // the pending rows into the state (Splash's gdn_fold_rows)
        for (int j = sg; j < np; j += 8) {
            device const float *r = kvp + (long)prow[j] * GT_ROW;
            for (int g = 0; g < 4; g++) { const int c = 32 * g + ln; ks[j][c] = r[hk * 128 + c]; vs[c][j] = r[2048 + h * 128 + c]; }
            if (ln == 0) { dec[j] = r[6144 + h]; bet[j] = r[6176 + h]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < np; j++) {
            threadgroup const float4 *k4 = (threadgroup const float4 *)ks[j] + part * 16;
            const float g = dec[j];
            float sk = 0;
            for (int i = 0; i < 16; i++) { m[i] *= g; sk += dot(m[i], k4[i]); }
            sk += simd_shuffle_xor(sk, 1);
            const float d = (vs[v][j] - sk) * bet[j];
            for (int i = 0; i < 16; i++) m[i] += k4[i] * d;
        }
        for (int i = 0; i < 16; i++) S4[i] = m[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = sg; t < T; t += 8) { // prologue: a simdgroup a row, channels 32 g + lane
        const int d = ROW(t).y - TBASE;
        uint path = 0;
        for (int e = 0; e <= d; e++) path |= 1u << TANC(t, e);
        // taps at depths d - 3 .. d: the path's rows, before the anchor the history: the conv state rows, then the
        // pending rows' inputs (history row 3 + np + e)
        device const float *tap[4];
        bool own[4];
        for (int j = 0; j < 4; j++) {
            const int e = d - 3 + j, ix = 3 + np + e;
            own[j] = e >= 0 || ix >= 3;
            tap[j] = e >= 0 ? X + (long)TANC(t, e) * 12288 : ix < 3 ? cs + ix * 12288 : Xp + (long)prow[ix - 3] * 12288;
        }
        float q[4], k[4], v[4];
        for (int g = 0; g < 4; g++) {
            const int c = 32 * g + ln;
            for (int role = 0; role < 3; role++) {
                const int ch = role == 0 ? hk * 128 + c : role == 1 ? 2048 + hk * 128 + c : 4096 + h * 128 + c;
                const int sc = role < 2 && h >= 16 ? 8192 + ch : ch;
                float x[4];
                for (int j = 0; j < 4; j++) x[j] = tap[j][own[j] ? ch : sc];
                device const float *w = cw + ch * 4;
                const float y = silu(w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3]);
                if (role == 0) q[g] = y; else if (role == 1) k[g] = y; else v[g] = y;
            }
        }
        const float qn = rsqrt(simd_sum(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) + eps);
        const float kn = rsqrt(simd_sum(k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3]) + eps);
        device float *tr = kvc + (long)t * GT_ROW; // the row on this step's tape
        for (int g = 0; g < 4; g++) {
            const int c = 32 * g + ln;
            qs[t][c] = q[g] * qn * 0.08838834764831845f; ks[t][c] = k[g] * kn; vs[c][t] = v[g];
            if (h < 16) tr[hk * 128 + c] = k[g] * kn;
            tr[2048 + h * 128 + c] = v[g];
        }
        if (ln == 0) {
            device const float *ba = P(const float, 1) + t * 64;
            const float al = ba[32 + h] + dt;
            dec[t] = exp((al > 20.f ? al : log(1.f + exp(al))) * Ah); bet[t] = sig(ba[h]); pth[t] = path;
            tr[6144 + h] = dec[t]; tr[6176 + h] = bet[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (np > 0) // the conv state after the pending rows: history rows np .. np + 2 (read before any is written)
        for (int i = sg * 32 + ln; i < 384; i += 256) {
            const int role = i >> 7, c = i & 127;
            const int ch = role == 0 ? hk * 128 + c : role == 1 ? 2048 + hk * 128 + c : 4096 + h * 128 + c;
            const int sc = role < 2 && h >= 16 ? 8192 + ch : ch;
            float r3[3];
            for (int r = 0; r < 3; r++) { const int ix = np + r; r3[r] = ix < 3 ? cs[ix * 12288 + sc] : Xp[(long)prow[ix - 3] * 12288 + ch]; }
            for (int r = 0; r < 3; r++) cs[r * 12288 + sc] = r3[r];
        }
    for (int t = sg; t < T; t += 8) { // each row's query transformed up its path (rows in preorder: the highest bit first)
        float4 z = ((threadgroup const float4 *)qs[t])[ln];
        for (uint up = pth[t]; up;) {
            const int r = 31 - clz(up);
            up &= ~(1u << r);
            const float4 kr = ((threadgroup const float4 *)ks[r])[ln];
            const float c = bet[r] * simd_sum(dot(kr, z));
            z = dec[r] * (z - c * kr);
            if (ln == 0) co[t][r] = c;
        }
        ((threadgroup float4 *)qs[t])[ln] = z; // only this simdgroup reads row t's query
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the scan, on the state in registers: each row's output, its transformed query against the state plus its path's
    // c_j v_j; outputs to ks (every row's keys were read: the barrier above)
    threadgroup float (*out)[128] = ks;
    for (int t = 0; t < T; t++) {
        threadgroup const float4 *z = (threadgroup const float4 *)qs[t] + part * 16;
        float r = 0;
        for (int i = 0; i < 16; i++) r += dot(m[i], z[i]);
        r += simd_shuffle_xor(r, 1);
        if (part == 0) {
            for (uint up = pth[t]; up; up &= up - 1) { const int j = ctz(up); r += co[t][j] * vs[v][j]; }
            out[t][v] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = sg; t < T; t += 8) { // the gated norm, as gdn's
        float o[4], tot = 0;
        for (int g = 0; g < 4; g++) { o[g] = out[t][32 * g + ln]; tot += o[g] * o[g]; }
        const float inv = rsqrt(simd_sum(tot) / 128 + eps);
        for (int g = 0; g < 4; g++) {
            const int c = 32 * g + ln;
            const float y = o[g] * inv * P(const float, 8)[c] * sig(X[(long)t * 12288 + 8192 + h * 128 + c]);
            P(float, 5)[t * 4096 + h * 128 + c] = y;
            if (a.i[1]) ((device half *)(P(float, 5) + a.i[1]))[t * 4096 + h * 128 + c] = (half)y;
        }
    }
}

// The kept path of a verify tree folded into the session's states, every recurrent layer in one pass (Splash's fold
// of a step's accepted rows), each row as gdn runs it: grid (32 value heads, layers), 512 threads. p0 the layers' qkvz
// rows (16 rows a layer), p1 their beta|alpha rows, p2 each layer's conv w, dt bias and A (addresses), p3 conv states,
// p4 states (session 0's layer 0), p5 the path's rows, p6 their count (from the GPU); f0 eps.
kernel void gdnfold(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float qkv[384], red[16];
    const int h = tg.x, l = tg.y, hk = h % 16, j = ti >> 2, part = ti & 3, role = ti >> 7, cj = ti & 127;
    const int ch = role == 0 ? hk * 128 + cj : role == 1 ? 2048 + hk * 128 + cj : 4096 + h * 128 + cj;
    const int sc = role < 2 && h >= 16 ? 8192 + ch : ch;
    device const ulong *pt = P(const ulong, 2) + 3 * l;
    device const float *cw = (device const float *)pt[0] + ch * 4;
    const float eps = a.f[0], dt = ((device const float *)pt[1])[h], Ah = ((device const float *)pt[2])[h];
    device float *cs = P(float, 3) + (long)l * 3 * 12288, *S = P(float, 4) + (long)l * 32 * 16384 + h * 16384 + j * 128 + part * 32;
    device const int *path = P(const int, 5);
    const int n = P(const int, 6)[0];
    float h0 = 0, h1 = 0, h2 = 0, M[32];
    if (role < 3) { h0 = cs[sc]; h1 = cs[12288 + sc]; h2 = cs[24576 + sc]; }
    for (int i = 0; i < 32; i++) M[i] = S[i];
    for (int k = 0; k < n; k++) {
        const int t = path[k];
        device const float *x = P(const float, 0) + ((long)l * 16 + t) * 12288;
        float v = 0;
        if (role < 3) {
            float x3 = x[ch];
            v = silu(cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * x3);
            h0 = h1; h1 = h2; h2 = x3;
            qkv[ti] = v;
        }
        float sq = simd_sum(role < 2 ? v * v : 0.f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ln == 0) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kn = rsqrt(red[4] + red[5] + red[6] + red[7] + eps);
        device const float *ba = P(const float, 1) + ((long)l * 16 + t) * 64;
        float al = ba[32 + h] + dt, g = exp((al > 20.f ? al : log(1.f + exp(al))) * Ah), beta = sig(ba[h]);
        float sk = 0;
        for (int i = 0; i < 32; i++) { M[i] *= g; sk += M[i] * qkv[128 + part * 32 + i]; }
        sk = (sk + simd_shuffle_xor(sk, 1)); sk += simd_shuffle_xor(sk, 2);
        float d = (qkv[256 + j] - sk * kn) * beta;
        for (int i = 0; i < 32; i++) M[i] += qkv[128 + part * 32 + i] * kn * d;
        threadgroup_barrier(mem_flags::mem_threadgroup); // qkv is the next row's
    }
    for (int i = 0; i < 32; i++) S[i] = M[i];
    if (role < 3) { cs[sc] = h0; cs[12288 + sc] = h1; cs[24576 + sc] = h2; }
}

// The prompt passes below need not equal serial rows (no verify row runs them): relaxed math, as Splash compiles them
#pragma METAL fp math_mode(relaxed)
// The gated delta rule for a prompt (more than 8 rows) in three passes: gdnprep and gdnpost run every row at once, and
// gdnseq runs the state recurrence row by row with no barriers, as each state row only needs the row's normed q and k.
// (A chunked form, which solves 64 rows at a time on the matrix units, ran no faster: each chunk waits on several
// memory round trips in turn.) Arguments as gdn, except p9: the passes' buffer (below); no per-row states.
// Conv input of channel c (conv state slot sc) k rows before row t, whose run of rows of its session starts at t0.
// The prompt's packed rows p0: fp32, or bf16 where i1 (the projection took the int8 path).
inline float gdn_x(constant A &a, long i) { return a.i[1] ? float(P(const bfloat, 0)[i]) : P(const float, 0)[i]; }
inline float gdn_in(constant A &a, device const float *cs, int t, int t0, int k, int c, int sc) {
    return t - k >= t0 ? gdn_x(a, (long)(t - k) * 12288 + c) : cs[(3 + t - k - t0) * 12288 + sc];
}
// The start of row t's run, or a row at least 3 before t.
inline int gdn_run(constant A &a, int t) { int t0 = t; while (t0 > 0 && t - t0 < 3 && ROW(t0 - 1).x == ROW(t).x) t0--; return t0; }
// Grid (T, 16 key heads), 128 threads. Into p9, as Splash's prefill passes hand them on (bf16 but the gates): g|beta
// [T][32][2] in fp32, then in bf16 q [T][2048] (normed, rounded, then scaled), k [T][2048] (normed), v [T][4096], and
// the scan's raw outputs [T][4096].
struct GdnBuf { device float *gb; device bfloat *q, *k, *v, *o; };
inline GdnBuf gdn_buf(device float *p, long T) {
    device bfloat *q = (device bfloat *)(p + T * 64);
    return {p, q, q + T * 2048, q + T * 4096, q + T * 8192};
}
// As Splash's prepare, each tap's row is chosen once for the threadgroup: all four from the packed rows X (fp32, or bf16
// where the projection took the int8 path: gdnprep16) past a run's first 3 rows, else through the conv state.
template <typename X>
inline void gdnprep_t(constant A &a, uint2 tg, ushort cj, ushort sg, ushort ln, threadgroup float *red) {
    const int t = tg.x, h = tg.y, t0 = gdn_run(a, t);
    device const X *x = (device const X *)a.p[0];
    device const float4 *cw = (device const float4 *)a.p[2];
    const GdnBuf B = gdn_buf(P(float, 9), a.i[0]);
    const bool full = t - 3 >= t0;
    device const float *cs = SES(a.p[3], const float, t);
    device const X *r0 = x + (long)(t - 3) * 12288;
    auto conv = [&](int c) {
        const float4 w = cw[c];
        float s;
        if (full) s = w[0] * float(r0[c]) + w[1] * float(r0[12288 + c]) + w[2] * float(r0[24576 + c]) + w[3] * float(r0[36864 + c]);
        else {
            s = w[3] * float(x[(long)t * 12288 + c]);
            for (int k = 1; k <= 3; k++) s += w[3 - k] * (t - k >= t0 ? float(x[(long)(t - k) * 12288 + c]) : cs[(3 + t - k - t0) * 12288 + c]);
        }
        return silu(s);
    };
    // a threadgroup per key head h of a row: its q and k, and its value heads h and h + 16 with their gates
    for (int u = 0; u < 2; u++) B.v[(long)t * 4096 + (h + 16 * u) * 128 + cj] = bfloat(conv(4096 + (h + 16 * u) * 128 + cj));
    if (cj < 2) {
        const int vh = h + 16 * cj;
        device const float *ba = P(const float, 1) + t * 64;
        float al = ba[32 + vh] + P(const float, 6)[vh];
        B.gb[(t * 32 + vh) * 2] = exp((al > 20.f ? al : log(1.f + exp(al))) * P(const float, 7)[vh]); B.gb[(t * 32 + vh) * 2 + 1] = sig(ba[vh]);
    }
    float qv = conv(h * 128 + cj), kv = conv(2048 + h * 128 + cj), sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
    if (ln == 0) { red[sg] = sq; red[4 + sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float eps = a.f[0];
    B.q[(long)t * 2048 + h * 128 + cj] = bfloat(float(bfloat(qv * rsqrt(red[0] + red[1] + red[2] + red[3] + eps))) * 0.08838834764831845f);
    B.k[(long)t * 2048 + h * 128 + cj] = bfloat(kv * rsqrt(red[4] + red[5] + red[6] + red[7] + eps));
}
kernel void gdnprep(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort cj [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float red[8]; gdnprep_t<float>(a, tg, cj, sg, ln, red); }
kernel void gdnprep16(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort cj [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float red[8]; gdnprep_t<bfloat>(a, tg, cj, sg, ln, red); }
#pragma METAL fp math_mode(safe)
// Grid (32 value heads, 8 blocks of 16 state rows), 128 threads. Raw outputs to p9's o in bf16.
kernel void gdnseq(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    // Splash's prefill scan (Apache-2.0, kernels/prefill/gdn.metal): a threadgroup of 128 carries 16 state rows of value
    // head h, 8 threads a row of 16 columns; blocks of 16 tokens of bf16 k, q (of the head's key head), the rows' v and
    // the gates are staged as they are in threadgroup memory while the next block loads into registers. Ours also
    // follows a prompt's rows from session to session, switching the state where the session changes.
    constexpr int B = 16;
    threadgroup bfloat tk[B * 128], tq[B * 128], tv[B * 16];
    threadgroup float tgb[B * 2];
    threadgroup int tss[B];
    const int h = tg.x, j0 = tg.y * 16, jr = ti >> 3, part = ti & 7, j = j0 + jr, hk = h % 16, T = a.i[0];
    const GdnBuf GB = gdn_buf(P(float, 9), T);
    vec<bfloat, 4> fk[2][2], fq[2][2], fv[2]; float fd = 0, fb = 0; int fs = -1;
    auto fetch = [&](int t0) {
        for (int n = 0; n < 2; n++) {
            const int e = (n * 128 + ti) * 8, t = t0 + e / 128;
            if (t < T) {
                const long b = (long)t * 2048 + hk * 128 + e % 128;
                for (int u = 0; u < 2; u++) { fk[n][u] = ((device const vec<bfloat, 4> *)(GB.k + b))[u]; fq[n][u] = ((device const vec<bfloat, 4> *)(GB.q + b))[u]; }
            }
        }
        if (ti < 32) {
            const int e = ti * 8, t = t0 + e / 16;
            if (t < T) for (int u = 0; u < 2; u++) fv[u] = ((device const vec<bfloat, 4> *)(GB.v + (long)t * 4096 + h * 128 + j0 + e % 16))[u];
        }
        if (ti < B && t0 + ti < T) { fd = GB.gb[((long)(t0 + ti) * 32 + h) * 2]; fb = GB.gb[((long)(t0 + ti) * 32 + h) * 2 + 1]; fs = ROW(t0 + ti).x; }
    };
    auto stage = [&]() {
        for (int n = 0; n < 2; n++) {
            const int e = (n * 128 + ti) * 8;
            for (int u = 0; u < 2; u++) { ((threadgroup vec<bfloat, 4> *)(tk + e))[u] = fk[n][u]; ((threadgroup vec<bfloat, 4> *)(tq + e))[u] = fq[n][u]; }
        }
        if (ti < 32) for (int u = 0; u < 2; u++) ((threadgroup vec<bfloat, 4> *)(tv + ti * 8))[u] = fv[u];
        if (ti < B) { tgb[ti] = fd; tgb[B + ti] = fb; tss[ti] = fs; }
    };
    float4 M[4];
    device float *S = 0;
    int cur = -1;
    fetch(0); stage();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t0 = 0; t0 < T; t0 += B) {
        const bool more = t0 + B < T;
        if (more) fetch(t0 + B);
        const int count = min(B, T - t0);
        for (int u = 0; u < count; u++) {
            if (tss[u] != cur) { // the first row, or a new session's
                if (S) for (int c = 0; c < 4; c++) ((device float4 *)S)[c] = M[c];
                cur = tss[u];
                S = SES(a.p[4], float, t0 + u) + h * 16384 + j * 128 + part * 16;
                for (int c = 0; c < 4; c++) M[c] = ((device const float4 *)S)[c];
            }
            const float d = tgb[u], beta = tgb[B + u];
            const threadgroup vec<bfloat, 4> *kp = (const threadgroup vec<bfloat, 4> *)(tk + u * 128 + part * 16);
            const threadgroup vec<bfloat, 4> *qp = (const threadgroup vec<bfloat, 4> *)(tq + u * 128 + part * 16);
            float4 kv[4], pr = 0;
            for (int c = 0; c < 4; c++) { kv[c] = float4(kp[c]); M[c] *= d; pr = fma(M[c], kv[c], pr); }
            float mem = (pr.x + pr.y) + (pr.z + pr.w);
            mem += simd_shuffle_xor(mem, 1); mem += simd_shuffle_xor(mem, 2); mem += simd_shuffle_xor(mem, 4);
            const float delta = (float(tv[u * 16 + jr]) - mem) * beta;
            pr = 0;
            for (int c = 0; c < 4; c++) { M[c] = fma(kv[c], delta, M[c]); pr = fma(M[c], float4(qp[c]), pr); }
            float o = (pr.x + pr.y) + (pr.z + pr.w);
            o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2); o += simd_shuffle_xor(o, 4);
            if (part == 0) GB.o[(long)(t0 + u) * 4096 + h * 128 + j] = bfloat(o);
        }
        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            stage();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int c = 0; c < 4; c++) ((device float4 *)S)[c] = M[c];
}
#pragma METAL fp math_mode(relaxed)
// Grid (T, 32 value heads), 128 threads: the gated RMS norm of each output (from p9's o) into p5, and after the last row of a run its
// session's conv state (q/k channels of heads 16-31 keep their copy at 8192 + channel).
template <typename X>
inline void gdnpost_t(constant A &a, uint2 tg, ushort j, ushort sg, ushort ln, threadgroup float *red) {
    device const X *x = (device const X *)a.p[0];
    const int t = tg.x, h = tg.y, T = a.i[0];
    device float *out = P(float, 5) + t * 4096 + h * 128;
    float o = float(gdn_buf(P(float, 9), T).o[(long)t * 4096 + h * 128 + j]), ss = simd_sum(o * o);
    if (ln == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float eps = a.f[0];
    out[j] = o * rsqrt((red[0] + red[1] + red[2] + red[3]) / 128 + eps) * P(const float, 8)[j] * sig(float(x[(long)t * 12288 + 8192 + h * 128 + j]));
    if (t + 1 < T && ROW(t + 1).x == ROW(t).x) return;
    const int t0 = gdn_run(a, t);
    device float *cs = SES(a.p[3], float, t);
    for (int r = 0; r < 3; r++) {
        int c = r == 0 ? 4096 + h * 128 + j : r == 1 ? h * 128 + j : 2048 + h * 128 + j;
        if (r && h >= 16) break;
        float n0 = gdn_in(a, cs, t, t0, 2, c, c), n1 = gdn_in(a, cs, t, t0, 1, c, c), n2 = float(x[(long)t * 12288 + c]); // slots 0, 1, 2 after the run
        cs[c] = n0; cs[12288 + c] = n1; cs[24576 + c] = n2;
        if (r) { cs[8192 + c] = n0; cs[12288 + 8192 + c] = n1; cs[24576 + 8192 + c] = n2; }
    }
}
kernel void gdnpost(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort j [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float red[4]; gdnpost_t<float>(a, tg, j, sg, ln, red); }
kernel void gdnpost16(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort j [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup float red[4]; gdnpost_t<bfloat>(a, tg, j, sg, ln, red); }

#pragma METAL fp math_mode(relaxed)

// Rotary embedding (NEOX pairs over the first 64 of n dims) of one vector held one value per thread in buf.
inline float rot(threadgroup float *buf, int d, int pos, float base) {
    if (d >= 64) return buf[d];
    float th = (float)pos * precise::pow(base, -(float)(d & 31) / 32.f), c = precise::cos(th), s = precise::sin(th);
    return d < 32 ? buf[d] * c - buf[d + 32] * s : buf[d - 32] * s + buf[d] * c;
}

// Key/value cache cells: 2 heads x 256 values in the format TY: 16 F16; 8 int8 and an F16 scale per 32;
// 4 int4 and an F16 scale per 32. Values first, then scales.
inline int kv_bytes() { return TY == 16 ? 1024 : TY == 8 ? 544 : 288; }
// Store value x of dimension i (= head * 256 + d) of a cell; the 32 lanes of a simdgroup hold 32 consecutive dimensions.
inline void kv_put(device uchar *c, int i, float x, ushort ln) {
    if (TY == 16) { ((device half *)c)[i] = x; return; }
    float m = simd_max(fabs(x));
    if (TY == 8) return; // rope writes it (kv_put8): a scale over the head's 256 values
    float s = m / 7.f;
    uint q = (uint)(clamp(s > 0 ? rint(x / s) : 0.f, -8.f, 7.f) + 8.f), hi = simd_shuffle_down(q, 1);
    if (!(ln & 1)) c[i / 2] = q | hi << 4;
    if (ln == 0) ((device half *)(c + 256))[i / 32] = s;
}
// Eight values of a cell from dimension i (a multiple of 8).
inline void kv_get(device const uchar *c, int i, thread float4 &a, thread float4 &b) {
    if (TY == 16) { device const half4 *h = (device const half4 *)c + i / 4; a = float4(h[0]); b = float4(h[1]); return; }
    if (TY == 8) { float s = ((device const float *)(c + 512))[i / 256]; device const char4 *q = (device const char4 *)(c + i);
        a = float4(q[0]) * s; b = float4(q[1]) * s; return; }
    float s = ((device const half *)(c + 256))[i / 32]; uint4 u = uint4(*(device const uint *)(c + i / 2));
    a = (float4((u >> uint4(0, 4, 8, 12)) & 15) - 8.f) * s; b = (float4((u >> uint4(16, 20, 24, 28)) & 15) - 8.f) * s;
}


// q/k norm, rotary on the first 64 dims, cache write (format TY). Grid (T, 16 q heads + 2 kv heads), 256 threads.
// p0 q|gate [T][8192], p1 k [T][512], p2 v [T][512], p3 q norm, p4 k norm, p5 q out [T][16][256], p6 K, p7 V, p8 or, for
// the prompt path, q out half and scaled by 1/16, [2 kv heads][T][8][256]; i0 T; f0 eps, f1 base.
kernel void rope(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[8], buf[256];
    const int t = tg.x, h = tg.y, kvh = h - 16, pos = ROW(t).y, cell = RCELL(t);
    float x = h < 16 ? P(const float, 0)[t * 8192 + h * 512 + d] : P(const float, 1)[t * 512 + kvh * 256 + d];
    buf[d] = x * rsqrt(tg_sum(x * x, red, sg, ln, 8) / 256 + a.f[0]) * P(const float, h < 16 ? 3 : 4)[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = rot(buf, d, pos, a.f[1]);
    if (h < 16 && a.p[8]) P(half, 8)[((long)((h >> 3) * a.i[0] + t) * 8 + (h & 7)) * 256 + d] = half(y * 0.0625f);
    else if (h < 16) P(float, 5)[(t * 16 + h) * 256 + d] = y;
    else if (TY == 8) { // Splash's INT8 pages: int8 codes and one fp32 scale (max / 127) per (kv head, token)
        threadgroup float mk[8], mv[8];
        const float v = P(const float, 2)[t * 512 + kvh * 256 + d], ak = simd_max(fabs(y)), av = simd_max(fabs(v));
        if (ln == 0) { mk[sg] = ak; mv[sg] = av; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float xk = 0, xv = 0;
        for (int k = 0; k < 8; k++) { xk = max(xk, mk[k]); xv = max(xv, mv[k]); }
        device uchar *ck = SES(a.p[6], uchar, t) + (long)cell * kv_bytes(), *cv = SES(a.p[7], uchar, t) + (long)cell * kv_bytes();
        ck[kvh * 256 + d] = (uchar)(char)(xk > 0 ? rint(y * 127.f / xk) : 0.f);
        cv[kvh * 256 + d] = (uchar)(char)(xv > 0 ? rint(v * 127.f / xv) : 0.f);
        if (d == 0) { ((device float *)(ck + 512))[kvh] = xk / 127.f; ((device float *)(cv + 512))[kvh] = xv / 127.f; }
    } else {
        kv_put(SES(a.p[6], uchar, t) + (long)cell * kv_bytes(), kvh * 256 + d, y, ln);
        kv_put(SES(a.p[7], uchar, t) + (long)cell * kv_bytes(), kvh * 256 + d, P(const float, 2)[t * 512 + kvh * 256 + d], ln);
    }
}

// Attention with sigmoid output gate over the row's cells: all positions up to its own, or its QSA selection, split in
// chunks of AC positions (flash decoding: a row's thousands of positions over many threadgroups, not one), each
// chunk's partial (max, sum, values) to p6, which attnc combines in chunk order: a row's result does not depend on
// the other rows. Grid (T, 16 x AN chunks), 8 simdgroups. p0 q, p1 K, p2 V, p5 selections [T][2053] (count first) or 0.
constant constexpr int AC = 256, AN = (2053 + AC - 1) / AC;
inline int att_n(constant A &a, int t) { device const int *sel = a.p[5] ? P(const int, 5) + t * 2053 : 0; return sel && sel[0] > 0 ? sel[0] : ROW(t).y + 1; }
kernel void attn(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float ms[8], ls[8], acc[8][256];
    const int t = tg.x, h = tg.y % 16, z = tg.y / 16, kvh = h / 8, n = att_n(a, t), i0 = z * AC, i1 = min(n, i0 + AC);
    if (i0 >= n) return;
    device const int *sel = a.p[5] ? P(const int, 5) + t * 2053 : 0;
    const bool sp = sel && sel[0] > 0;
    device const uchar *K = SES(a.p[1], const uchar, t), *V = SES(a.p[2], const uchar, t);
    const int j0 = kvh * 256 + ln * 8;
    device const float4 *q4 = (device const float4 *)(P(const float, 0) + (t * 16 + h) * 256 + ln * 8);
    float4 q0 = q4[0] * 0.0625f, q1 = q4[1] * 0.0625f, o0 = 0, o1 = 0;
    float m = -INFINITY, l = 0;
    for (int i = i0 + sg; i < i1; i += 8) {
        long p = TCELL(t, sp ? sel[1 + i] : i);
        float4 k0, k1, v0, v1;
        kv_get(K + p * kv_bytes(), j0, k0, k1); kv_get(V + p * kv_bytes(), j0, v0, v1);
        float s = simd_sum(dot(q0, k0) + dot(q1, k1)), mn = max(m, s), c = exp(m - mn), e = exp(s - mn);
        l = l * c + e; o0 = o0 * c + e * v0; o1 = o1 * c + e * v1; m = mn;
    }
    if (ln == 0) { ms[sg] = m; ls[sg] = l; }
    for (int i = 0; i < 4; i++) { acc[sg][ln * 8 + i] = o0[i]; acc[sg][ln * 8 + 4 + i] = o1[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY, Ls = 0, o = 0;
    for (int i = 0; i < 8; i++) M = max(M, ms[i]);
    for (int i = 0; i < 8; i++) if (ms[i] > -INFINITY) { float c = exp(ms[i] - M); Ls += ls[i] * c; o += acc[i][ti] * c; }
    device float *pt = P(float, 6) + ((long)(t * 16 + h) * AN + z) * 258;
    pt[2 + ti] = o;
    if (ti == 0) { pt[0] = M; pt[1] = Ls; }
}
// The chunks of attn combined in order, then the gate: p3 q|gate, p4 out, p5 selections or 0, p6 the partials; i0
// where out is written in half too, in floats from p4 (0: not). Grid (T, 16), 256 threads.
kernel void attnc(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int t = tg.x, h = tg.y, nc = (att_n(a, t) + AC - 1) / AC;
    device const float *pt = P(const float, 6) + (long)(t * 16 + h) * AN * 258;
    float M = -INFINITY, Ls = 0, o = 0;
    for (int z = 0; z < nc; z++) M = max(M, pt[z * 258]);
    for (int z = 0; z < nc; z++) if (pt[z * 258] > -INFINITY) { const float c = exp(pt[z * 258] - M); Ls += pt[z * 258 + 1] * c; o += pt[z * 258 + 2 + ti] * c; }
    const float y = o / Ls * sig(P(const float, 3)[t * 8192 + h * 512 + 256 + ti]);
    P(float, 4)[t * 4096 + h * 256 + ti] = y;
    if (a.i[0]) ((device half *)(P(float, 4) + a.i[0]))[t * 4096 + h * 256 + ti] = (half)y; // in half too (i0 floats on)
}

// The prompt path's attention lists: for each tile of 8 rows (consecutive positions of one session), the blocks of 4
// positions any of its rows attends, in block order, each with a mask of those rows (entry = block << 8 | mask). A row
// attends its QSA selection (sel: count, then positions, 512 blocks and its own last block's) or, without one, every
// block up to its own. A threadgroup of 256 a tile marks the rows' blocks a window of 1024 blocks at a time, then
// compacts the window's marked blocks in order. p0 sel [T][2053], p1 lists [tiles][1 + 8 * 513]; i0 T.
// A verify's history bound: positions below it are every row's (its tree's anchor, or its first row's position).
inline int att_base(constant A &a) { return TON ? TBASE : ROW(0).y; }
kernel void attlist(constant A &a [[buffer(0)]], uint tile [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint mk[1024];
    threadgroup uint wsum[8];
    const int T = a.i[0], t0 = tile * 8, rows = min(8, T - t0);
    device const int *sel = P(const int, 0);
    device int *out = P(int, 1) + (long)tile * (1 + 8 * 513);
    // i1 1 (a verify's rows): only the history below att_base, the blocks with a position under it (attns)
    const int B = a.i[1] ? att_base(a) : 0;
    const int top = B > 0 ? (B - 1) >> 2 : ROW(t0 + rows - 1).y >> 2; // the last row's own block, the highest any row attends
    int n = 0;
    for (int w0 = 0; w0 <= top; w0 += 1024) {
        for (int i = ti; i < 1024; i += 256) atomic_store_explicit(&mk[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < rows; r++) {
            const int t = t0 + r, own = B > 0 ? (B - 1) >> 2 : ROW(t).y >> 2;
            device const int *sr = sel + (long)t * 2053;
            if (sr[0] > 0) {
                for (int i = ti; i < 512; i += 256) { int b = (sr[1 + 4 * i] >> 2) - w0; if (b >= 0 && b < 1024 && b + w0 <= top) atomic_fetch_or_explicit(&mk[b], 1u << r, memory_order_relaxed); }
                // its own block (with i1, its positions under the bound: the row's own block may start below it)
                const int ob = B > 0 ? ROW(t).y >> 2 : own;
                if (ti == 0 && ob <= top && ob - w0 >= 0 && ob - w0 < 1024) atomic_fetch_or_explicit(&mk[ob - w0], 1u << r, memory_order_relaxed);
            } else for (int b = max(w0, 0) + ti; b <= min(own, w0 + 1023); b += 256) atomic_fetch_or_explicit(&mk[b - w0], 1u << r, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m[4], c = 0; // thread ti compacts blocks 4 ti .. 4 ti + 3 of the window
        for (int k = 0; k < 4; k++) { m[k] = atomic_load_explicit(&mk[4 * ti + k], memory_order_relaxed); c += m[k] != 0; }
        const uint ex = simd_prefix_exclusive_sum(c), tot = simd_sum(c);
        if (ln == 0) wsum[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = 0, all = 0;
        for (int w = 0; w < 8; w++) { before += w < (int)sg ? wsum[w] : 0; all += wsum[w]; }
        uint at = n + before + ex;
        for (int k = 0; k < 4; k++) if (m[k]) out[1 + at++] = (w0 + 4 * ti + k) << 8 | (int)m[k];
        n += all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ti == 0) out[0] = n;
}

constant constexpr int AS = 32; // a verify tile's splits (attns)
// The attention tile, as Splash's sparse tile (sparse_attention_tile.h, Apache-2.0): a threadgroup takes 8 rows (of one
// session) times the 8 query heads of one kv head, 64 fused rows on the matrix units, over a run of blocks of 4
// positions (p5's list, each entry with a bit per row, or every block), 32 positions a step: the step's keys staged,
// QK into scores, an online softmax in fp32 in lanes of 8 positions of a fused row, then PV on the values staged where
// the keys were. Q8 (the int8 cache, one scale per kv head and position): the stage holds the raw codes, the softmax
// scales the scores by the keys' scales and the probabilities, in bf16, by the values'; else the stage holds half.
// a probability in the stage's type (bf16 or half)
template <typename T> inline void prob_put(threadgroup T &d, float v) { d = T(v); }
template <bool Q8> struct AttnScr;
template <> struct AttnScr<true> { int8_t stage[32 * 256]; float scores[64 * 32], rmax[64], rsum[64], rscale[64], ksc[32], vsc[32]; bfloat prob[64 * 32]; int ent[8]; atomic_uint resc; };
template <> struct AttnScr<false> { half stage[32 * 256]; float scores[64 * 32], rmax[64], rsum[64], rscale[64], ksc[32], vsc[32]; half prob[64 * 32]; int ent[8]; atomic_uint resc; };
// SPLIT false (attnq, a prompt): every row's positions up to its own, the output gated to p4. SPLIT true (attns, a
// verify): positions below B, split z of AS, the partials to p6.
template <bool Q8, bool SPLIT>
inline void attn_tile(constant A &a, uint2 tg, ushort ti, threadgroup AttnScr<Q8> &S) {
    constexpr int M = 64, N = 32, D = 256;
    // Splash's order: group.x the kv head and split, kv head first (x = split * 2 + head), group.y the tile, so the two
    // heads of a tile, whose cells share their cache lines, run side by side
    const int T = a.i[0], tile = tg.y, z = SPLIT ? tg.x / 2 : 0, kvh = tg.x % 2, t0 = tile * 8, rows = min(8, T - t0);
    const int pos0 = ROW(t0).y, B = SPLIT ? att_base(a) : 0, last = SPLIT ? B - 1 : pos0 + rows - 1;
    device const uchar *K = SES(a.p[1], const uchar, t0), *V = SES(a.p[2], const uchar, t0);
    device const int *list = a.p[5] ? P(const int, 5) + (long)tile * (1 + 8 * 513) : 0;
    const int count = list ? list[0] : last / 4 + 1;
    int e0 = 0, e1 = count;
    if (SPLIT) { // Splash's partition (splash_sparse_split_entries): whole steps of 8 blocks, at least 48 a split unless
        // that leaves fewer than AS splits of the list's steps
        const int units = (count + 7) / 8, used = clamp(max((count + 47) / 48, min(AS, units)), 1, AS), per = ((count + used - 1) / used + 7) & ~7;
        e0 = min(count, z * per); e1 = min(count, e0 + per);
    }
    if (ti < M) { S.rmax[ti] = -INFINITY; S.rsum[ti] = 0; }
    auto qt = tensor(P(half, 0) + ((long)(kvh * T + t0) * 8) * D, dextents<int, 2>(D, M), array<int, 2>({1, D}));
    auto st = tensor(S.scores, dextents<int, 2>(N, M), array<int, 2>({1, N}));
    auto pt = tensor(S.prob, dextents<int, 2>(N, M), array<int, 2>({1, N}));
    auto kv = tensor(S.stage, dextents<int, 2>(D, N), array<int, 2>({1, D}));
    tensor_ops::matmul2d<tensor_ops::matmul2d_descriptor(M, N, D, false, true, false,
        tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> qk;
    tensor_ops::matmul2d<tensor_ops::matmul2d_descriptor(M, D, N, false, false, true,
        tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> pv;
    auto run = pv.template get_destination_cooperative_tensor<decltype(pt), decltype(kv), float>();
    for (ushort i = 0; i < run.get_capacity(); i++) if (run.is_valid_element(i)) run[i] = 0;
    // a step's positions into the stage, keys or values; a position of no entry or past the bound is zero
    auto gather = [&](device const uchar *C, bool keys) {
        if (Q8) { // the codes as they are, 32 bytes a thread (splash_sparse_gather); the scales with the keys
            const int j = ti >> 3, pc = ti & 7, e = S.ent[j >> 2], p = (e >> 8) * 4 + (j & 3);
            const bool live = e >= 0 && p <= last;
            uint4 w0 = 0, w1 = 0;
            if (live) { device const uint4 *src = (device const uint4 *)(C + (long)p * kv_bytes() + kvh * 256 + pc * 32); w0 = src[0]; w1 = src[1]; }
            ((threadgroup uint4 *)S.stage)[(j * D + pc * 32) / 16] = w0;
            ((threadgroup uint4 *)S.stage)[(j * D + pc * 32) / 16 + 1] = w1;
            if (keys && pc == 0) {
                S.ksc[j] = live ? ((device const float *)(K + (long)p * kv_bytes() + 512))[kvh] : 0.f;
                S.vsc[j] = live ? ((device const float *)(V + (long)p * kv_bytes() + 512))[kvh] : 0.f;
            }
            return;
        }
        for (int c = ti; c < N * 32; c += 256) {
            const int j = c >> 5, pc = c & 31, e = S.ent[j >> 2], p = (e >> 8) * 4 + (j & 3);
            float4 x = 0, y = 0;
            if (e >= 0 && p <= last) kv_get(C + (long)p * kv_bytes(), kvh * 256 + pc * 8, x, y);
            ((threadgroup half4 *)S.stage)[(j * D + pc * 8) / 4] = half4(x);
            ((threadgroup half4 *)S.stage)[(j * D + pc * 8) / 4 + 1] = half4(y);
        }
    };
    auto meta = [&](int i0) { if (ti < 8) S.ent[ti] = i0 + ti < e1 ? (list ? list[1 + i0 + ti] : (i0 + ti) << 8 | 255) : -1; };
    meta(e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i0 = e0; i0 < e1; i0 += 8) {
        gather(K, true);
        if (ti == 0) atomic_store_explicit(&S.resc, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sc = qk.template get_destination_cooperative_tensor<decltype(qt), decltype(kv), float>();
        qk.run(qt, kv, sc);
        sc.store(st);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gather(V, false); // the values replace the keys while the softmax reads only the scores and scales
        { // softmax lane ti: fused row ti / 4, positions (ti % 4) * 8 .. (splash_sparse_softmax_lane)
            const int fr = ti >> 2, col = (ti & 3) * 8, row = min(fr >> 3, rows - 1), end = SPLIT ? B - 1 : pos0 + row;
            float s[8], lm = -INFINITY;
            for (int j = 0; j < 8; j++) {
                const int e = S.ent[(col + j) >> 2], p = (e >> 8) * 4 + ((col + j) & 3);
                const bool ok = e >= 0 && ((e >> row) & 1) && p <= end;
                s[j] = ok ? S.scores[fr * N + col + j] * (Q8 ? S.ksc[col + j] : 1.f) : -INFINITY;
                lm = max(lm, s[j]);
            }
            lm = max(lm, simd_shuffle_xor(lm, 1)); lm = max(lm, simd_shuffle_xor(lm, 2));
            const float pm = S.rmax[fr], nm = max(pm, lm);
            float ls = 0;
            for (int j = 0; j < 8; j++) { s[j] = s[j] == -INFINITY ? 0.f : fast::exp(s[j] - nm); ls += s[j]; }
            ls += simd_shuffle_xor(ls, 1); ls += simd_shuffle_xor(ls, 2);
            for (int j = 0; j < 8; j++) prob_put(S.prob[fr * N + col + j], Q8 ? s[j] * S.vsc[col + j] : s[j]);
            if (col == 0) {
                const float c = nm == -INFINITY || nm == pm ? 1.f : fast::exp(pm - nm);
                S.rscale[fr] = c; S.rsum[fr] = S.rsum[fr] * c + ls; S.rmax[fr] = nm;
                if (c != 1.f) atomic_store_explicit(&S.resc, 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i0 + 8 < e1) meta(i0 + 8);
        if (atomic_load_explicit(&S.resc, memory_order_relaxed))
            for (ushort i = 0; i < run.get_capacity(); i++) if (run.is_valid_element(i)) run[i] *= S.rscale[run.get_multidimensional_index(i)[1]];
        pv.run(pt, kv, run);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (SPLIT) { // partial of (row t, head h, split z) at ((t * 16 + h) * AS + z) * 258: max, sum, then the 256 values
        for (ushort i = 0; i < run.get_capacity(); i++) {
            if (!run.is_valid_element(i)) continue;
            auto c = run.get_multidimensional_index(i);
            const int d = c[0], fr = c[1], r = fr >> 3, h = kvh * 8 + (fr & 7);
            if (r < rows) P(float, 6)[((long)((t0 + r) * 16 + h) * AS + z) * 258 + 2 + d] = run[i];
        }
        if (ti < M && (ti >> 3) < rows) {
            device float *pt0 = P(float, 6) + ((long)((t0 + (ti >> 3)) * 16 + kvh * 8 + (ti & 7)) * AS + z) * 258;
            pt0[0] = S.rmax[ti]; pt0[1] = S.rsum[ti];
        }
        return;
    }
    for (ushort i = 0; i < run.get_capacity(); i++) {
        if (!run.is_valid_element(i)) continue;
        auto c = run.get_multidimensional_index(i);
        const int d = c[0], fr = c[1], r = fr >> 3, h = kvh * 8 + (fr & 7), t = t0 + r;
        if (r >= rows) continue;
        const float g = P(const float, 3)[(long)t * 8192 + h * 512 + 256 + d];
        P(float, 4)[(long)t * 4096 + h * 256 + d] = run[i] / S.rsum[fr] / (1.f + exp(-g));
    }
}

// Prompt attention: the tile over the blocks of 4 positions its rows attend (p5's lists, or every block up to the last
// row's). Grid (tiles, 2), 256 threads. p0 queries half [2][T][8][256] (scaled), p1 K, p2 V, p3 q|gate [T][8192], p4
// out [T][4096], p5 lists or 0; i0 T. Grid (2, tiles). attnq8: the int8 cache's.
kernel void attnq(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup AttnScr<false> S; attn_tile<false, false>(a, tg, ti, S);
}
kernel void attnq8(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup AttnScr<true> S; attn_tile<true, false>(a, tg, ti, S);
}

// A verify's attention at long context, as Splash's sparse split and reduce (Apache-2.0): the step's rows (one
// session, positions from B, its tree's anchor or its first row's) share their history below B. attns: a threadgroup
// takes 8 rows times a kv head's 8 query heads, 64 fused rows on the matrix units as attnq, over its split of the
// tile's history blocks (attlist with i1 = B: the blocks any of the 8 rows selected, each with its rows' mask), and
// writes each fused row's partial (max, sum, values) to p6. Grid (tiles x AS splits, 2), 256 threads. p0 queries half
// [2][T][8][256] (scaled), p1 K, p2 V, p5 lists or 0 (every block below B); i0 T.
kernel void attns(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup AttnScr<false> S; attn_tile<false, true>(a, tg, ti, S);
}
kernel void attns8(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup AttnScr<true> S; attn_tile<true, true>(a, tg, ti, S);
}
// attnr: row t's own positions from B (its selected ones, the tail of its selection, which ixtop keeps in position
// order, or all to its own; a tree's through its
// ancestors' cells), 8 simdgroups over them as attn, then the AS history partials of attns and theirs combined in order,
// then the gate as attnc; as Splash's reduce, a threadgroup a row and query head. Grid (T, 16), 256 threads. p0 queries
// half (as attns), p1 K, p2 V, p3 q|gate, p4 out, p5 selections [T][2053] or 0, p6 the partials; i0 T, i1 where out is written in
// half too (as attnc).
kernel void attnr(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float ms[8], ls[8], acc[8][256];
    const int T = a.i[0], t = tg.x, h = tg.y, kvh = h >> 3, B = att_base(a);
    device const int *sel = a.p[5] ? P(const int, 5) + (long)t * 2053 : 0;
    const bool sp = sel && sel[0] > 0;
    int f = sp ? sel[0] : 0; // the selection's first entry from B (1-based): a short tail
    if (sp) while (f > 0 && sel[f] >= B) f--;
    device const int *own = sp ? sel + f + 1 : 0;
    const int n = sp ? sel[0] - f : ROW(t).y + 1 - B;
    device const uchar *K = SES(a.p[1], const uchar, t), *V = SES(a.p[2], const uchar, t);
    const int j0 = kvh * 256 + ln * 8;
    device const half4 *q4 = (device const half4 *)(P(const half, 0) + ((long)(kvh * T + t) * 8 + (h & 7)) * 256 + ln * 8);
    const float4 q0 = float4(q4[0]), q1 = float4(q4[1]);
    float4 o0 = 0, o1 = 0;
    float m = -INFINITY, l = 0;
    for (int i = sg; i < n; i += 8) {
        const long p = TCELL(t, own ? own[i] : B + i);
        float4 k0, k1, v0, v1;
        kv_get(K + p * kv_bytes(), j0, k0, k1); kv_get(V + p * kv_bytes(), j0, v0, v1);
        const float s = simd_sum(dot(q0, k0) + dot(q1, k1)), mn = max(m, s), c = exp(m - mn), e = exp(s - mn);
        l = l * c + e; o0 = o0 * c + e * v0; o1 = o1 * c + e * v1; m = mn;
    }
    if (ln == 0) { ms[sg] = m; ls[sg] = l; }
    for (int k = 0; k < 4; k++) { acc[sg][ln * 8 + k] = o0[k]; acc[sg][ln * 8 + 4 + k] = o1[k]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // thread ti: dimension ti; the history's splits in order, then the own part's 8
    device const float *pt = P(const float, 6) + (long)(t * 16 + h) * AS * 258;
    float M = -INFINITY;
    for (int z = 0; z < AS; z++) M = max(M, pt[z * 258]);
    for (int k = 0; k < 8; k++) M = max(M, ms[k]);
    float Ls = 0, y = 0;
    for (int z = 0; z < AS; z++) { const float mz = pt[z * 258]; if (mz > -INFINITY) { const float c = exp(mz - M); Ls += pt[z * 258 + 1] * c; y += pt[z * 258 + 2 + ti] * c; } }
    for (int k = 0; k < 8; k++) if (ms[k] > -INFINITY) { const float c = exp(ms[k] - M); Ls += ls[k] * c; y += acc[k][ti] * c; }
    const float r = y / Ls * sig(P(const float, 3)[t * 8192 + h * 512 + 256 + ti]);
    P(float, 4)[t * 4096 + h * 256 + ti] = r;
    if (a.i[1]) ((device half *)(P(float, 4) + a.i[1]))[t * 4096 + h * 256 + ti] = (half)r;
}

// Router: softmax top 8 of 256, weights over their sum. One simdgroup per token. p0 logits, p1 ids, p2 weights; i0 routes
// a row: 8, or 9 with the shared slice (Splash's moe_route_selection): route 8 expert 256, weight the sigmoid of the
// shared gate p3.
kernel void topk(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ln [[thread_index_in_simdgroup]]) {
    float v[8], sel[8]; int id[8];
    for (int j = 0; j < 8; j++) v[j] = P(const float, 0)[t * 256 + ln + 32 * j];
    for (int k = 0; k < 8; k++) {
        float b = -INFINITY; int bi = 1 << 30;
        for (int j = 0; j < 8; j++) if (v[j] > b) { b = v[j]; bi = ln + 32 * j; }
        float mx = simd_max(b);
        int idx = simd_min(b == mx ? bi : 1 << 30);
        if (idx % 32 == ln) v[idx / 32] = -INFINITY;
        sel[k] = mx; id[k] = idx;
    }
    if (ln) return;
    const int R = a.i[0];
    float s = 0, m = sel[0];
    for (int k = 0; k < 8; k++) { sel[k] = exp(sel[k] - m); s += sel[k]; }
    for (int k = 0; k < 8; k++) { P(int, 1)[t * R + k] = id[k]; P(float, 2)[t * R + k] = sel[k] / s; }
    if (R == 9) { P(int, 1)[t * 9 + 8] = 256; P(float, 2)[t * 9 + 8] = sig(P(const float, 3)[t]); }
}

// MoE output into the streams. Grid (T, 8), 256 threads. p0 expert out [T*8][2048] (half with i0), p1 weights, p2 shared out, p3 shared gate, p4 injection (stride 260), p5 residual.
// i1 9: rows of 9 routes, the shared slice's the last (no p2, p3), summed in route order as Splash's moe_combine_value.
kernel void moe(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int t = tg.x, i = tg.y * 256 + ti, R = a.i[1] == 9 ? 9 : 8;
    float o = R == 9 ? 0.f : sig(P(const float, 3)[t]) * P(const float, 2)[t * 2048 + i];
    for (int k = 0; k < R; k++) {
        const long r = (long)(a.p[6] ? P(const int, 6)[t * R + k] : t * R + k) * 2048 + i;
        o += P(const float, 1)[t * R + k] * (a.i[0] ? (float)P(const half, 0)[r] : P(const float, 0)[r]);
    }
    device const float *inj = P(const float, 4) + t * 260;
    for (int s = 0; s < 4; s++) P(float, 5)[t * 8192 + s * 2048 + i] += o * 2.f * sig(inj[s]);
}

// PLE n-gram rows and gather. Grid T, 128 threads. p0 tokens, p1 hash constants (3 multipliers, 16 offsets, 16 sizes as u64),
// p2 table (IQ4_NL rows of 128), p3 embedding [T][2048]; i1 eos.
kernel void ple_rows(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int pos = ROW(t).y, h = ti >> 3, c = (ti & 7) >> 1; // 16 heads x 4 chunks, 2 threads each
    device const int *tok = SES(a.p[0], const int, t);
    device const ulong *hc = P(const ulong, 1);
    long ctx[3] = {tok[RCELL(t)], a.i[1], a.i[1]};
    bool cut = false;
    for (int s = 1; s < 3; s++) { long u = pos - s < 0 ? -1 : tok[TCELL(t, pos - s)]; cut = cut || u < 0 || u == a.i[1]; ctx[s] = cut ? a.i[1] : u; }
    int n = h < 8 ? 2 : 3;
    ulong mixed = (ulong)ctx[0] * hc[0];
    for (int j = 1; j < n; j++) mixed ^= (ulong)ctx[j] * hc[j];
    long row = (long)(mixed % hc[19 + h] + hc[3 + h]);
    if (ti & 1) return;
    float w[32];
    deq32(P(const uchar, 2) + row * 72, c, w);
    for (int i = 0; i < 32; i++) P(float, 3)[t * 2048 + h * 128 + c * 32 + i] = w[i];
}

// PLE gate per stream. Grid (T, 4), 256 threads. p0 normed key, p1 normed query, p2 value [T][2048], p3 gated [T][8192].
kernel void ple_gate(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const int o = tg.x * 8192 + tg.y * 2048;
    float s = 0;
    for (int i = ti; i < 2048; i += 256) s += P(const float, 0)[o + i] * P(const float, 1)[o + i];
    s = tg_sum(s, red, sg, ln, 8) * 0.02209708691207961f;
    float g = sig(sign(s) * sqrt(max(fabs(s), 1e-6f)));
    for (int i = ti; i < 2048; i += 256) P(float, 3)[o + i] = P(const float, 2)[tg.x * 2048 + i] * g;
}
#pragma METAL fp math_mode(safe)

// PLE causal conv (kernel 4, dilation 3) + SiLU, added with the gated value into the streams; each run of rows on its
// session's history. Grid 32, 256 threads (one channel each). p0 normed [T][8192], p1 gated, p2 weight f16 [8192][4],
// p3 history [9][8192], p4 residual, p5 per-row histories or 0 (single session); i0 T.
kernel void ple_conv(constant A &a [[buffer(0)]], uint tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int c = tg * 256 + ti, T = a.i[0];
    device const float *xn = P(const float, 0);
    device const half *w = P(const half, 2) + c * 4;
    for (int t0 = 0, t1; t0 < T; t0 = t1) {
        for (t1 = t0 + 1; t1 < T && ROW(t1).x == ROW(t0).x; t1++) {}
        device float *hist = SES(a.p[3], float, t0);
        float hv[9];
        for (int k = 0; k < 9; k++) hv[k] = hist[k * 8192 + c];
        // the input j rows back on row t's path: its run's rows, in a verify tree its ancestors, then the history
        auto back = [&](int t, int j) {
            const int e = (TON ? ROW(t).y - TBASE : t - t0) - j;
            return e >= 0 ? xn[(TON ? TANC(t, e) : t0 + e) * 8192 + c] : hv[9 + e];
        };
        for (int t = t0; t < t1; t++) {
            float s = 0;
            for (int k = 0; k < 4; k++) s += (float)w[k] * back(t, (3 - k) * 3);
            P(float, 4)[t * 8192 + c] += P(const float, 1)[t * 8192 + c] + silu(s);
            if (a.p[5] && (t < T - 1 || TON)) for (int k = 0; k < 9; k++) P(float, 5)[(t * 9 + k) * 8192 + c] = back(t, 8 - k);
        }
        if (TON) continue; // as gdn's state
        float last[9]; // the history after the run's last row
        for (int k = 0; k < 9; k++) last[k] = back(t1 - 1, 8 - k);
        for (int k = 0; k < 9; k++) hist[k * 8192 + c] = last[k];
    }
}
#pragma METAL fp math_mode(relaxed)


// Group the n = T*8 (token, expert) entries by expert. One threadgroup of 1024 threads. Within an expert the entries'
// order varies from run to run, which changes nothing: each row's sums are its own. p0 ids, p1 position of each entry
// in expert order, p2 tile table (count, then expert, first, rows); i0 n, i1 tile rows. Experts 0..256: 256 the shared
// slice (topk's 9 routes a row), its tiles after the routed experts', as Splash's.
kernel void route(constant A &a [[buffer(0)]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int cnt[257], cur[257];
    threadgroup int off[258], toff[258];
    device const int *ids = P(const int, 0);
    const int n = a.i[0], R = a.i[1];
    if (ti < 257) atomic_store_explicit(&cnt[ti], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = ti; i < n; i += 1024) atomic_fetch_add_explicit(&cnt[ids[i]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        off[0] = toff[0] = 0;
        for (int j = 0; j < 257; j++) { int c = atomic_load_explicit(&cnt[j], memory_order_relaxed); off[j + 1] = off[j] + c; toff[j + 1] = toff[j] + (c + R - 1) / R; }
        P(int, 2)[0] = toff[257];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < 257) {
        const int e = ti, c = off[e + 1] - off[e];
        atomic_store_explicit(&cur[e], off[e], memory_order_relaxed);
        for (int j = 0; j < c; j += R) { int k = toff[e] + j / R; P(int, 2)[1 + 3 * k] = e; P(int, 2)[2 + 3 * k] = off[e] + j; P(int, 2)[3 + 3 * k] = min(R, c - j); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = ti; i < n; i += 1024) P(int, 1)[i] = atomic_fetch_add_explicit(&cur[ids[i]], 1, memory_order_relaxed);
}

// A decode step's routes grouped by expert, as Splash's moe_group_routes_phase, after topk (Splash's moe_route_select,
// a threadgroup a row): one threadgroup, thread e expert e's count (atomics), tiles of 16 rows and first place; then
// each route takes its place from its expert's cursor (atomics: the order within an expert follows no rule, as
// Splash's; a tile's rows are independent). p5 ids [T][i3] (i3 8, or 9: route 8 the shared slice, expert 256, whose
// one tile, places n .. n + T - 1, follows the routed experts'); out: p1 each route's place, p2 tiles
// (count, then expert, first place, rows), p4 each place's step row, p3 or 0 the expert passes' indirect grids (i1, i2
// column tiles); i0 n = 8 T (T at most 16). 256 threads.
kernel void rgroup(constant A &a [[buffer(0)]], ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint cnt[256], cur[256];
    threadgroup int first[256], sc[8], st[8];
    const int n = a.i[0], R = a.i[3], e = ti;
    device const int *ids = P(const int, 5);
    atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&cur[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = ti; r < n; r += 256) atomic_fetch_add_explicit(&cnt[ids[r / 8 * R + r % 8]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int c = (int)atomic_load_explicit(&cnt[e], memory_order_relaxed), nt = (c + 15) / 16;
    const int ex = simd_prefix_exclusive_sum(c), et = simd_prefix_exclusive_sum(nt), tc = simd_sum(c), tt = simd_sum(nt);
    if (ln == 0) { sc[sg] = tc; st[sg] = tt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int off = ex, toff = et, all = 0;
    for (int k = 0; k < 8; k++) { if (k < sg) { off += sc[k]; toff += st[k]; } all += st[k]; }
    first[e] = off;
    device int *tb = P(int, 2);
    for (int j = 0; j < nt; j++) { const int k = toff + j; tb[1 + 3 * k] = e; tb[2 + 3 * k] = off + 16 * j; tb[3 + 3 * k] = min(16, c - 16 * j); }
    if (R == 9 && ti == 0) { tb[1 + 3 * all] = 256; tb[2 + 3 * all] = n; tb[3 + 3 * all] = n / 8; }
    if (R == 9 && ti < n / 8) { P(int, 1)[ti * 9 + 8] = n + ti; P(int, 4)[n + ti] = ti; }
    if (R == 9) all++;
    if (ti == 0) tb[0] = all;
    if (a.p[3] && ti == 0) { device uint *g = P(uint, 3); g[0] = a.i[1]; g[1] = all; g[2] = 1; g[3] = a.i[2]; g[4] = all; g[5] = 1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = ti; r < n; r += 256) {
        const int slot = r / 8 * R + r % 8, x = ids[slot];
        const int pl = first[x] + (int)atomic_fetch_add_explicit(&cur[x], 1u, memory_order_relaxed);
        P(int, 1)[slot] = pl; P(int, 4)[pl] = r / 8;
    }
}

// Copy row i / i0 of X to row pos[i] of Y (2048 floats; i0 the routes a row, 8 or 9). Grid n, 256 threads. p0 X, p1 positions, p2 Y.
kernel void gather(constant A &a [[buffer(0)]], uint i [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const float4 *x = (device const float4 *)(P(const float, 0) + (i / a.i[0]) * 2048);
    if (a.i[1]) { // in half precision, for the fused expert tiles
        device half4 *y = (device half4 *)(P(half, 2) + (long)P(const int, 1)[i] * 2048);
        for (int c = ti; c < 512; c += 256) y[c] = half4(x[c]);
        return;
    }
    device float4 *y = (device float4 *)(P(float, 2) + (long)P(const int, 1)[i] * 2048);
    for (int c = ti; c < 512; c += 256) y[c] = x[c];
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
// A verify tree's kept rows into consecutive cells of every attention layer's K and V: moves (from cell, to cell) in
// order, each thread one 16-byte piece of a cell, so a move reads its cell before a later move rewrites it.
// p0 K, p1 V (the session's, layer 0), p2 moves int2 [i0]; i1 cell bytes, i2 cells a layer. Grid (pieces / 64, layers * 2), 64.
kernel void kvmove(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int e = tg.x * 64 + ti, l = tg.y >> 1;
    if (e >= a.i[1] / 16) return;
    device uint4 *c = (device uint4 *)(P(uchar, tg.y & 1) + (long)l * a.i[2] * a.i[1]);
    device const int2 *mv = P(const int2, 2);
    const int nm = a.p[3] ? P(const int, 3)[0] : a.i[0]; // p3: the count, from the GPU
    for (int m = 0; m < nm; m++) c[(long)mv[m].y * (a.i[1] / 16) + e] = c[(long)mv[m].x * (a.i[1] / 16) + e];
}

// Roll the recurrent states back to the one kept after row i0. Grid (536, layers + 1), 256 threads.
// p0 per-row states [layers][16][SNAP], p1 states [layers][32 * 16384], p2 conv [layers][3 * 8192], p3 PLE per-row histories, p4 PLE history; i1 layers.
kernel void restore(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int i = tg.x * 256 + ti, r = a.p[5] ? P(const int, 5)[0] : a.i[0]; // p5: the row, from the GPU (-1: none)
    if (r < 0) return;
    if (a.i[2] && (int)tg.y != a.i[1]) return; // i2: the PLE history alone (a tree's states fold: gdnfold)
    if ((int)tg.y == a.i[1]) { // PLE history
        if (i < 9 * 2048) ((device float4 *)P(float, 4))[i] = ((device const float4 *)(P(const float, 3) + r * 9 * 8192))[i];
        return;
    }
    device const float4 *s = (device const float4 *)(P(const float, 0) + ((long)tg.y * 16 + r) * (32 * 16384 + 3 * 12288));
    if (i < 131072) ((device float4 *)(P(float, 1) + (long)tg.y * 32 * 16384))[i] = s[i];
    else if (i < 131072 + 9216) ((device float4 *)(P(float, 2) + (long)tg.y * 3 * 12288))[i - 131072] = s[i];
}
#pragma METAL fp math_mode(safe)

// ---------------------------------------------------------------- QSA sparse attention
// QSA indexer keys: each row's raw key joins its block of 4; a completed block gets its pooled key (mean, RMS norm,
// rotary at the block's first position). One threadgroup of 128, rows in order.
// p0 raw keys [T][128], p1 ring [4][128], p2 pooled keys [ctx / 4][128], p3 norm, p4 the key row of each row or 0
// (a verify tree's kept rows, pooled after it); i0 T; f0 eps, f1 base.
// Grid layers (a threadgroup an attention layer, as Splash's block_indexer_commit after a verify): layer l's raw keys,
// ring and pool i1 floats, 512 floats and i2 floats past layer 0's, its norm the l-th address of p6 (else p3).
kernel void ixkey(constant A &a [[buffer(0)]], uint l [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    const int T = a.p[5] ? P(const int, 5)[0] : a.i[0]; // p5: the row count, from the GPU
    device const float *keys = P(const float, 0) + (long)l * a.i[1];
    device const float *nw = a.p[6] ? (device const float *)P(const ulong, 6)[l] : P(const float, 3);
    for (int t = 0; t < T; t++) {
        const int p = ROW(t).y;
        device float *ring = SES(a.p[1], float, t) + l * 512;
        ring[(p & 3) * 128 + d] = keys[(a.p[4] ? P(const int, 4)[t] : t) * 128 + d];
        if ((p & 3) != 3) continue;
        float m = (ring[d] + ring[128 + d] + ring[256 + d] + ring[384 + d]) * 0.25f;
        buf[d] = m * rsqrt(tg_sum(m * m, red, sg, ln, 4) / 128 + a.f[0]) * nw[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        SES(a.p[2], float, t)[(long)l * a.i[2] + (long)(p >> 2) * 128 + d] = rot(buf, d, p - 3, a.f[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// The same for a prompt (one session, consecutive positions), every row at once: a threadgroup per row, which pools its
// block when the row completes one, reading the block's earlier rows from this chunk's keys or, before the chunk, from
// the ring; ixring then keeps the chunk's last 4 raw keys in the ring. Grid T, 128 threads.
kernel void ixkeyp(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    const int p = ROW(t).y;
    if ((p & 3) != 3) return;
    device const float *ring = SES(a.p[1], const float, t), *x = P(const float, 0);
    float m = 0;
    for (int k = 0; k < 4; k++) m += (int)t - k >= 0 ? x[(t - k) * 128 + d] : ring[((p - k) & 3) * 128 + d];
    m *= 0.25f;
    buf[d] = m * rsqrt(tg_sum(m * m, red, sg, ln, 4) / 128 + a.f[0]) * P(const float, 3)[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SES(a.p[2], float, t)[(long)(p >> 2) * 128 + d] = rot(buf, d, p - 3, a.f[1]);
}
kernel void ixring(constant A &a [[buffer(0)]], ushort d [[thread_index_in_threadgroup]]) {
    for (int t = max(0, a.i[0] - 4); t < a.i[0]; t++) SES(a.p[1], float, t)[(ROW(t).y & 3) * 128 + d] = P(const float, 0)[t * 128 + d];
}
#pragma METAL fp math_mode(relaxed)


// QSA query heads: RMS norm and rotary at the row's position, in place. Grid (T, 4 heads), 128 threads.
// p0 queries [T][4][128], p1 norm; f0 eps, f1 base.
kernel void ixq(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    device float *q = P(float, 0) + (tg.x * 4 + tg.y) * 128;
    float x = q[d];
    buf[d] = x * rsqrt(tg_sum(x * x, red, sg, ln, 4) / 128 + a.f[0]) * P(const float, 1)[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q[d] = rot(buf, d, ROW(tg.x).y, a.f[1]);
}

// QSA block scores of rows i0 + y: sum over the 4 heads of relu(q . pooled key) / sqrt(128), for the complete blocks
// before the row's own. Grid (blocks / 64, rows), 256 threads, 4 lanes per block.
// p0 queries [T][4][128], p1 pooled keys, p2 scores [64][i1]; i0 first row, i1 blocks.
kernel void ixscore(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int t = a.i[0] + tg.y, b = tg.x * 64 + ti / 4, l = ti & 3, g = ROW(t).y >> 2;
    float h[4] = {0, 0, 0, 0};
    if (b < g) {
        device const float4 *k = (device const float4 *)(SES(a.p[1], const float, t) + (long)b * 128 + l * 32);
        device const float4 *q = (device const float4 *)(P(const float, 0) + t * 512 + l * 32);
        for (int i = 0; i < 8; i++) { float4 kv = k[i]; for (int j = 0; j < 4; j++) h[j] += dot(q[j * 32 + i], kv); }
    }
    float s = 0;
    for (int j = 0; j < 4; j++) { float v = h[j]; v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); s += max(v, 0.f); }
    // a verify tree's own blocks have no pooled key yet (lisa_decode pools its kept rows after it): always chosen
    if (TON && b < g && 4 * b + 3 >= TBASE) s = 1e30f;
    if (l == 0 && b < a.i[1]) P(float, 2)[(long)tg.y * a.i[1] + b] = b < g ? s * 0.08838834764831845f : 0.f;
}

// The same for a prompt's rows, as Splash's block_indexer_score (Apache-2.0): a tile of 8 rows by 32 blocks, the rows'
// 4 query heads and the blocks' pooled keys in bf16 in threadgroup memory, every head's dot products one matmul
// (32 x 32 x 128), a score summing its heads' relu. Grid (blocks / 32, rows / 8), 256 threads. As ixscore, i2 rows.
struct IxTile { bfloat q[32 * 128]; union { bfloat k[32 * 128]; float prod[32 * 32]; }; };
kernel void ixscore8(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup IxTile x;
    const int r0 = tg.y * 8, b0 = tg.x * 32, n = a.i[2], nb = a.i[1], t0 = a.i[0] + r0, rows = min(8, n - r0);
    const int gl = ROW(t0 + rows - 1).y >> 2; // the tile's last row's complete blocks bound the others'
    if (b0 >= nb) return;
    if (b0 >= gl) { // no row of the tile completes one of these blocks
        for (int i = ti; i < rows * 32; i += 256) if (b0 + i % 32 < nb) P(float, 2)[(long)(r0 + i / 32) * nb + b0 + i % 32] = 0.f;
        return;
    }
    device const float4 *qs = (device const float4 *)(P(const float, 0) + (long)t0 * 512);
    for (int c = ti; c < 32 * 32; c += 256) { // 8 rows x 4 heads x 128, 4 values a chunk
        const float4 v = c / 128 < rows ? qs[c] : float4(0);
        ((threadgroup vec<bfloat, 4> *)x.q)[c] = vec<bfloat, 4>(v);
    }
    device const float4 *ks = (device const float4 *)(SES(a.p[1], const float, t0) + (long)b0 * 128);
    for (int c = ti; c < 32 * 32; c += 256) {
        const float4 v = b0 + c / 32 < gl ? ks[c] : float4(0);
        ((threadgroup vec<bfloat, 4> *)x.k)[c] = vec<bfloat, 4>(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto qt = tensor(x.q, dextents<int, 2>(128, 32), array<int, 2>({1, 128}));
    auto kt = tensor(x.k, dextents<int, 2>(128, 32), array<int, 2>({1, 128}));
    auto pt = tensor(x.prod, dextents<int, 2>(32, 32), array<int, 2>({1, 32}));
    tensor_ops::matmul2d<tensor_ops::matmul2d_descriptor(32, 32, 128, false, true, false,
        tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mm;
    auto dots = mm.get_destination_cooperative_tensor<decltype(qt), decltype(kt), float>();
    mm.run(qt, kt, dots);
    threadgroup_barrier(mem_flags::mem_threadgroup); // the products replace the keys
    dots.store(pt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int r = ti / 32, b = ti % 32;
    if (r >= rows || b0 + b >= nb) return;
    const int g = ROW(t0 + r).y >> 2;
    float sc = 0;
    for (int h = 0; h < 4; h++) sc += max(x.prod[(r * 4 + h) * 32 + b], 0.f);
    P(float, 2)[(long)(r0 + r) * nb + b0 + b] = b0 + b < g ? sc * 0.08838834764831845f : 0.f;
}

// QSA selection of row i0 + t: the cells of its 512 best earlier blocks, then its own block up to itself; count 0
// (attend to everything) while it has at most 512 earlier blocks. Grid rows, 1024 threads.
// p0 scores [64][i1] (non-negative, so ordered as integers), p1 selections [T][2053] (count, then cells); i0 first row, i1 blocks.
kernel void ixtop(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    // Splash's block_indexer_select (Apache-2.0): 11 bits a pass from bit 30, the pass's bin found by a prefix sum of
    // every thread's run of 2 bins, the first pass's bin kept as candidates when it holds at most 4096 scores
    threadgroup atomic_uint hist[2048], cnt;
    threadgroup uint cand[4096], sc32[32], thr[3];
    const int row = a.i[0] + t, pos = ROW(row).y, g = pos >> 2;
    device int *sel = P(int, 1) + (long)row * 2053;
    if (g <= 512) { if (ti == 0) sel[0] = 0; return; }
    device const uint *sc = P(const uint, 0) + (long)t * a.i[1];
    uint prefix = 0, pmask = 0, k = 512; bool gathered = false, all = false;
    for (int high = 30; high >= 0 && !all; high -= 11) {
        const uint width = min(11u, uint(high) + 1), shift = uint(high) + 1 - width, bins = 1u << width;
        for (uint i = ti; i < 2048; i += 1024) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gathered) {
            const uint n = atomic_load_explicit(&cnt, memory_order_relaxed);
            for (uint i = ti; i < n; i += 1024) { uint v = cand[i]; if ((v & pmask) == prefix) atomic_fetch_add_explicit(&hist[(v >> shift) & (bins - 1)], 1, memory_order_relaxed); }
        } else
            for (int b = ti; b < g; b += 1024) { uint v = sc[b]; if ((v & pmask) == prefix) atomic_fetch_add_explicit(&hist[(v >> shift) & (bins - 1)], 1, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint run[2], local = 0; // thread ti: bins 2ti, 2ti+1 below the top
        for (int j = 0; j < 2; j++) { const uint below = ti * 2 + j; run[j] = below < bins ? atomic_load_explicit(&hist[bins - 1 - below], memory_order_relaxed) : 0; local += run[j]; }
        const uint inc = simd_prefix_inclusive_sum(local);
        if (ln == 31) sc32[sg] = inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint above = inc - local;
        for (int w = 0; w < (int)sg; w++) above += sc32[w];
        if (above < k && above + local >= k)
            for (int j = 0; j < 2; j++) {
                if (above + run[j] >= k) { thr[0] = bins - 1 - (ti * 2 + j); thr[1] = k - above; thr[2] = run[j] == k - above; break; }
                above += run[j];
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= thr[0] << shift; pmask |= (bins - 1) << shift; k = thr[1]; all = thr[2];
        if (high == 30 && !all && atomic_load_explicit(&hist[thr[0]], memory_order_relaxed) <= 4096) {
            if (ti == 0) atomic_store_explicit(&cnt, 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int b = ti; b < g; b += 1024) { uint v = sc[b]; if ((v & pmask) == prefix) cand[atomic_fetch_add_explicit(&cnt, 1, memory_order_relaxed)] = v; }
            gathered = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the blocks above the threshold and its first k ties, in block order (the attention sums the same order every
    // run): each simdgroup a run of 32-block words, counted first so that it knows the taken blocks before its run
    const int words = (g + 31) / 32, per = (words + 31) / 32, w0 = min((int)sg * per, words), w1 = min(w0 + per, words);
    uint gt = 0, eq = 0;
    for (int w = w0; w < w1; w++) {
        const int b = w * 32 + ln; const uint v = b < g ? sc[b] & pmask : 0;
        gt += b < g && v > prefix; eq += b < g && v == prefix;
    }
    gt = simd_sum(gt); eq = simd_sum(eq);
    threadgroup uint gts[32], eqs[32];
    if (ln == 0) { gts[sg] = gt; eqs[sg] = eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gtb = 0, eqb = 0;
    for (int w = 0; w < (int)sg; w++) { gtb += gts[w]; eqb += eqs[w]; }
    for (int w = w0; w < w1; w++) {
        const int b = w * 32 + ln; const uint v = b < g ? sc[b] & pmask : 0;
        const bool isg = b < g && v > prefix, ise = b < g && v == prefix;
        const uint mg = uint(static_cast<simd_vote::vote_t>(simd_ballot(isg))), me = uint(static_cast<simd_vote::vote_t>(simd_ballot(ise)));
        const uint below = (1u << ln) - 1u, e = eqb + popcount(me & below);
        if (isg || (ise && (all || e < k))) {
            const uint i = gtb + popcount(mg & below) + (all ? e : min(e, k));
            for (int c = 0; c < 4; c++) sel[1 + 4 * i + c] = 4 * b + c;
        }
        gtb += popcount(mg); eqb += popcount(me);
    }
    if (ti <= pos - 4 * g) sel[1 + 2048 + ti] = 4 * g + ti;
    if (ti == 0) sel[0] = 2048 + pos - 4 * g + 1;
}
