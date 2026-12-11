// lisa-core: DFlash2 draft kernels (a block-diffusion drafter of 5 layers over the target's hidden rows, such as
// incoai/Qwen4-35B-A3B-DFlash2), after Splash's draft.metal and sampling.metal (see NOTICE). The draft runs on a block
// of 8 rows, the anchor (the session's pending pick) and 7 mask rows, at the positions the target verifies them at.
#pragma METAL fp math_mode(relaxed)

// A session's draft ring: for each layer and key head, the keys and values (F16) of the last 2048 context positions,
// position p in slot p % 2048.
enum { DF_RING = 2048, DF_HD = 128, DF_MASK = 248077 };
inline long df_cell(int layer, int head, int pos) { return (((long)layer * 2 + head) * DF_RING + (pos & (DF_RING - 1))) * DF_HD; }

// Rotation of a 128-value head by position pos, the two halves paired (neox).
inline float df_rot(threadgroup float *b, int d, int pos, float base) {
    const int i = d & 63;
    float th = (float)pos * precise::pow(base, -(float)i / 64.f), c = precise::cos(th), s = precise::sin(th);
    return d < 64 ? b[d] * c - b[d + 64] * s : b[d - 64] * s + b[d] * c;
}

// The target's hidden rows the draft reads: rows of p0 (2048 values) into column block i0 of p1 [T][5 * 2048].
// Grid T, 256 threads.
kernel void dcap(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const float4 *x = (device const float4 *)(P(const float, 0) + (long)t * 2048);
    device float4 *y = (device float4 *)(P(float, 1) + (long)t * 10240 + a.i[0] * 2048);
    for (int c = ti; c < 512; c += 256) y[c] = x[c];
}

// The block's input rows: row 0 the anchor's embedding (the token at ROW(0)), rows 1 to 7 the mask token's.
// p0 token table (type TY, i1 bytes a row), p1 tokens, p2 out [8][2048]. Grid 8, 64 threads.
kernel void dembed(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]]) {
    const int tok = t ? DF_MASK : SES(a.p[1], const int, 0)[ROW(0).y];
    float w[32];
    deq32(P(const uchar, 0) + (long)tok * a.i[1], c, w);
    device float *r = P(float, 2) + t * 2048 + c * 32;
    for (int i = 0; i < 32; i++) r[i] = w[i];
}

// A stage of a two-tap dynamic convolution over the block rows (Splash draft_conv): channel c of row r weighs row r and
// row r - 1 each by its base weight plus the dynamic weight of its group of 16 channels; stage i0 1 (after the
// attention or the MLP) adds the residual. p0 x [8][2048], p1 dynamic weights [8][stage][tap][128], p2 base kernel
// (bf16 [stage][tap][2048]), p3 residual, p4 out, p5 out in half too, or 0. One thread a value.
kernel void dconv(constant A &a [[buffer(0)]], uint e [[thread_position_in_grid]]) {
    const int r = e >> 11, c = e & 2047, g = c >> 4, k = a.i[0] * 2;
    device const float *x = P(const float, 0), *dy = P(const float, 1) + r * 512;
    device const bfloat *b = P(const bfloat, 2);
    float v = x[e] * ((float)b[k * 2048 + c] + dy[k * 128 + g]);
    if (r) v += x[e - 2048] * ((float)b[(k + 1) * 2048 + c] + dy[(k + 1) * 128 + g]);
    if (k) v += P(const float, 3)[e];
    P(float, 4)[e] = v;
    if (a.p[5]) P(half, 5)[e] = half(v);
}

// The block rows' queries (16 heads, p0 [8][2048]) and keys (2 heads, p1 [8][256]) in place: each head RMS-normed by
// p3 (queries) or p4 (keys) (bf16 [128]) and rotated at its row's position (base f1). Grid (8, 18), 128 threads.
kernel void dqk(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    const int t = tg.x, h = tg.y;
    device float *x = h < 16 ? P(float, 0) + t * 2048 + h * 128 : P(float, 1) + t * 256 + (h - 16) * 128;
    const float v = x[d];
    buf[d] = v * rsqrt(tg_sum(v * v, red, sg, ln, 4) / 128 + a.f[0]) * (float)P(const bfloat, h < 16 ? 3 : 4)[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    x[d] = df_rot(buf, d, ROW(t).y, a.f[1]);
}

// Context rows i1 .. into their sessions' rings, layer i0: each key head RMS-normed by p2 (bf16 [128]) and rotated at
// its row's position (base f1), the values as they are. p0 keys [T][256], p1 values [T][256], p3 ring keys, p4 ring
// values (session 0's). Grid (T, 2), 128 threads; row t is row table row t + i1.
kernel void dkv(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    const int t = tg.x, h = tg.y, r = t + a.i[1], pos = ROW(r).y;
    if (a.p[5] && r >= P(const int, 5)[0]) return; // p5: the rows kept, from the GPU (the others are not context)
    const float v = P(const float, 0)[t * 256 + h * 128 + d];
    buf[d] = v * rsqrt(tg_sum(v * v, red, sg, ln, 4) / 128 + a.f[0]) * (float)P(const bfloat, 2)[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long cell = df_cell(a.i[0], h, pos) + d;
    SES(a.p[3], half, r)[cell] = half(df_rot(buf, d, pos, a.f[1]));
    SES(a.p[4], half, r)[cell] = half(P(const float, 1)[t * 256 + h * 128 + d]);
}

// Draft attention of block row t, query head h (key head h / 8): the ring's context positions before the block (the
// last 2048) and the block rows up to its own. p0 queries [8][2048], p1 block keys, p2 block values [8][256], p3 ring
// keys, p4 ring values (session 0's), p5 out [8][2048], p6 out in half too; i0 layer. Grid (8, 16), 256 threads.
kernel void dattn(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float ms[8], ls[8], acc[8][128];
    const int t = tg.x, h = tg.y, kh = h >> 3, p0 = ROW(0).y, lo = max(0, p0 - DF_RING), nc = p0 - lo, n = nc + t + 1;
    device const half *RK = SES(a.p[3], const half, 0), *RV = SES(a.p[4], const half, 0);
    const float4 q = ((device const float4 *)(P(const float, 0) + t * 2048 + h * 128))[ln] * 0.08838834764831845f;
    float4 o = 0;
    float m = -INFINITY, l = 0;
    for (int i = sg; i < n; i += 8) {
        float4 k, v;
        if (i < nc) {
            const long c = df_cell(a.i[0], kh, lo + i);
            k = float4(((device const half4 *)(RK + c))[ln]); v = float4(((device const half4 *)(RV + c))[ln]);
        } else {
            const int r = i - nc;
            k = ((device const float4 *)(P(const float, 1) + r * 256 + kh * 128))[ln];
            v = ((device const float4 *)(P(const float, 2) + r * 256 + kh * 128))[ln];
        }
        const float s = simd_sum(dot(q, k)), mn = max(m, s), c = exp(m - mn), e = exp(s - mn);
        l = l * c + e; o = o * c + e * v; m = mn;
    }
    if (ln == 0) { ms[sg] = m; ls[sg] = l; }
    for (int i = 0; i < 4; i++) acc[sg][ln * 4 + i] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti >= 128) return;
    float M = -INFINITY, L = 0, y = 0;
    for (int i = 0; i < 8; i++) M = max(M, ms[i]);
    for (int i = 0; i < 8; i++) if (ms[i] > -INFINITY) { const float c = exp(ms[i] - M); L += ls[i] * c; y += acc[i][ti] * c; }
    P(float, 5)[t * 2048 + h * 128 + ti] = y / L;
    if (a.p[6]) P(half, 6)[t * 2048 + h * 128 + ti] = half(y / L);
}

// Each draft row's 16 most likely tokens over the first i0 columns of its logits row (p0, rows i1 apart), best first
// (equal logits: the lower column first), sharded as Splash's draft_select_top16_sharded: threadgroup (t, z) takes
// shard z of DT_SH of row t's columns and stores its 16 best (logit, column) and its (max, sum of exp(x - max)) to p4.
// dtop16r merges a row's shards: p1 tokens, p2 logits [rows][16]; p3 the row's log-sum-exp [rows]. Column c is token
// c below i2, else c + i3. Grid (rows, DT_SH), 256 threads.
constant constexpr int DT_SH = 32;
kernel void dtop16(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float lv[8][16], rm[8], rs[8]; threadgroup int li[8][16];
    const int t = tg.x, z = tg.y, n = a.i[0], per = (n + DT_SH - 1) / DT_SH, c0 = z * per, c1 = min(n, c0 + per);
    device const float *lg = P(const float, 0) + (long)t * a.i[1];
    // the simdgroup's 16 best so far, sorted: lane l < 16 the l-th (equal logits: the lower column first, which the
    // columns' increasing order gives); each lane's running max and sum of exp(x - max)
    float val = -INFINITY, m = -INFINITY, sum = 0; int idx = INT_MAX;
    for (int b = c0 + sg * 32; b < c1; b += 256) {
        const int i = b + ln;
        const float x = i < c1 ? lg[i] : -INFINITY;
        if (x > m) { sum = sum * exp(m - x) + 1; m = x; } else if (x > -INFINITY) sum += exp(x - m);
        bool cand = x > simd_shuffle(val, 15);
        while (simd_any(cand)) {
            const float bm = simd_max(cand ? x : -INFINITY);
            const int bi = simd_min(cand && x == bm ? i : INT_MAX);
            const int p = popcount(uint(ulong(simd_ballot(ln < 16 && (val > bm || (val == bm && idx < bi))))));
            const float nv = simd_shuffle_up(val, 1); const int ni = simd_shuffle_up(idx, 1);
            if (ln < 16 && ln > p) { val = nv; idx = ni; }
            if (ln == p) { val = bm; idx = bi; }
            cand = cand && i != bi && x > simd_shuffle(val, 15);
        }
    }
    const float M = simd_max(m), sm = simd_sum(m > -INFINITY ? sum * exp(m - M) : 0.f);
    if (ln < 16) { lv[sg][ln] = val; li[sg][ln] = idx; }
    if (ln == 0) { rm[sg] = M; rs[sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    device float *o = P(float, 4) + ((long)t * DT_SH + z) * 34;
    int hd = 0;
    for (int r = 0; r < 16; r++) { // lane l < 8 the head of simdgroup l's list
        const float b = ln < 8 && hd < 16 ? lv[ln][hd] : -INFINITY; const int bid = ln < 8 && hd < 16 ? li[ln][hd] : INT_MAX;
        const float bm = simd_max(b); const int bi = simd_min(b == bm ? bid : INT_MAX);
        if (ln == 0) { o[2 + 2 * r] = bm; o[3 + 2 * r] = as_type<float>(bi); }
        if (ln < 8 && hd < 16 && bid == bi && b == bm) hd++;
    }
    const float gm = simd_max(ln < 8 ? rm[ln] : -INFINITY), gs = simd_sum(ln < 8 && rm[ln] > -INFINITY ? rs[ln] * exp(rm[ln] - gm) : 0.f);
    if (ln == 0) { o[0] = gm; o[1] = gs; }
}
// Grid rows, 32 threads: lane l holds shard l's list.
kernel void dtop16r(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ln [[thread_index_in_simdgroup]]) {
    device const float *o = P(const float, 4) + ((long)t * DT_SH + ln) * 34;
    const float sm = o[0], M = simd_max(sm), s = simd_sum(sm > -INFINITY ? o[1] * exp(sm - M) : 0.f);
    int hd = 0;
    for (int r = 0; r < 16; r++) {
        const float b = hd < 16 ? o[2 + 2 * hd] : -INFINITY;
        const int bid = hd < 16 ? as_type<int>(o[3 + 2 * hd]) : INT_MAX;
        const float m = simd_max(b); const int mi = simd_min(b == m ? bid : INT_MAX);
        if (ln == 0) { P(int, 1)[t * 16 + r] = mi < a.i[2] ? mi : mi + a.i[3]; P(float, 2)[t * 16 + r] = m; }
        if (hd < 16 && bid == mi && b == m) hd++;
    }
    if (ln == 0) P(float, 3)[t] = M + log(s);
}

// The draft's greedy chain (Splash's draft selector, one child a row): from the anchor, each of the 7 positions takes
// its candidate of the highest logit plus edge, the edge from the token before being the selector's product of that
// token's predecessor code, the position's selector row and the candidate's successor code. p0 candidates, p1 their
// logits [7][16], p2 selector rows [7][256], p3 predecessor codes, p4 successor codes (bf16 [vocabulary][256]), p5
// tokens: the chain into the positions after ROW(0); p6 log-sum-exp of each position's logits, p7 each proposal's
// draft probability (its logit's softmax over the vocabulary). One threadgroup of 256.
kernel void dchain(constant A &a [[buffer(0)]], ushort ti [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float sc[16]; threadgroup int prev;
    device int *tk = SES(a.p[5], int, 0);
    const int p0 = ROW(0).y;
    if (ti == 0) prev = tk[p0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = 0; p < 7; p++) {
        device const bfloat *pc = P(const bfloat, 3) + (long)prev * 256;
        device const float *hs = P(const float, 2) + p * 256;
        for (int j = sg; j < 16; j += 8) {
            device const bfloat *cc = P(const bfloat, 4) + (long)P(const int, 0)[p * 16 + j] * 256;
            float s = 0;
            for (int d = ln; d < 256; d += 32) s += (float)pc[d] * hs[d] * (float)cc[d];
            s = simd_sum(s);
            if (ln == 0) sc[j] = P(const float, 1)[p * 16 + j] + s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ti == 0) {
            int b = 0;
            for (int j = 1; j < 16; j++) if (sc[j] > sc[b]) b = j;
            prev = P(const int, 0)[p * 16 + b];
            tk[p0 + 1 + p] = prev;
            P(float, 7)[p] = exp(P(const float, 1)[p * 16 + b] - P(const float, 6)[p]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The draft tree's scores (Splash's draft_select_tree reads the same): of each position's 16 candidates after each
// candidate of the position before (after the anchor at the first), the candidate's logit plus the edge from that
// parent (as dchain's). p0 candidates, p1 their logits [7][16], p2 selector rows [7][256], p3 predecessor codes, p4
// successor codes, p5 tokens (the anchor at ROW(0)), p6 out [7][16 parents][16]. Grid (16, 7), 256 threads.
kernel void dedge(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    const int j = tg.x, p = tg.y;
    if (p == 0 && j > 0) return;
    const int par = p == 0 ? SES(a.p[5], const int, 0)[ROW(0).y] : P(const int, 0)[(p - 1) * 16 + j];
    device const bfloat *pc = P(const bfloat, 3) + (long)par * 256;
    device const float *hs = P(const float, 2) + p * 256;
    for (int c = sg; c < 16; c += 8) {
        device const bfloat *cc = P(const bfloat, 4) + (long)P(const int, 0)[p * 16 + c] * 256;
        float e = 0;
        for (int d = ln; d < 256; d += 32) e += (float)pc[d] * hs[d] * (float)cc[d];
        e = simd_sum(e);
        if (ln == 0) P(float, 6)[(p * 16 + j) * 16 + c] = P(const float, 1)[p * 16 + c] + e;
    }
}

// The verify tree of a cycle (Splash's draft_select_tree, on the GPU as Splash runs it): from the anchor tokens[p],
// p the pending pick's position (p7: dwalk's outcome, DW_LEN, which the host sets before a session's first cycle),
// best first by a row's estimate, the product of its path's steps (a candidate's dedge score softmaxed over the 16
// after its parent, times the 16's share of the draft's distribution), never through a turn end (i3, i4), i0 rows
// (the gains: of every size to 16). Beside the draft's candidates, a prompt-lookup chain (Splash's LookupIndex): the
// tokens that followed the latest earlier occurrence of the last three tokens, each step estimated by the match's
// length; a chain token that is a draft candidate of its parent joins that row (the larger estimate). Chain rows may
// run past the draft's 7 positions, to depth 15. Rows in preorder, children likeliest first. Writes the verify's row
// table (p5: its rows; the tree header before them), the rows' tokens into tokens[p + r] (p4, session i2's), and the
// tree (p6, see DT_*). p0 candidates, p1 their logits [7][16], p2 each position's log-sum-exp, p3 the dedge scores
// [7][16][16]. One simdgroup.
enum { DT_N = 0, DT_TOK = 1, DT_PAR = 17, DT_DEP = 33, DT_BASE = 50, DT_GAIN = 64 }; // ints, gain floats [17] (tokens expected)
constant constexpr int LK_BACK = 16384; // how far back the lookup searches
kernel void dtree(constant A &a [[buffer(0)]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup int dep[16], ci[16], par[16], used[16], row[16], order[16], ntok[16], lk[16], cnode[16], lkn, nk;
    threadgroup float Pp[16], q[16][16], mass[7], lkr;
    device const int *cand = P(const int, 0);
    device const float *lg = P(const float, 1), *lse = P(const float, 2), *edge = P(const float, 3);
    device int *tk = P(int, 4), *tr = P(int, 6);
    device float *gain = (device float *)(tr + DT_GAIN);
    const int N = a.i[0], base = P(const int, 7)[0], c = ln & 15;
    auto eog = [&](int t) { return t == a.i[3] || t == a.i[4]; };
    if (ln < 7) { float m = 0; for (int i = 0; i < 16; i++) m += exp(lg[ln * 16 + i] - lse[ln]); mass[ln] = m; }
    // the lookup: the latest j < p whose tokens j - 2 .. j are the last three, lanes 32 positions at a time
    int at = -1;
    if (base >= 3 && !a.i[5]) { // i5: no lookup
        const int t0 = tk[base], t1 = tk[base - 1], t2 = tk[base - 2];
        for (int j0 = base - 1; j0 >= 2 && j0 > base - LK_BACK; j0 -= 32) {
            const int j = j0 - ln;
            at = simd_max(j >= 2 && tk[j] == t0 && tk[j - 1] == t1 && tk[j - 2] == t2 ? j : -1);
            if (at >= 0) break;
        }
    }
    if (ln == 0) {
        int m = 0, n = 0;
        if (at >= 0) {
            while (m < 32 && at - m >= 0 && tk[at - m] == tk[base - m]) m++; // the match's length
            for (; n < 15 && at + 1 + n <= base && !eog(tk[at + 1 + n]); n++) lk[n] = tk[at + 1 + n];
        }
        lkn = n; nk = 0;
        lkr = min(0.9f, 0.06f * float(m - 3) + 0.15f); // a step's estimate by the match's length (3: 0.15, 16 or more: 0.9)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // node i's children estimates, lane c the child c
    auto kids = [&](int i) {
        const float e = edge[(dep[i] * 16 + ci[i]) * 16 + c], m = simd_max(ln < 16 ? e : -INFINITY);
        const float z = simd_sum(ln < 16 ? exp(e - m) : 0.f);
        if (ln < 16) q[i][c] = exp(e - m) / z * mass[dep[i]];
    };
    if (ln == 0) { dep[0] = 0; ci[0] = 0; par[0] = -1; Pp[0] = 1; gain[1] = 1; ntok[0] = tk[base]; }
    if (ln < 16) used[ln] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kids(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n = 1;
    for (; n < 16; n++) { // grown to 16 for the gains; the first N chosen are the tree (a tree too: parents first)
        const int k = nk, pc = k < lkn ? (k ? cnode[k - 1] : 0) : -1, want = pc >= 0 ? lk[k] : -1; // the chain's next
        const bool drafted = pc >= 0 && ci[pc] >= 0 && dep[pc] < 7; // its parent has draft candidates to join
        float bp = 0; int bi = -1;
        if (ln < 16) for (int i = 0; i < n; i++) {
            if (ci[i] < 0 || dep[i] >= 7 || (used[i] >> c & 1)) continue;
            const int t = cand[dep[i] * 16 + c];
            if (eog(t)) continue;
            const float v = Pp[i] * (i == pc && t == want ? max(q[i][c], lkr) : q[i][c]);
            if (v > bp) bp = v, bi = i;
        }
        const bool joins = simd_max(ln < 16 && drafted && cand[dep[pc] * 16 + c] == want && !(used[pc] >> c & 1) ? 1 : 0) > 0;
        if (ln == 16 && pc >= 0 && !joins) { bp = Pp[pc] * lkr; bi = pc; } // the chain's row of its own
        const float m = simd_max(bp);
        if (!(m > 0)) break;
        const int w = simd_min(bp == m && bi >= 0 ? ln : 99); // the lowest lane of the best
        if (ln == w) {
            const int t = ln == 16 ? want : cand[dep[bi] * 16 + c];
            if (ln < 16) used[bi] |= 1 << c;
            dep[n] = dep[bi] + 1; ci[n] = ln == 16 ? -1 : c; par[n] = bi; Pp[n] = min(bp, 1.f); ntok[n] = t;
            if (bi == pc && t == want) { cnode[k] = n; nk = k + 1; }
            gain[n + 1] = gain[n] + bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ci[n] >= 0 && dep[n] < 7) kids(n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ln) return;
    for (int i = n + 1; i <= 16; i++) gain[i] = gain[n];
    n = min(n, N);
    // preorder, children by estimate
    int stack[16], sp = 0, no = 0;
    stack[sp++] = 0;
    while (sp) {
        const int i = stack[--sp];
        row[i] = no; order[no++] = i;
        int ch[16], nc = 0;
        for (int j = 1; j < n; j++) if (par[j] == i) ch[nc++] = j;
        for (int x = 1; x < nc; x++) for (int y = x; y > 0 && Pp[ch[y]] > Pp[ch[y - 1]]; y--) { const int t = ch[y]; ch[y] = ch[y - 1]; ch[y - 1] = t; }
        for (int x = nc - 1; x >= 0; x--) stack[sp++] = ch[x];
    }
    device int *rt = P(int, 5), *hd = rt - 128;
    device uchar *anc = (device uchar *)(hd + 4);
    hd[0] = 1; hd[1] = base;
    tr[DT_N] = n; tr[DT_BASE] = base;
    for (int r = 0; r < n; r++) {
        const int i = order[r], d = dep[i], pr = i ? row[par[i]] : -1, t = ntok[i];
        tr[DT_TOK + r] = t; tr[DT_PAR + r] = pr; tr[DT_DEP + r] = d;
        rt[2 * r] = a.i[2]; rt[2 * r + 1] = base + d;
        if (r) tk[base + r] = t;
        anc[r * 16 + d] = r;
        for (int x = pr, e = d - 1; x >= 0; x = tr[DT_PAR + x], e--) anc[r * 16 + e] = x;
    }
}

// The walk of a verified tree (p0, dtree's) down the target's picks (p1, a row's pick after it): from the anchor, into
// the child that holds the parent's pick, never past a turn end (i2, i3). Keeps the path: its tokens into tokens[p +
// d] (p2; p the tree's base) and the last row's pick after them; p3 the cycle's outcome (DW_*); p4 the moves of the
// path's K and V cells (kvmove), p5 the path's rows (padded with 0 to 16, for rowcopy and ixkey); the row tables of
// session i1 for the next block (p6: i4 rows from the new pending pick) and for the kept rows (p7: i5 rows from p).
enum { DW_KEPT = 0, DW_TOK = 1, DW_ROW = 20, DW_MOVES = 21, DW_LEN = 22 }; // DW_TOK: the kept tokens and the pick
kernel void dwalk(constant A &a [[buffer(0)]], ushort ln [[thread_index_in_simdgroup]]) {
    if (ln) return;
    device const int *tr = P(const int, 0), *vo = P(const int, 1);
    device int *tk = P(int, 2), *o = P(int, 3), *mv = P(int, 4), *id = P(int, 5);
    const int n = tr[DT_N], base = tr[DT_BASE];
    int path[16], k = 0;
    path[0] = 0;
    for (;;) {
        const int t = tr[DT_TOK + path[k]];
        if (t == a.i[2] || t == a.i[3]) break;
        int ch = -1;
        for (int r = path[k] + 1; r < n; r++) if (tr[DT_PAR + r] == path[k] && tr[DT_TOK + r] == vo[path[k]]) { ch = r; break; }
        if (ch < 0) break;
        path[++k] = ch;
    }
    int nm = 0;
    for (int d = 0; d <= k; d++) {
        o[DW_TOK + d] = tk[base + d] = tr[DT_TOK + path[d]];
        id[d] = path[d];
        if (path[d] != d) { mv[2 * nm] = base + path[d]; mv[2 * nm + 1] = base + d; nm++; }
    }
    for (int d = k + 1; d < 16; d++) id[d] = 0;
    const int pick = vo[path[k]];
    tk[base + k + 1] = pick;
    o[DW_TOK + k + 1] = pick; o[DW_KEPT] = k + 1; o[DW_MOVES] = nm; o[DW_LEN] = base + k + 1;
    o[DW_ROW] = path[k]; // the verify left the states as they were
    device int *rt = P(int, 6);
    rt[-128] = 0;
    for (int t = 0; t < a.i[4]; t++) { rt[2 * t] = a.i[1]; rt[2 * t + 1] = base + k + 1 + t; }
    device int *rk = P(int, 7);
    rk[-128] = 0;
    for (int t = 0; t < a.i[5]; t++) { rk[2 * t] = a.i[1]; rk[2 * t + 1] = base + t; }
}

