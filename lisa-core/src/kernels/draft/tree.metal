// lisa-core: the DFlash2 draft's verify tree: its candidates, the tree grown from them, the rows it takes and the walk the
// target's picks make down it, after Splash's sampling.metal (see NOTICE).
#pragma METAL fp math_mode(relaxed)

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
    // proposal t (7 a lane) reads logits row t / 7 * 8 + t % 7: the logits are those of the blocks' rows from row 1 on
    device const float *lg = P(const float, 0) + (long)(t / 7 * 8 + t % 7) * a.i[1];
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
            for (int d = ln; d < 256; d += 32) s += (float)pc[d] * bf(hs[d]) * (float)cc[d];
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
    const int j = tg.x, l = tg.y / 7, p = tg.y % 7, r0 = l * a.i[0]; // i0: a lane's rows, the first its anchor's
    if (p == 0 && j > 0) return;
    device const int *ci = P(const int, 0) + l * 7 * 16;
    const int par = p == 0 ? SES(a.p[5], const int, r0)[ROW(r0).y] : ci[(p - 1) * 16 + j];
    device const bfloat *pc = P(const bfloat, 3) + (long)par * 256;
    device const float *hs = P(const float, 2) + (r0 + p) * 256;
    for (int c = sg; c < 16; c += 8) {
        device const bfloat *cc = P(const bfloat, 4) + (long)ci[p * 16 + c] * 256;
        float e = 0;
        for (int d = ln; d < 256; d += 32) e += (float)pc[d] * bf(hs[d]) * (float)cc[d]; // the selector rows in bf16
        e = simd_sum(e);
        if (ln == 0) P(float, 6)[((l * 7 + p) * 16 + j) * 16 + c] = P(const float, 1)[(l * 7 + p) * 16 + c] + e;
    }
}

// The verify tree of a cycle: Splash's draft_select_tree as is, with greedy draws (a row's children are its predecessor's
// four likeliest candidates). The lattice: of each position's 16 candidates after each candidate of the position before
// (after the anchor at the first), the softmax over the 16 of the dedge scores (p3, [7][16][16]). A draft step of
// probability q at proposal position p is estimated by the acceptance model (VerifyBudget, p8: slope, then the 7
// intercepts), sigmoid(slope logit(q) + intercept[p]), capped by what the row's host chain child and the children
// drawn before it left of 1, and at most the one drawn before it: the children's estimates sum to at most the
// parent's. Entries (a step from a row to a token one deeper) grow the tree best first by score, the estimate of the
// path it ends (the earlier pushed among equal ones). Beside the draft, the prompt-lookup chain (LookupIndex): the
// tokens that followed the earlier occurrence of the longest suffix of the tokens (3 to 64 long, the most recent of
// that length; dlook leaves it in p9), each estimated by its depth, the match's length and its agreement with the
// draft's candidates there (LookupAcceptance's rates, p8 + 8, [6 lengths][6 depths][4 agreements]). A path already
// held gains no row, nor does a turn end (i3, i4). At most min(16, i1) rows (i1: the tokens the request still takes);
// the first i0 taken (the most likely) are the verify's, in preorder, the earlier-taken child first. Writes the verify's
// row table (p5: its rows; the tree header before them), the rows' tokens into tokens[p + r] (p4, session i2's), and the
// tree (p6, DT_*: the verify's rows, the gains of every size, and the whole tree in the order taken with each row's
// draft probability and cap, the chain and its agreements, which dwalk's labels read). p0 candidates, p7 the base.
// 128 threads build the lattice; the first simdgroup grows the tree.
enum { DT_N = 0, DT_TOK = 1, DT_PAR = 17, DT_DEP = 33, DT_BASE = 50, DT_GAIN = 64, DT_M = 96, DT_GT = 97, DT_GP = 113,
       DT_GQ = 129, DT_GC = 145, DT_LN = 161, DT_LL = 162, DT_LC = 163, DT_LA = 179, DT_GD = 195, DT_GE = 211,
       DT_CH = 256 }; // DT_CH: a verify row's children (40 words: 16 candidates, their q, 4 draws, 4 uniforms), pick's p3
constant constexpr int TR_CH = 4;                // the children a row draws (SPLASH_TREE_CHILDREN)
constant constexpr int TR_EN = 16 * (TR_CH + 1); // the most entries ever pushed
constant constexpr uint TR_CHAIN = 1u << 31;     // an entry's token is the chain's

// A sampled session's draws (Splash's tree_key and tree_gumbel): the splitmix64 finalizer; a row's key from its parent's
// and its token; the standard Gumbel of a candidate token under a row's key, from the top 23 bits of a hash of the two.
inline ulong tr_hash(ulong v) {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ul;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebul;
    return v ^ (v >> 31);
}
inline ulong tr_key(ulong parent, uint token) { return tr_hash(parent + 0x9e3779b97f4a7c15ul * (ulong(token) + 1)); }
inline float tr_gumbel(ulong key, uint token) {
    const ulong v = tr_hash(key ^ 0xd1b54a32d192ed03ul * (ulong(token) + 1));
    return -log(-log((float(v >> 41) + 0.5f) * 0x1p-23f));
}

// The longest suffix of the tokens to the anchor tokens[base] (p1: the base) that occurred before, 3 to 64 tokens long:
// each earlier position j whose token is the anchor's counts its match, and the largest (length, j) wins (p2, one
// uint, length << 24 | j; dtree reads and clears it). p0 tokens. A thread a position.
kernel void dlook(constant A &a [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    const uint j = at.x, l = at.y; // p3: the lane's parameters (dtree's), its session at 2
    device const int *tk = (device const int *)(a.p[0] + (ulong)P(const int, 3)[l * 4 + 2] * (ulong)a.p[10]);
    const int base = P(const int, 1)[l * a.i[0]];
    if ((int)j >= base || tk[j] != tk[base]) return;
    int m = 1;
    while (m < 64 && (int)j - m >= 0 && tk[j - m] == tk[base - m]) m++;
    if (m >= 3) atomic_fetch_max_explicit((device atomic_uint *)a.p[2] + l, uint(m) << 24 | j, memory_order_relaxed);
}

kernel void dtree(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float lq[7][16][16];
    threadgroup uchar lk4[7][16][TR_CH];
    threadgroup float esc[TR_EN];
    threadgroup uint einf[TR_EN];
    threadgroup int chain[16], agree[16], chained, mlen;
    threadgroup int rtok[16], rpar[16], rdep[16]; threadgroup bool rch[16]; threadgroup ulong rkey[16];
    threadgroup float rq[16], rest[16], rcap[16], rleft[16][TR_CH], rnext[16][16]; threadgroup uchar rdraw[16][TR_CH];
    // a threadgroup a lane (Splash's draft_select_tree grows every lane's tree in one dispatch): the lane's rows, the
    // tokens it still takes, its session and its first row of the forward at p1 + lane * 4 words; its candidates,
    // edges, base (p7, i1 words a lane), calibration (p8, i0 words a lane) and lookup slot (p9) at the lane's place
    const int lane = tg.x;
    device const int *lp = P(const int, 1) + lane * 4;
    const int ses = lp[2];
    device const int *cand = P(const int, 0) + lane * 7 * 16;
    device const float *edge = P(const float, 3) + lane * 7 * 256, *cal = P(const float, 8) + lane * a.i[0];
    device int *tk = (device int *)(a.p[4] + (ulong)ses * (ulong)a.p[10]), *tr = P(int, 6);
    device float *trf = (device float *)tr, *gain = trf + DT_GAIN;
    const int N = lp[0], base = P(const int, 7)[lane * a.i[1]], deepest = min(max(lp[1], 1), 16) - 1;
    const int r0 = lp[3]; // the lane's first row of the forward; its tree at p6 + lane * 256 words
    tr += lane * 256; trf += lane * 256; gain += lane * 256;
    device int *chl = P(int, 6) + 8 * 256 + 40 * r0; // the forward's rows' children, after the lanes' trees
    device float *chf = (device float *)chl;
    // the lattice: a thread a (position, predecessor), the anchor alone before position 0
    if (ti < 7 * 16 && (ti >= 16 || ti == 0)) {
        const int p = ti / 16, pr = ti % 16;
        float s[16], b = -INFINITY, z = 0;
        for (int i = 0; i < 16; i++) s[i] = edge[(p * 16 + pr) * 16 + i], b = max(b, s[i]);
        for (int i = 0; i < 16; i++) z += exp(s[i] - b);
        for (int i = 0; i < 16; i++) lq[p][pr][i] = exp(s[i] - b) / z;
        uint taken = 0;
        for (int c = 0; c < TR_CH; c++) {
            int sel = 16;
            for (int i = 0; i < 16; i++) if (!(taken >> i & 1) && (sel == 16 || s[i] > s[sel])) sel = i;
            taken |= 1u << sel; lk4[p][pr][c] = uchar(sel);
        }
    }
    if (ti == 0) {
        device atomic_uint *slot = (device atomic_uint *)a.p[9] + lane;
        const uint key = atomic_load_explicit(slot, memory_order_relaxed);
        if (!a.i[5]) atomic_store_explicit(slot, 0u, memory_order_relaxed); // i5: the trees are laid again from the same chain (q4_dlay)
        const int m = int(key >> 24), at = int(key & 0xffffffu);
        int n = 0;
        if (m >= 3) for (; n < min(deepest, 15) && at + 1 + n <= base; n++) chain[n] = tk[at + 1 + n];
        chained = n; mlen = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // a chain token's agreement with the draft at its depth: its top candidate, another, none, past its positions
    if (ti < chained) {
        int g = 2;
        if (ti >= 7) g = 3;
        else if (chain[ti] == cand[ti * 16]) g = 0;
        else for (int i = 1; i < 16; i++) if (chain[ti] == cand[ti * 16 + i]) g = 1;
        agree[ti] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    // the first simdgroup grows the tree (Splash's draft_select_tree): its lanes look for the next entry together and take
    // a candidate or a made row each; lane 0 alone writes, each write seen by the others past the barrier after it. The
    // counts are every lane's own, alike.
    const bool w = ln == 0;
    const float temp = cal[152]; // a sampled session's temperature (0: greedy), its cycle's noise after it
    int made = 1, nent = 0, nopen = 0;
    const int lb = mlen >= 3 ? min(int(32 - clz(uint(mlen))) - 2, 5) : 0;
    auto crate = [&](int d) { return cal[8 + (lb * 6 + min(int(32 - clz(uint(d))), 5)) * 4 + agree[d]]; };
    auto est = [&](float q, int p) {
        q = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
        return 1.0f / (1.0f + exp(-(cal[0] * log(q / (1.0f - q)) + cal[1 + p])));
    };
    auto push = [&](float s, uint info) { if (w) esc[nent] = s, einf[nent] = info; nent++; nopen++; };
    auto capof = [&](int par, int idx) {
        for (int c = 0; c < TR_CH; c++) if (rdraw[par][c] == idx) return rleft[par][c];
        return 1.0f;
    };
    // a greedy session's children: its predecessor's likeliest candidates, at temperature 1; a sampled one's: draws
    // without replacement from q_T (q^(1/T), against the likeliest), its Gumbel-top-k under the row's key
    auto expand = [&](int row, int p, int pr, float s, int ct, float cr) {
        const bool in = ln < 16;
        const float q = in ? lq[p][pr][ln] : 0.0f, top = simd_max(q);
        const float wt = !in ? 0.0f : temp == 0.0f || !(q > 0.0f) ? q : exp((log(q) - log(top)) / temp), pb = wt / simd_sum(wt);
        if (in) rnext[row][ln] = pb;
        const float key = in && temp > 0.0f && pb > 0.0f ? log(pb) + tr_gumbel(rkey[row], uint(cand[p * 16 + ln])) : -INFINITY;
        float bound = s, left = 1.0f - cr, res = cr;
        uint taken = 0;
        for (int c = 0; c < TR_CH; c++) {
            int dr = 16;
            if (temp == 0.0f) { const int l = lk4[p][pr][c]; dr = lq[p][pr][l] > 0.0f ? l : 16; }
            else {
                const float open = taken >> ln & 1 ? -INFINITY : key, b = simd_max(open);
                if (b > -INFINITY) dr = simd_min(open == b ? int(ln) : 16);
            }
            if (dr == 16) return;
            taken |= 1u << dr;
            const bool j = cand[p * 16 + dr] == ct;
            const float cap = j ? left + res : left, own = min(est(simd_shuffle(pb, ushort(dr)), p), cap);
            left = j ? cap - max(own, res) : left - own;
            res = j ? 0.0f : res;
            bound = min(bound, s * own);
            if (w) rdraw[row][c] = uchar(dr), rleft[row][c] = cap;
            push(bound, uint(row) << 16 | uint(p) << 8 | uint(dr));
        }
    };
    if (ln < 16) for (int c = 0; c < TR_CH; c++) rdraw[ln][c] = 0xff;
    if (w) {
        rtok[0] = tk[base]; rpar[0] = -1; rdep[0] = 0; rch[0] = true; rq[0] = 1; rest[0] = 1; rcap[0] = 1;
        rkey[0] = ulong(as_type<uint>(cal[154])) << 32 | as_type<uint>(cal[153]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (deepest > 0) {
        const float rate = chained ? crate(0) : 0.0f;
        expand(0, 0, 0, 1.0f, chained ? chain[0] : -1, rate);
        if (chained) push(rate, TR_CHAIN);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int most = min(16, deepest + 1);
    while (nopen && made < most) {
        // the largest open entry, the earliest pushed among equals
        int e = TR_EN; float best = -INFINITY;
        for (int x = ln; x < nent; x += 32) if (esc[x] > best) best = esc[x], e = x;
        const float sc = simd_max(best);
        e = simd_min(best == sc ? e : TR_EN);
        const uint inf = einf[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (w) esc[e] = -INFINITY;
        nopen--;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool fc = inf & TR_CHAIN;
        const int par = (inf >> 16) & 0x7fff, pos = (inf >> 8) & 0xff, idx = inf & 0xff;
        const int t = fc ? chain[pos] : cand[pos * 16 + idx];
        const bool stop = t == a.i[3] || t == a.i[4];
        if (stop && temp == 0.0f) continue; // a greedy session takes no row of a turn end, which adds no token
        const int o = ln + 1; // a path the tree holds already gains no row
        int row = simd_min(o < made && rpar[o] == par && rtok[o] == t ? o : 16);
        const bool add = row == 16;
        if (add) row = made++;
        if (w && add) {
            rtok[row] = t; rpar[row] = par; rdep[row] = pos + 1;
            rch[row] = rch[par] && pos < chained && t == chain[pos];
            rq[row] = fc ? -1.0f : rnext[par][idx]; // a chain's row is no draft step
            rkey[row] = tr_key(rkey[par], uint(t));
            rest[row] = sc;
            rcap[row] = fc ? 1.0f : capof(par, idx);
        } else if (w && !fc && rq[row] < 0) { // a draft step that joins a chain's row labels the draft's calibration
            rq[row] = rnext[par][idx];
            rcap[row] = capof(par, idx);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (stop || pos + 1 >= deepest) continue;
        const bool cc = rch[row] && pos + 1 < chained; // a row on the chain's path has the chain's next token for a child
        if (!fc && pos + 1 < 7) expand(row, pos + 1, idx, sc, cc ? chain[pos + 1] : -1, cc ? crate(pos + 1) : 0.0f);
        else if (fc && pos + 1 < chained) push(sc * crate(pos + 1), TR_CHAIN | uint(row) << 16 | uint(pos + 1) << 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!w) return;
    // the gains, in the order taken (its estimates fall)
    gain[0] = 0; gain[1] = 1;
    for (int r = 1; r < 16; r++) gain[r + 1] = gain[r] + (r < made ? rest[r] : 0.0f);
    // the whole tree, for the labels
    tr[DT_M] = made; tr[DT_LN] = chained; tr[DT_LL] = mlen;
    for (int r = 0; r < made; r++) {
        tr[DT_GT + r] = rtok[r]; tr[DT_GP + r] = rpar[r]; tr[DT_GD + r] = rdep[r]; trf[DT_GQ + r] = rq[r]; trf[DT_GC + r] = rcap[r]; trf[DT_GE + r] = rest[r];
    }
    for (int d = 0; d < chained; d++) tr[DT_LC + d] = chain[d], tr[DT_LA + d] = agree[d];
    // the verify's rows: the first n taken, in preorder, the earlier-taken child first
    const int n = min(made, N);
    int stack[16], sp = 0, no = 0, rowof[16], order[16];
    stack[sp++] = 0;
    while (sp) {
        const int i = stack[--sp];
        rowof[i] = no; order[no++] = i;
        for (int j = n - 1; j >= 1; j--) if (rpar[j] == i) stack[sp++] = j;
    }
    device int *rt = P(int, 5), *hd = rt - 1024; // the header (ops.h ROWS_*)
    device uchar *anc = (device uchar *)(hd + 4) + r0 * 16;
    device uint *str = (device uint *)(hd + 768) + 2 * r0;
    rt += 2 * r0; // Splash's tree rows (SplashTreeRow: ancestors, parent | depth << 16)
    hd[0] = 1; hd[1] = base;
    tr[DT_N] = n; tr[DT_BASE] = base;
    for (int r = 0; r < n; r++) {
        const int i = order[r], d = rdep[i], pr = i ? rowof[rpar[i]] : -1, t = rtok[i];
        tr[DT_TOK + r] = t; tr[DT_PAR + r] = pr; tr[DT_DEP + r] = d;
        rt[2 * r] = ses; rt[2 * r + 1] = base + d;
        if (r) tk[base + r] = t;
        anc[r * 16 + d] = r;
        uint am = 1u << r;
        for (int x = pr, e = d - 1; x >= 0; x = tr[DT_PAR + x], e--) { anc[r * 16 + e] = x; am |= 1u << x; }
        str[2 * r] = am; str[2 * r + 1] = uint(pr < 0 ? 0xffff : pr) | uint(d) << 16;
        // a sampled row's children for its verify (Splash's treeNext and treeDraws): the draft's candidates at its
        // next position, q_T of them, the draws in order, a uniform each for the rejection tests
        device int *c = chl + 40 * r;
        c[32] = -1;
        if (temp > 0.0f && rdraw[i][0] != 0xff) {
            for (int k = 0; k < 16; k++) { c[k] = cand[d * 16 + k]; chf[40 * r + 16 + k] = rnext[i][k]; }
            for (int k = 0; k < TR_CH; k++) {
                c[32 + k] = rdraw[i][k] == 0xff ? -1 : int(rdraw[i][k]);
                chf[40 * r + 36 + k] = (float(tr_hash(rkey[i] ^ 0x8cb92ba72f3d8dd7ul * ulong(k + 1)) >> 40) + 0.5f) * 0x1p-24f;
            }
        }
    }
    for (int r = n; r < N; r++) chl[40 * r + 32] = -1;
    // the rows of the step that are the lane's (SplashLaneRows), which alone route through the experts
    if (a.p[2]) { device uint *lr = P(uint, 2) + 2 * lane; lr[0] = uint(P(const int, 1)[lane * 4 + 3]); lr[1] = uint(n); }
    // rows the verify runs past the tree: the anchor's token at its position, on no path
    for (int r = n; r < N; r++) {
        rt[2 * r] = ses; rt[2 * r + 1] = base; tk[base + r] = rtok[0]; anc[r * 16] = r;
        str[2 * r] = 1u << r; str[2 * r + 1] = 0xffffu;
    }
}

// A step's rows over its lanes by their grown trees' estimates (Splash's draft_verify_rows): every lane its anchor,
// then the largest estimates until the step's i1 rows, the earlier lane first among equals, none past i2 rows a lane.
// p0 the lanes' parameters (dtree's p1: set 0 written from set 1, which grew the trees), p1 the trees, p2 the row
// table, p3 the lanes' bases (i3 words a lane); i0 lanes. The rows past the trees are in no lane: lane 0's anchor.
kernel void dlay(constant A &a [[buffer(0)]], uint e [[thread_position_in_grid]]) {
    if (e) return;
    const int n = a.i[0], T = a.i[1], cap = a.i[2];
    device int *par = P(int, 0), *rt = P(int, 2), *hd = rt - 1024;
    device const int *tr = P(const int, 1);
    device const float *est = P(const float, 1) + DT_GE;
    int c[8], taken = n;
    for (int l = 0; l < n; l++) c[l] = 1;
    while (taken < T) {
        int b = -1;
        for (int l = 0; l < n; l++)
            if (c[l] < min(tr[l * 256 + DT_M], cap) && (b < 0 || est[l * 256 + c[l]] > est[b * 256 + c[b]])) b = l;
        if (b < 0) break;
        c[b]++; taken++;
    }
    device uint *lr = (device uint *)(hd + 520); // ROWS_LANE
    for (int l = 0, f = 0; l < n; f += c[l++]) {
        device const int *g = par + 32 + l * 4;
        device int *q = par + l * 4;
        q[0] = c[l]; q[1] = g[1]; q[2] = g[2]; q[3] = f;
        lr[2 * l] = f; lr[2 * l + 1] = c[l];
    }
    device uchar *anc = (device uchar *)(hd + 4);
    device uint *str = (device uint *)(hd + 768);
    device int *chl = P(int, 1) + 8 * 256;
    for (int r = taken; r < T; r++) {
        rt[2 * r] = par[32 + 2]; rt[2 * r + 1] = P(const int, 3)[0]; anc[r * 16] = 0;
        str[2 * r] = 1; str[2 * r + 1] = 0xffffu; chl[40 * r + 32] = -1;
    }
}

// The walk of a verified tree (p0, dtree's) down the target's picks (p1, a row's pick after it): from the anchor, into
// the child that holds the parent's pick, never past a turn end (i2, i3). Keeps the path: its tokens into tokens[p +
// d] (p2; p the tree's base) and the last row's pick after them; p3 the cycle's outcome (DW_*); p4 the moves of the
// path's K and V cells (kvmove), p5 the path's rows (padded with 0 to 16, for rowcopy and ixkey); the row tables of
// session i1 for the next block (p6: i4 rows from the new pending pick) and for the kept rows (p7: i5 rows from p); p8
// the cycle's labels (DL_*) for the host's acceptance model and lookup rates.
enum { DW_KEPT = 0, DW_TOK = 1, DW_ROW = 20, DW_MOVES = 21, DW_LEN = 22, DW_PATH = 23 }; // DW_TOK: the kept tokens and the pick
enum { DL_N = 0, DL_LAB = 1, DL_LEN = 64, DL_VER = 65, DL_TOOK = 66, DL_AGR = 67, DL_CN = 83, DL_CE = 84, DL_CJ = 100 }; // dwalk's labels (ints, label: position, logit, accepted, cap)
kernel void dwalk(constant A &a [[buffer(0)]], uint lane [[threadgroup_position_in_grid]], ushort ln [[thread_index_in_simdgroup]]) {
    if (ln) return;
    device const int *par = P(const int, 7) + lane * 4; // dtree's parameters: the lane's rows, session and first row
    const int ses = par[2];
    device const int *tr = P(const int, 0) + lane * 256, *vo = P(const int, 1) + par[3];
    device int *tk = (device int *)(a.p[2] + (ulong)ses * (ulong)a.p[10]), *o = P(int, 3) + lane * 32, *mv = P(int, 4) + lane * 32, *id = P(int, 5) + lane * 16;
    const int n = tr[DT_N], base = tr[DT_BASE];
    // a forced sequence (LISA_FORCE, a check: p9 its tokens by position, i6 how many) replaces the target's picks
    auto pick = [&](int row, int d) { return base + d + 1 < a.i[6] ? P(const int, 9)[base + d + 1] : vo[row]; };
    int path[16], k = 0;
    path[0] = 0;
    for (;;) {
        const int t = tr[DT_TOK + path[k]];
        if (t == a.i[2] || t == a.i[3]) break;
        int ch = -1;
        for (int r = path[k] + 1; r < n; r++) if (tr[DT_PAR + r] == path[k] && tr[DT_TOK + r] == pick(path[k], k)) { ch = r; break; }
        if (ch < 0) break;
        path[++k] = ch;
    }
    int nm = 0;
    uint pm = 0; // the kept path as a row mask (Splash's RetainedRows), for the commits
    for (int d = 0; d <= k; d++) {
        o[DW_TOK + d] = tk[base + d] = tr[DT_TOK + path[d]];
        id[d] = path[d]; pm |= 1u << path[d];
        if (path[d] != d) { mv[2 * nm] = base + path[d]; mv[2 * nm + 1] = base + d; nm++; }
    }
    for (int d = k + 1; d < 16; d++) id[d] = 0;
    const int pk = pick(path[k], k);
    tk[base + k + 1] = pk;
    o[DW_TOK + k + 1] = pk; o[DW_KEPT] = k + 1; o[DW_MOVES] = nm; o[DW_LEN] = base + k + 1; o[DW_PATH] = (int)pm;
    P(int, 3)[8 * 32 + lane] = (int)pm; // the lanes' paths in a row after their outcomes, for the commits
    o[DW_ROW] = path[k]; // the verify left the states as they were
    P(int, 6)[-1024] = 0;
    device int *rt = P(int, 6) + lane * a.i[4] * 2; // the next block's rows
    for (int t = 0; t < a.i[4]; t++) { rt[2 * t] = ses; rt[2 * t + 1] = base + k + 1 + t; }
    // The cycle's labels (p8, DL_*), Splash's VerifyBudget::treeLabels and lookupOutcome: of every row of the whole tree
    // under a row on the kept path (at place `at`), whether its token is the target's pick there, by its draft
    // probability's logit, its position (at) and its cap; and of the chain, the agreements of the tokens the verify held
    // along the kept path, and how many of them the target took.
    device int *lb = P(int, 8) + lane * 128;
    device float *lbf = (device float *)lb;
    device const float *trf = (device const float *)tr;
    int sel[17], place[16], nl = 0;
    for (int d = 0; d <= k; d++) sel[d] = o[DW_TOK + d + 1];
    int kr = k; // what the cycle retains: up to a stop-token pick (Splash's decode_accept_tree cut, its `retained`)
    for (int d = 0; d <= k; d++) if (sel[d] == a.i[2] || sel[d] == a.i[3]) { kr = d; break; }
    place[0] = 0;
    for (int r = 1; r < tr[DT_M]; r++) {
        place[r] = -1;
        const int at = place[tr[DT_GP + r]];
        if (at < 0 || at > kr) continue;
        const bool acc = tr[DT_GT + r] == sel[at];
        if (acc) place[r] = at + 1;
        const float q = trf[DT_GQ + r], cap = trf[DT_GC + r];
        if (q >= 0 && q <= 1 && cap >= 0 && cap <= 1 && at < 7) {
            const float qc = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
            lb[DL_LAB + 4 * nl] = at; lbf[DL_LAB + 4 * nl + 1] = log(qc / (1.0f - qc)); lb[DL_LAB + 4 * nl + 2] = acc;
            lbf[DL_LAB + 4 * nl + 3] = cap; nl++;
        }
    }
    lb[DL_N] = nl;
    int row = 0, ver = 0, took = 0;
    for (int d = 0; d < tr[DT_LN] && d <= kr; d++) {
        int child = 0;
        for (int r = row + 1; r < n && !child; r++) if (tr[DT_GP + r] == row && tr[DT_GT + r] == tr[DT_LC + d]) child = r;
        if (!child) break;
        lb[DL_AGR + ver++] = tr[DT_LA + d];
        if (sel[d] != tr[DT_LC + d]) break;
        took++; row = child;
    }
    lb[DL_LEN] = tr[DT_LL]; lb[DL_VER] = ver; lb[DL_TOOK] = took;
    // The next cycle's chances (Splash's keepChances): the estimates of the whole tree's draft rows, each marked where
    // it lies on the chain's path (a chain token's row is its predecessor's child of its token)
    uint chained = 0;
    for (int d = 0, pa = 0; d < tr[DT_LN]; d++) {
        int r = pa + 1;
        while (r < tr[DT_M] && !(tr[DT_GP + r] == pa && tr[DT_GT + r] == tr[DT_LC + d])) r++;
        if (r >= tr[DT_M]) break;
        chained |= 1u << r; pa = r;
    }
    // only from a tree in which the draft made a child of the anchor; else none, and the chances stay as they were
    int nc = 0, ad = 0;
    for (int r = 1; r < tr[DT_M]; r++) {
        const float q = trf[DT_GQ + r];
        if (!(q >= 0 && q <= 1)) continue;
        ad |= tr[DT_GP + r] == 0;
        lbf[DL_CE + nc] = trf[DT_GE + r]; lb[DL_CJ + nc] = chained >> r & 1; nc++;
    }
    lb[DL_CN] = ad ? nc : 0;
}

