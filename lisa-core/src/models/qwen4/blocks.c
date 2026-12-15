// lisa-core: a block's parts on Splash's kernels: hyper mixes, float projections, the experts.
#include "model.h"

// Splash's decode step (T <= QD rows): its kernels (kernels/), in the order Qwen4ExpTarget encodes a decode or verify
// step: bf16 activations; the hyper norm of a block's input combines the block output before it (a deferred combine,
// sp_brb); its projections (gguf_column / gguf_matrix by rows), routing, grouping, expert passes and combine. Its params:
typedef struct { uint32_t rows, hidden, streams, rank, inject; } SpHyper;                         // HyperConnectionParams
typedef struct { uint32_t rows, input_size, output_size[2], out_stride[2], out_offset[2]; } SpFloat; // GgufFloatParams
typedef struct { uint32_t rows, input_size, experts, top_k; } SpRoute;                            // MoeRouteParams
typedef struct { uint32_t rows, top_k, tile_rows, experts, gate_up_columns, down_columns, streamed, lanes, chained; } SpGroup; // MoeGroupParams
typedef struct { uint32_t input_size, output_size, experts, gate_routed, gate_shared, up_routed, up_shared, floor_slots, chunk_slots, tiles, input_rows, routes_per_row; } SpGateUp; // MoeGgufGateUpParams
typedef struct { uint32_t input_size, output_size, experts, routed, shared, floor_slots, chunk_slots, tiles; } SpDown; // MoeGgufExpertParams
typedef struct { uint32_t rows, hidden, routes_per_row; } SpCombine;                              // MoeCombineParams
int spb; // a block output in G.brb not yet added into the streams (by G.hw, the injection weights of its mix)
void sp(const char *fn, const uint64_t *b, int nb, const void *p, int plen, int gx, int gy, int th) { gpu_sp(fn, 0, 0, b, nb, p, plen, nb, gx, gy, 1, th, 0); }
// the pending block output into the streams (hyper_connection_combine)
void sp_flush(uint64_t res, int T) {
    if (!spb) return;
    const SpHyper p = {T, D, 4, 256, 0};
    const uint64_t b[3] = {res, G.brb, G.hw};
    sp("hyper_connection_combine", b, 3, &p, sizeof p, T, D / 256, 256);
    spb = 0;
}
// the hyper mix into G.mixb (Qwen4ExpTarget::addMix): the norm (combining the pending block output; at most 64
// rows a threadgroup per stream of one or two rows, the rest on the loaded one), the low
// rank, then the up projection's mix (gguf_*_u). Up to 64 rows the low step runs in the down projection's epilogue
// (gguf_*_l, takesHyperLow); past them, on the prefill tile, it runs apart (hyper_connection_low) between the plain
// down projection and gguf_prefill_u.
void sp_mix(uint64_t res, Ten *nw, Ten *down, Ten *up, int T, int head) {
    if (!head && !down->inj) die("a hyper mix without its injection weights: type %d, %lld x %lld", down->ty, (long long)down->ne[0], (long long)down->ne[1]);
    const SpHyper p = {T, D, 4, 256, !head};
    const uint64_t b[6] = {res, ga(nw), head ? ga(nw) : down->inj, G.nrm, G.hw, G.brb};
    char fn[64];
    if (T <= 64) { // a threadgroup a stream of one row, or of two past four a core (HyperConnection::normGroupRows)
        const int cores = gpu_cores() ? gpu_cores() : 40, g = T * 4 <= 4 * cores ? 1 : 2;
        snprintf(fn, sizeof fn, "hyper_connection_%snorm_streams%d_2048", spb ? "combine_" : "", g);
        const uint64_t bs[8] = {b[0], b[1], b[2], b[3], b[4], b[5], head ? b[1] : G.hpart, head ? b[1] : G.hcnt};
        sp(fn, bs, 8, &p, sizeof p, 4, (T + g - 1) / g, 256);
    } else {
        snprintf(fn, sizeof fn, "hyper_connection_%snorm_loaded_2048", spb ? "combine_" : "");
        sp(fn, b, 6, &p, sizeof p, T, 1, 256);
    }
    spb = 0;
    Ten lo = *down; lo.ne[1] = 256;
    if (T > 64 && !sp_step) {
        sp_proj('a', &lo, T, G.nrm, G.low, 0, 256, 0, 1);
        const SpHyper lp = {T, D, 4, 256, 0};
        const uint64_t lb[1] = {G.low};
        sp("hyper_connection_low", lb, 1, &lp, sizeof lp, T, 1, 256); // rows x 256 values, a thread each
    } else sp_proj('l', &lo, T, G.nrm, G.low, 0, 256, 0, 0);
    sp_proj('u', up, T, G.low, G.mixb, G.nrm, 0, 0, 0);
}
// BF16 or F32 projections of the mix's bf16 rows G.mixb on Splash's float tile (LinearGguf.cpp addGgufFloat), the
// router's and the indexer's: two of one format and tile in one dispatch. The neural accelerator tile
// (gguf_float_na_*: 32 columns of 64 rows, 128 threads) where selectFloatTile takes it, from 16 rows and a grid of
// 2 tiles a core in half tiles per core (Apple10: BF16 3, F32 4), else the simdgroup tile (gguf_float_*: 8 columns of 32
// rows, 256 threads).
static int sp_na(int T, int N, int wf32) {
    const int cores = gpu_cores() ? gpu_cores() : 40;
    return T >= 16 && 2L * ((T + 63) / 64) * ((N + 31) / 32) >= (long)(wf32 ? 4 : 3) * cores;
}
void sp_float2(int n, const uint64_t *w, int wf32, const int *N, const uint64_t *y, int T, int of32) {
    if (n == 2 && sp_na(T, N[0], wf32) != sp_na(T, N[1], wf32)) { sp_float2(1, w, wf32, N, y, T, of32); sp_float2(1, w + 1, wf32, N + 1, y + 1, T, of32); return; }
    const int na = sp_na(T, N[0], wf32), cols = na ? 32 : 8, last = n - 1;
    const SpFloat p = {T, D, {N[0], n > 1 ? N[1] : 0}, {N[0], N[last]}, {0, 0}};
    const uint64_t b[5] = {G.mixb, w[0], y[0], w[last], y[last]};
    int tiles = 0; for (int i = 0; i < n; i++) tiles += (N[i] + cols - 1) / cols;
    char fn[48]; snprintf(fn, sizeof fn, "gguf_float_%s%s_%s", na ? "na_" : "", wf32 ? "f32" : "bf16", of32 ? "f32" : "bf16");
    sp(fn, b, 5, &p, sizeof p, tiles, (T + (na ? 63 : 31)) / (na ? 64 : 32), na ? 128 : 256);
}
void sp_float(uint64_t w, int wf32, int K, int N, int T, uint64_t y, int of32) {
    (void)K;
    sp_float2(1, &w, wf32, &N, &y, T, of32);
}
static void sp_sort(unsigned *f, int n) { // a pass's formats: each once, ascending, the last repeated (Splash's passFormats)
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && f[j] < f[j - 1]; j--) { unsigned t = f[j]; f[j] = f[j - 1]; f[j - 1] = t; }
    int d = 1; for (int i = 1; i < n; i++) if (f[i] != f[d - 1]) f[d++] = f[i];
    for (int i = d; i < n; i++) f[i] = f[d - 1];
}
// the routed experts and the shared slice (ops/MoE.cpp addRouting, addRouted of a narrow step) into G.brb
void sp_moe(Layer *L, int T) {
    const int f32r = !L->gib;
    sp_float(f32r ? ga(L->gi) : L->gib, f32r, D, 256, T, G.sco, 1);
    const SpRoute rp = {T, D, 256, 8};
    const uint64_t rb[5] = {G.sco, G.mixb, ga(L->gsi), G.msel, G.rwt};
    sp("moe_route_select_f32", rb, 5, &rp, sizeof rp, T, 1, 256);
    // the expert tiles' rows (Splash's MoE plan on this GPU, selectMoe): a decode step's 16 past 8 rows up to its
    // narrow rows, else 8 where its routes are at most the experts, else 32 (kThirtyTwoRowMoe: no 64-row tiles but on
    // the Pros); a narrow step reads its rows in place, a wider one's are gathered by route (addGather); a prompt chunk
    // groups without lanes (moe_group_routes)
    const int prompt = !sp_step, narrow = T <= 16, tr = !prompt && T > 8 && narrow ? 16 : T * 8 <= 256 ? 8 : 32;
    // a decode step of at most 64 rows runs both passes in one dispatch (selectMoe's chainedPasses: the 16- and 32-row
    // tiles, the 8-row ones up to 32 rows), the down threadgroups starting beside the gate/up pass's last ones
    const int chain = !prompt && T <= 64;
    // a tree verify routes the rows its lanes' trees took alone: a row past them, which nothing reads, costs no expert
    const int trees = !prompt && q4_tree, lanes = trees ? vn : 1;
    const SpGroup gp = {T, 8, tr, 256, 512 / 32, D / 64, 0, prompt ? 0 : lanes, chain};
    const uint64_t gb[8] = {G.msel, G.tdesc, G.tcnt, G.grt, G.rrow, G.slots, G.eslot, trees ? G.vlrows : G.lrows + (uint64_t)T * 8};
    sp(prompt ? "moe_group_routes" : "moe_group_routes_verified", gb, prompt ? 7 : 8, &gp, sizeof gp, 1, 1, 256);
    const int tiles = (T * 8 / tr + 256 < T * 8 ? T * 8 / tr + 256 : T * 8) + (T + tr - 1) / tr; // moeMaximumTiles
    if (!narrow) {
        const struct { uint32_t hidden, routes_per_row; } gp2 = {D, 9}; // MoeGatherParams
        const uint64_t g2[5] = {G.mixb, G.grt, G.tdesc, G.tcnt, G.xs};
        sp("moe_gather_rows", g2, 5, &gp2, sizeof gp2, tiles, D / 256, 256);
    }
    // m8 tiles up to 8 rows, m16 past; an m8 pass splits K in two by Splash's MoePartitionLaw (selectMoe): its tiles a
    // core, the step's distinct experts E (1 - (1 - k / E)^rows) and the shared slice's, times the pass's column tiles
    // (gate/up: 512 / 32, down: 2048 / 64), split below `saturating` threadgroups a core or in (fromWaves, waves) waves
    // of `resident`. The Apple10 staged tile {resident 10, saturating 6}; the Pros (16-31 cores) from 2 waves, every
    // other Apple10 GPU from 1, up to 12.
    int guk = 0, dk = 0;
    if (!prompt && tr == 8) {
        const int cores = gpu_cores() ? gpu_cores() : 40, from = cores >= 16 && cores < 32 ? 2 : 1;
        const double tiles = 256.0 * (1.0 - pow(1.0 - 8.0 / 256.0, T)) + (T + 7) / 8;
        const double gpc = 16 * tiles / cores, dpc = 32 * tiles / cores;
        guk = gpc < 6 || (gpc > from * 10.0 && gpc <= 12 * 10.0);
        dk = dpc < 6 || (dpc > from * 10.0 && dpc <= 12 * 10.0);
    }
    if (chain) guk = dk; // both passes take the down pass's partitions
    char gu[48], dn[48];
    snprintf(gu, sizeof gu, "moe_expert_gguf_m%d%s_gate_up", tr, guk ? "k2" : "");
    snprintf(dn, sizeof dn, "moe_expert_gguf_m%d%s_down", tr, dk ? "k2" : "");
    uint64_t ub[15] = {narrow ? G.mixb : G.xs, G.tdesc, G.tcnt}, db[11] = {G.inter, G.tdesc, G.tcnt};
    sp_planes(L->gs, ub + 3); sp_planes(L->us, ub + 6); sp_planes(L->ds, db + 3);
    ub[9] = G.inter; ub[10] = G.slots; ub[11] = G.escale; ub[12] = G.grt; ub[13] = 0; ub[14] = L->spck;
    db[6] = G.eout; db[7] = G.slots; db[8] = G.escale; db[9] = 0; db[10] = L->spck;
    const SpGateUp up = {D, 512, 256, sp_fmt(L->ge->ty), sp_fmt(L->gs->ty), sp_fmt(L->ue->ty), sp_fmt(L->us->ty), 256, 256, 0, narrow ? T : 0, 9};
    unsigned f4[4] = {up.gate_routed, up.gate_shared, up.up_routed, up.up_shared};
    sp_sort(f4, 4);
    const SpDown dp = {512, D, 256, sp_fmt(L->de->ty), sp_fmt(L->ds->ty), 256, 256, 0};
    unsigned f2[2] = {dp.routed, dp.shared};
    sp_sort(f2, 2);
    if (chain) { // moe_expert_gguf_m<rows>_chained: the gate/up formats then the down pass's, the grid chained_grid
        const struct { SpGateUp gate_up; SpDown down; uint32_t polls; } cp = {up, dp, 4096}; // MoeGgufChainedParams
        _Static_assert(sizeof cp == 84, "Splash's ABI");
        uint64_t cb[19];
        memcpy(cb, ub, 13 * 8); memcpy(cb + 13, db + 3, 3 * 8); cb[16] = G.eout; cb[17] = 0; cb[18] = L->spck;
        unsigned f6[6] = {f4[0], f4[1], f4[2], f4[3], f2[0], f2[1]};
        char ch[48]; snprintf(ch, sizeof ch, "moe_expert_gguf_m%d%s_chained", tr, dk ? "k2" : "");
        gpu_indirect = G.tcnt + 80;
        gpu_sp(ch, f6, 6, cb, 19, &cp, sizeof cp, 17, 0, 0, 0, dk ? 128 : 64, 0);
    } else {
        gpu_indirect = G.tcnt + 8; // MoeTileCount's gate_up_grid
        gpu_sp(gu, f4, 4, ub, 15, &up, sizeof up, 13, 0, 0, 0, guk ? 128 : 64, 0);
        gpu_indirect = G.tcnt + 20; // its down_grid
        gpu_sp(dn, f2, 2, db, 11, &dp, sizeof dp, 9, 0, 0, 0, dk ? 128 : 64, 0);
    }
    const SpCombine cp = {T, D, 9};
    const uint64_t cb[5] = {G.eout, G.rrow, G.rwt, G.zb, G.brb};
    // from 64 rows one simdgroup per 256 values of a row (moe_combine_vec), below the threadgroup's (addCombine)
    if (T >= 64) sp("moe_combine_vec", cb, 5, &cp, sizeof cp, T, D / 256, 32);
    else sp("moe_combine", cb, 5, &cp, sizeof cp, T, D / 256, 256);
    spb = 1;
}
