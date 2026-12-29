// lisa-text: a block on Splash's kernels: hyper mixes, float projections, the experts.
#include "model.h"

// Splash's order (Qwen4ExpTarget's decode, verify and prefill steps): bf16 activations; the hyper norm of a block's
// input combines the block output before it, which stays pending in G.brb until then, with G.hw, its mix's injection
// weights.
static int pending; // 2: the experts' outputs, not yet added up into G.brb
void blocks_reset(void) { pending = 0; }
static void combine(int T) { // from 64 rows one simdgroup per 256 values of a row, below the threadgroup's (addCombine)
    const struct { uint32_t rows, hidden, routes_per_row; } p = {T, D, 9};
    SP(T >= 64 ? "moe_combine_vec" : "moe_combine", GRID(T, D / 256, 1, T >= 64 ? 32 : 256), p, G.eout, G.rrow, G.rwt, G.zb, G.brb);
}
typedef struct { uint32_t rows, hidden, streams, rank, inject; } Hyper;
void mix_flush(uint64_t res, int T) { // the pending output into the streams
    if (!pending) return;
    if (pending == 2) combine(T);
    const Hyper p = {T, D, 4, 256, 0};
    SP("hyper_connection_combine", GRID(T, D / 256, 1, 256), p, res, G.brb, G.hw);
    pending = 0;
}
// The hyper mix of the streams into G.mixb (Qwen4ExpTarget::addMix): the norm, the low rank, then the up projection's
// mix. Up to 64 rows the low step runs in the down projection's epilogue (takesHyperLow); past them, on the prefill
// tile, it runs apart.
void mix(uint64_t res, const Ten *norm, const Ten *down, const Ten *up, int T, int head) {
    const Hyper p = {T, D, 4, 256, !head};
    const uint64_t inject = head ? ga(norm) : down->inj;
#ifdef __linux__
    if (T <= 4) { // the three steps in one launch (gguf_hyper_mix)
        const unsigned lf = fmt_id(down), uf = fmt_id(up); unsigned f[3] = {lf, uf, uf};
        struct Column { uint32_t rows, input_size, out_stride, out_offset, format, splits; };
        const struct { Hyper norm; struct Column low, up; uint32_t groups, tiles; } q = {p, {T, 4 * D, 256, 0, lf, D / 32 / 8}, {T, 256, 4 * D, 0, uf, 1}, D / 32, 8};
        uint64_t b[22] = {res, ga(norm), inject, G.nrm, G.hw, G.brb, G.hpart, G.hcnt, [14] = G.low, G.mixb, [18] = G.hcnt + 61 * 4, G.eout, G.rrow, G.rwt};
        Ten low = *down; low.ne[1] = 256;
        img_planes(&low, b + 8); img_planes(up, b + 11); split_buffers(b + 16); fmt_set(f, 3);
        gpu_run(key("gguf_hyper_mix%s %u %u %u", pending == 2 ? "_routed" : pending ? "_combine" : "", f[0], f[1], f[2]), b, 22, &q, sizeof q, GRID(D / 32, 1, 1, 256));
        pending = 0;
        return;
    }
#endif
    const char *first = pending ? "combine_" : "";
    if (T <= 64) { // a threadgroup a stream of one row, or of two past four a core (HyperConnection::normGroupRows)
        const int g = T <= gpu_cores() ? 1 : 2;
        SP(key("hyper_connection_%snorm_streams%d_2048", first, g), GRID(4, (T + g - 1) / g, 1, 256), p, res, ga(norm), inject, G.nrm, G.hw, G.brb,
           head ? ga(norm) : G.hpart, head ? ga(norm) : G.hcnt);
    } else SP(key("hyper_connection_%snorm_loaded_2048", first), GRID(T, 1, 1, 256), p, res, ga(norm), inject, G.nrm, G.hw, G.brb);
    pending = 0;
    Ten low = *down; low.ne[1] = 256; // its rows past them are the injection weights
    const int apart = T > 64 && !decoding;
    proj(apart ? 'a' : 'l', &low, T, G.nrm, G.low, 0, 256, 0);
    if (apart) { const Hyper q = {T, D, 4, 256, 0}; SP("hyper_connection_low", GRID(T, 1, 1, 256), q, G.low); }
    proj('u', up, T, G.low, G.mixb, G.nrm, 0, 0);
}

// One or two BF16 or F32 projections (w, N outputs, to y) of the mix G.mixb on Splash's float tile (LinearGguf.cpp
// addGgufFloat), in one dispatch when they take the same tile: the neural accelerator's (gguf_float_na_*: 32 columns of
// 64 rows) from 16 rows and a grid of selectFloatTile's half tiles a core (Apple10: BF16 3, F32 4), else the
// simdgroup's (gguf_float_*: 8 columns of 32 rows).
void float_proj(int n, const uint64_t *w, int f32, const int *N, const uint64_t *y, int T, int to_f32) {
    int na[2];
    for (int i = 0; i < 2; i++) na[i] = T >= 16 && 2 * ((T + 63) / 64) * ((N[i < n ? i : 0] + 31) / 32) >= (f32 ? 4 : 3) * gpu_cores();
    if (na[0] != na[1]) { for (int i = 0; i < 2; i++) float_proj(1, w + i, f32, N + i, y + i, T, to_f32); return; }
    const int cols = na[0] ? 32 : 8, rows = na[0] ? 64 : 32, last = n - 1;
    const struct { uint32_t rows, input_size, output_size[2], out_stride[2], out_offset[2]; } p = {T, D, {N[0], last ? N[1] : 0}, {N[0], N[last]}, {0, 0}};
    SP(key("gguf_float_%s%s_%s", na[0] ? "na_" : "", f32 ? "f32" : "bf16", to_f32 ? "f32" : "bf16"),
       GRID((N[0] + cols - 1) / cols + (last ? (N[1] + cols - 1) / cols : 0), (T + rows - 1) / rows, 1, na[0] ? 128 : 256), p, G.mixb, w[0], y[0], w[last], y[last]);
}

// The routed experts and the shared slice of the mix G.mixb into G.brb (ops/MoE.cpp addRouting, addRouted).
// An 8-row pass splits its inputs in two by Splash's MoePartitionLaw (selectMoe): its tiles a core, the step's distinct
// experts and the shared slice's times the pass's column tiles, below 6 threadgroups a core or in 1 to 12 waves of the
// Apple10 staged tile's 10 (from 2 on the Pros, 16 to 31 cores).
static int halves(int T, int columns) {
    const int cores = gpu_cores();
    const double a_core = columns * (256.0 * (1.0 - pow(1.0 - 8.0 / 256.0, T)) + (T + 7) / 8) / cores;
    return a_core < 6 || (a_core > (cores >= 16 && cores < 32 ? 20 : 10) && a_core <= 120);
}
#ifdef __linux__
#define GRID_AT(at) (void)0 // HSA has no indirect launch: every tile there may be is launched, and those past the live ones return
enum { STEP_PASSES = 1, CHAINED = 0 }; // on a RX 9070 XT the waiting threadgroups hold the cores the others need: 180 us a layer, 58 apart
#else
#define GRID_AT(at) (gpu_indirect = G.tcnt + (at))
enum { STEP_PASSES = 0, CHAINED = 1 };
#endif
static int combined;
static void moe(const Layer *L, int T) {
    const uint64_t msel = experts_routes((int)(L - Ls), T);
    const int f32 = !L->gib, N = 256, prompt = !decoding, narrow = T <= 16;
    const uint64_t router = f32 ? ga(L->gi) : L->gib;
#ifdef __linux__
    const int fused = !prompt && !f32 && T <= 4; // router, selection and grouping in one launch (moe_route_group), the outputs added up by the next mix
#else
    const int fused = 0;
#endif
    if (!fused) float_proj(1, &router, f32, &N, &G.sco, T, 1);
    const struct { uint32_t rows, input_size, experts, top_k; } route = {T, D, 256, 8};
    if (!fused) SP("moe_route_select_f32", GRID(T, 1, 1, 256), route, G.sco, G.mixb, ga(L->gsi), msel, G.rwt);
    experts_routed((int)(L - Ls), T);
    // The expert tiles' rows (selectMoe): a decode step's 16 past 8 rows up to its narrow rows, else 8 where its routes
    // are at most the experts, else 32; a narrow step reads its rows in place, a wider one's are gathered by route
    // (addGather). A decode step of at most 64 rows runs both passes in one dispatch (chainedPasses), the down
    // threadgroups starting beside the gate/up pass's last ones. A tree verify routes the rows its lanes' trees took
    // alone: a row past them, which nothing reads, costs no expert.
    const int rows = !prompt && T > 8 && narrow ? 16 : T * 8 <= 256 ? 8 : 32, chain = CHAINED && !prompt && T <= 64, trees = !prompt && q4_tree;
    const struct { uint32_t rows, top_k, tile_rows, experts, gate_up_columns, down_columns, streamed, lanes, chained; } group =
        {T, 8, rows, 256, 512 / 32, D / 64, 0, prompt ? 0 : trees ? ver.n : 1, chain};
    const uint64_t gb[8] = {msel, G.tdesc, G.tcnt, G.grt, G.rrow, G.slots, G.eslot, trees ? G.vlrows : G.lrows + (uint64_t)T * 8};
    if (fused) {
        const struct { __typeof__(route) route; __typeof__(group) group; } p = {route, group};
        SP("moe_route_group", GRID(33, 1, 1, 256), p, G.sco, G.mixb, ga(L->gsi), msel, G.rwt, G.tdesc, G.tcnt, G.grt, G.rrow, G.slots, G.eslot, gb[7], router, G.hcnt + 60 * 4);
    } else gpu_run(prompt ? "moe_group_routes" : "moe_group_routes_verified", gb, prompt ? 7 : 8, &group, sizeof group, GRID(1, 1, 1, 256));
    const int routes = T * 8, tiles = (routes / rows + 256 < routes ? routes / rows + 256 : routes) + (T + rows - 1) / rows; // moeMaximumTiles
    if (!narrow) {
        const struct { uint32_t hidden, routes_per_row; } p = {D, 9};
        SP("moe_gather_rows", GRID(tiles, D / 256, 1, 256), p, G.mixb, G.grt, G.tdesc, G.tcnt, G.xs);
    }
    // the passes: their parameters, formats and buffers, chained as one
    struct {
        struct { uint32_t input_size, output_size, experts, gate_routed, gate_shared, up_routed, up_shared, floor_slots, chunk_slots, tiles, input_rows, routes_per_row; } up;
        struct { uint32_t input_size, output_size, experts, routed, shared, floor_slots, chunk_slots, tiles; } down;
        uint32_t polls;
    } p = {{D, 512, 256, fmt_id(L->ge), fmt_id(L->gs), fmt_id(L->ue), fmt_id(L->us), EXPERT_CHUNK, EXPERT_CHUNK, 0, narrow ? T : 0, 9},
           {512, D, 256, fmt_id(L->de), fmt_id(L->ds), EXPERT_CHUNK, EXPERT_CHUNK, 0}, 4096};
    _Static_assert(sizeof p == 84, "Splash's ABI");
    unsigned f[6] = {p.up.gate_routed, p.up.gate_shared, p.up.up_routed, p.up.up_shared, p.down.routed, p.down.shared};
    fmt_set(f, 4); fmt_set(f + 4, 2);
    uint64_t b[19] = {narrow ? G.mixb : G.xs, G.tdesc, G.tcnt, [9] = G.inter, G.slots, G.escale, G.grt, [16] = G.eout, 0, L->chunk};
    img_planes(L->gs, b + 3); img_planes(L->us, b + 6); img_planes(L->ds, b + 13);
    const int k2 = !prompt && rows == 8, down2 = k2 && halves(T, D / 64), up2 = k2 && (chain ? down2 : halves(T, 512 / 32));
#define EXPERT(pass, two) "moe_expert_gguf_m%d%s_" pass, rows, (two) ? "k2" : ""
    if (chain) {
        gpu_indirect = G.tcnt + 80; // MoeTileCount's chained_grid
        gpu_run(key(EXPERT("chained %u %u %u %u %u %u", down2), f[0], f[1], f[2], f[3], f[4], f[5]), b, 19, &p, sizeof p, GRID(0, 0, 0, down2 ? 128 : 64));
    } else {
        b[13] = 0; b[14] = L->chunk;
        GRID_AT(8); // its gate_up_grid
        const int step = STEP_PASSES && !prompt && T <= 4 ? 1 : 0, uk = 4, dk = 2; // the parts of K: of 1, 2 and 4 the fastest
        if (step) gpu_run(key("moe_step_gate_up %u %u %u %u", f[0], f[1], f[2], f[3]), b, 15, &p.up, sizeof p.up, GRID(512 / 32, tiles, 1, uk * 64));
        else gpu_run(key(EXPERT("gate_up %u %u %u %u", up2), f[0], f[1], f[2], f[3]), b, 15, &p.up, sizeof p.up, GRID(512 / 32, tiles, 1, up2 ? 128 : 64));
        uint64_t d[11] = {G.inter, G.tdesc, G.tcnt, [6] = G.eout, G.slots, G.escale, 0, L->chunk};
        img_planes(L->ds, d + 3);
        GRID_AT(20); // its down_grid
        if (step) gpu_run(key("moe_step_down %u %u", f[4], f[5]), d, 11, &p.down, sizeof p.down, GRID(D / 64, tiles, 1, dk * 64));
        else gpu_run(key(EXPERT("down %u %u", down2), f[4], f[5]), d, 11, &p.down, sizeof p.down, GRID(D / 64, tiles, 1, down2 ? 128 : 64));
    }
    if (!fused) combine(T);
    combined = !fused;
}

// A block on the residual G.res for the rows of the row table (layer NL is the MTP block)
void layer(int l, int T) {
    Layer *L = &Ls[l];
    if (l == 1) mix_flush(G.res, T), ple(T); // the per-layer embeddings read the streams whole (defersCombine)
    mix(G.res, L->an, L->adi, L->au, T, 0);
    for (int k = 0; k < DL && q4_dflash; k++) // the draft's hidden rows: the mixer input of the layer after each of dtl
        if (l == dtl[k] + 1) RUN("dcap", T, 1, 256, .p = {G.mixb, G.dcap}, .i = {k});
    if (L->rec) recurrent(L, T); else attention(L, T);
    pending = 1;
    mix(G.res, L->fn, L->fdi, L->fu, T, 0);
    moe(L, T);
    pending = combined ? 1 : 2;
}
