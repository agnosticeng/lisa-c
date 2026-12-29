// lisa-text: which routed experts a card that cannot hold them all keeps (experts_*). Every expert is stored once, in
// its layer's image, in the card's memory or in the machine's, which the card reads over PCIe. The chunk table of a
// layer has a chunk an expert, so that two experts of any two layers of the same formats trade places by trading their
// bytes, then their rows of the tables, on the GPU, between two forwards: the queue's order is the only lock, and a
// held step that is dropped leaves both as they were.
// An expert's weight is its routes, each forward's counting 2 % more than the last's. One read from the machine's memory
// takes the place of the card's lightest once it outweighs it by two routes, some a step, more after a prompt: of the
// growths, margins and counts tried on five recorded texts, the least time in reads over PCIe and trades.
#include "model.h"
#ifdef __linux__
enum { SWAPS = 64, STEP_SWAPS = 16, BATCHES = 16, LOGS = 8, LOG_ROWS = 64, STEP_ROWS = 8, EXPERTS = NL * 256, PIECE = 64 << 10 };
typedef struct { uint64_t a, b; uint32_t bytes, region; } Trade; // rows of the tables, one of their nine planes (experts_trade)
_Static_assert(XJOB_BYTES == BATCHES * SWAPS * 9 * sizeof(Trade) && XLOG_BYTES == LOGS * LOG_ROWS * NL * 8, "model.h");
static int on, forwards, batch, logged[LOGS], kind[NL], traded, holding;
static uint8_t near[EXPERTS]; // in the card's memory
static float weight[EXPERTS], one;
static struct { int in, out; } trade[SWAPS]; // the last forward's
static long hits, routes, trades;

static void planes(const Ten *t, int e, uint64_t pl[3], uint32_t bytes[3]) { // expert e's, and their bytes
    Ten v = *t; uint64_t next[3];
    v.ir0 += e * (int)v.ne[1]; img_planes(&v, pl);
    v.ir0 += (int)v.ne[1]; img_planes(&v, next);
    for (int i = 0; i < 3; i++) bytes[i] = i == 1 && pl[1] == pl[2] ? 0 : (uint32_t)(next[i] - pl[i]); // w1 is the meta where the format has none
}
void experts_load(int layers) {
    int cards = 0;
    for (int l = 0; l < layers; l++) {
        const Layer *L = &Ls[l]; const Ten *t[3] = {L->ge, L->ue, L->de}; uint64_t c[256 * 9]; uint32_t bytes[3];
        for (int e = 0; e < 256; e++) for (int k = 0; k < 3; k++) planes(t[k], e, c + e * 9 + k * 3, bytes);
        memcpy(host(L->chunk), c, sizeof c);
        if (l == NL) continue;
        for (kind[l] = 0; kind[l] < l; kind[l]++) { const Layer *M = &Ls[kind[l]]; if (fmt_id(M->ge) == fmt_id(L->ge) && fmt_id(M->ue) == fmt_id(L->ue) && fmt_id(M->de) == fmt_id(L->de)) break; }
        const int is = gpu_near(L->ge->img) && gpu_near(L->ue->img) && gpu_near(L->de->img);
        memset(near + l * 256, is, 256); cards += is;
    }
    on = cards && cards < NL && !getenv("LISA_FIXED"); one = 1;
    if (checks.stat) atexit(experts_report);
}
void experts_reset(void) {
    on = forwards = batch = traded = holding = 0; hits = routes = trades = 0;
    memset(logged, 0, sizeof logged); memset(weight, 0, sizeof weight); memset(near, 0, sizeof near);
}
void experts_report(void) { if (routes) fprintf(stderr, "experts: %.1f %% of the routes in VRAM, %ld trades in %d forwards\n", 100. * (double)hits / (double)routes, trades, forwards); }
void experts_hold(void) { holding = 1; traded = 0; } // the next forward is a held one
void experts_unhold(void) { // it never runs
    for (int i = 0; holding && i < traded; i++) near[trade[i].in] = 0, near[trade[i].out] = 1;
    trades -= holding ? traded : 0; holding = traded = 0;
}

static int lightest(int of) { // the card's, of the layers of one kind
    int at = -1;
    for (int l = 0; l < NL; l++) if (kind[l] == of) for (int k = l * 256; k < l * 256 + 256; k++) if (near[k] == 1 && (at < 0 || weight[k] < weight[at])) at = k;
    return at;
}
static uint64_t log_of(int forward) { return G.xlog + (uint64_t)(forward % LOGS) * LOG_ROWS * NL * 8; }
// Before a forward's layers: the trades that the routes of the forward before the last ask for (the last may still run;
// a log read too early only counts wrong)
void experts_start(void) {
    if (!on) return;
    const int f = forwards++, n = f > 1 ? logged[(f - 2) % LOGS] : 0;
    traded = 0; logged[f % LOGS] = 0;
    if (!n) return;
    static uint8_t log[LOG_ROWS][NL][8]; int miss[SWAPS], misses = 0;
    memcpy(log, host(log_of(f - 2)), (size_t)n * NL * 8);
    one *= 1.02f;
    if (one > 1e6f) { for (int k = 0; k < EXPERTS; k++) weight[k] /= one; one = 1; }
    for (int t = 0; t < n; t++) for (int l = 0; l < NL; l++) for (int i = 0; i < 8; i++) { const int k = l * 256 + log[t][l][i]; weight[k] += one; hits += near[k]; routes++; }
    const int most = n * STEP_SWAPS < SWAPS ? n * STEP_SWAPS : SWAPS;
    for (int t = 0; t < n; t++) for (int l = 0; l < NL; l++) for (int i = 0; i < 8; i++) { // the heaviest of those read over PCIe
        const int k = l * 256 + log[t][l][i]; int at = 0;
        if (near[k]) continue;
        while (at < misses && miss[at] != k) at++;
        if (at < misses) continue;
        for (at = misses; at > 0 && weight[miss[at - 1]] < weight[k]; at--) if (at < most) miss[at] = miss[at - 1];
        if (at < most) miss[at] = k, misses += misses < most;
    }
    for (int i = 0; i < misses; i++) {
        const int in = miss[i], out = lightest(kind[in / 256]);
        if (out < 0 || weight[in] <= weight[out] + 2 * one) continue;
        near[in] = 2; near[out] = 0; // 2: not to leave in the batch it comes with
        trade[traded].in = in; trade[traded++].out = out;
    }
    if (!traded) return;
    const uint64_t at = G.xjob + (uint64_t)(batch++ % BATCHES) * SWAPS * 9 * sizeof(Trade); static Trade job[SWAPS * 9]; uint32_t widest = 0;
    for (int i = 0; i < traded; i++) {
        const int in = trade[i].in, out = trade[i].out; const Layer *L = &Ls[in / 256]; const Ten *t[3] = {L->ge, L->ue, L->de};
        near[in] = 1;
        for (int k = 0; k < 3; k++) {
            uint64_t pl[3]; uint32_t bytes[3]; planes(t[k], 0, pl, bytes);
            for (int j = 0; j < 3; j++) {
                job[i * 9 + k * 3 + j] = (Trade){L->chunk + (uint64_t)(in % 256) * 72, Ls[out / 256].chunk + (uint64_t)(out % 256) * 72, bytes[j], (uint32_t)(k * 3 + j)};
                if (bytes[j] > widest) widest = bytes[j];
            }
        }
    }
    memcpy(host(at), job, sizeof *job * (size_t)traded * 9);
    RUN("experts_trade", (int)((widest + PIECE - 1) / PIECE), traded * 9, 128, .p = {at});
    RUN("experts_trade_rows", traded, 1, 32, .p = {at});
    trades += traded;
}
// Where layer l's routes go: a decode step's all stay until its end, one kernel logging them
uint64_t experts_routes(int l, int T) { return on && decoding && T <= LOG_ROWS && l < NL ? G.xpick + (uint64_t)l * LOG_ROWS * 36 : G.msel; }
static void logs(uint64_t from, int layers, int l, int T, int n) {
    const int f = forwards - 1;
    RUN("experts_log", n, layers, 32, .p = {from, log_of(f)}, .i = {LOG_ROWS * 9, NL, T - n, l});
    logged[f % LOGS] = n;
}
void experts_routed(int l, int T) { if (on && !decoding && l < NL) logs(G.msel, 1, l, T, T < LOG_ROWS ? T : LOG_ROWS); }
void experts_end(int T) { if (on && decoding && T <= LOG_ROWS) logs(G.xpick, NL, 0, T, T < STEP_ROWS ? T : STEP_ROWS); }
#endif
