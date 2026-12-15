// lisa-core: what the engine's files share: the sessions, their picks, the draft cycles and their prices
// (each documented where it is defined).
#pragma once
#include "../models/qwen4/qwen4.h"

// sessions, MTP drafts per verify, most sessions in one decode forward (the kernels' lanes), most rows in one
enum { MAXS = 64, DEPTH = 3, LANES = 8, VROWS = Q4_VROWS };
// draft: tokens[len + 1] and the session's q4_hm row hold a draft; acc, tries: decayed counts of draft index i accepted
// given every earlier index was
// until: no turn end at a position below it; smp: the session's sampler (temperature 0: greedy); ver: the version of
// until and smp, gver: the version the GPU's last picks followed; gpick: the pending pick is the GPU's, to be made
// again from the kept logits if ver has moved since; upto: the length the session's client stops at (lisa_max_len)
extern struct Session { int live, fresh, len, draft, exact, lg, until, upto, gpick, ver, gver; lisa_sampler smp; float acc[DEPTH], tries[DEPTH]; } S[MAXS]; // lg: logits row, -1 none
// A step without drafts encodes the next one and holds it: the next lisa_decode of the same sessions queues it at once,
// so the GPU does not wait for its encoding; any other use of the GPU drops it first.
extern struct Held { int on, n, s[MAXS], len[MAXS]; } nx;

// Snapshots: a header (magic, the model identity, the length, the draft flag and the acceptance statistics), then the
// session's memory for its tokens (q4_snapshot), whose first part is the tokens themselves.
typedef struct { char magic[8], id[120]; int len, draft; float acc[DEPTH], tries[DEPTH]; } Snap;

// a step's lane caps (a draft's block, a lane's most rows), the measurement's replays, a table's most points
enum { SC_NARROW = 8, SC_WIDE = Q4_VROWS, SC_REPLAYS = 3, SC_MAXP = 40 };

// lisa.c
extern int lg_ticket;
extern int ns, mtp;
int fail(const char *f, ...);
void drop(void);
void lg_none(void);
void settle(void);
void unfresh(int s);

// sample.c
int sampled(int s);
void smp_gpu(int s);
void no_end(int s, int pos, int *tok, int row);
uint64_t mix64(uint64_t z);
int sample_at(int s, int pos, int row);

// dflash.c
void dstat_clear(void);
extern int dd_last;
int dflash_gpu(int n, const int *sess, int *out, int *nout, double t);
int dflash(int s, int *out, int *nout);

// accept.c
int lk_dbucket(int d);
int lk_lbucket(int m);
const float *dcal_rates(int s);
const float *dcal(int s);
void dobserve(int s, int lane);

// steps.c
extern int sc_on[LANES + 1];
extern double sc_k;
extern int sc_forced, sc_fcap;
extern int sc_warm;
int passes_of(int rows);
double sc_price(int n, int rows, int cap);
void dch_reset(int s);
void dkeep(int s, int lane);
int choose_rows(int s, int left, double *expect);
void sc_observe(int n, int total, int cap, double passes, double ms);
double choose_lanes(int n, const int *sess, int *rows);
int sc_measure(const char *model, const char *draft);
