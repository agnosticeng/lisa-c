// lisa-text: what the engine's files share: the sessions, their picks, the draft cycles and their prices
// (each documented where it is defined).
#pragma once
#include "../models/qwen4/qwen4.h"
#include <TargetConditionals.h>

// On iOS a fatal error inside a call of the interface (the GPU refused in the background, memory) ends the engine, not the
// app: the call returns r, as does every later one. ENTRY(r) opens each function that uses the GPU; nested ones are the outer's.
#if TARGET_OS_IPHONE
int dead(void);  // the engine has ended; lisa_error says why
void died(void);
static inline void entry_end(jmp_buf **mine) { if (*mine && fatal_jmp == *mine) fatal_jmp = NULL; }
#define ENTRY(r) \
    if (dead()) return r; \
    jmp_buf entry_buf; __attribute__((cleanup(entry_end))) jmp_buf *entry_mine = fatal_jmp ? NULL : &entry_buf; \
    if (entry_mine) { if (setjmp(entry_buf)) { died(); return r; } fatal_jmp = &entry_buf; }
#else
#define ENTRY(r)
#endif

// sessions, MTP drafts per verify, most sessions in one decode forward (the kernels' lanes), most rows in one
enum { MAXS = GSES, DEPTH = 3, LANES = 8, VROWS = Q4_VROWS };
// A session. live: taken (lisa_session); fresh: its state is cleared at its first forward. draft: tokens[len + 1] and its
// q4_hm row hold a draft; acc, tries: decayed counts of draft index i accepted given every earlier index was. exact: its
// client picks (lisa_exact); until: no turn end at a position below it; upto: the length its client stops at; smp: its
// sampler (temperature 0: greedy). ver: the version of these, gver: the one the GPU's last picks followed; gpick: the
// pending pick is the GPU's, to be made again from its kept logits row lg (-1: none) if ver has moved since. next, ctx: an
// exact session's client picks inside the steps (lisa_choose), which may then draft.
extern struct Session { int live, fresh, len, draft, exact, lg, until, upto, gpick, ver, gver; lisa_sampler smp; float acc[DEPTH], tries[DEPTH]; lisa_next_fn *next; void *ctx; } S[MAXS];
// A step without drafts encodes the next one and holds it: the next lisa_decode of the same sessions queues it at once,
// so the GPU does not wait for its encoding; any other use of the GPU drops it first.
extern struct Held { int on, n, s[MAXS], len[MAXS]; } nx;

// lisa.c
extern int lg_ticket, ns, mtp;
static inline int drafts(void) { return model->mtp && q4_block; } // the model's MTP block is there
int fail(const char *f, ...);
int session_ok(int s);        // a live session, or a failure
void drop(void);
void lg_none(void);
void settle(void);
void unfresh(int s);
int sampled(int s);
void sampler(int s);

// cycle.c: DFlash2 cycles of n sessions (cycle), planned and run
int cycle_fits(int n, const int *sess);
int cycle(int n, const int *sess, int *out, int *nout);
// What a checks build prints of the cycles; nothing elsewhere. A cycle's sessions, rows, cap, expected tokens, price,
// its submissions, and its times: called, the GPU free, the trees encoded, the verify encoded, the verify done.
struct Cycle { int n, total, cap, ahead, trees, verify, tail; const int *sess, *rows, *kept; double expect, price, t[5]; };
#ifdef LISA_CHECKS
void cycle_start(void);
void cycle_log(const struct Cycle *c);
void cycle_clear(void);
#else
static inline void cycle_start(void) {}
static inline void cycle_log(const struct Cycle *c) { (void)c; }
static inline void cycle_clear(void) {}
#endif

// accept.c
uint64_t mix64(uint64_t z);
void accept_reset(void); // the model and the rates as at the start
double lookup_rate(int sampled, int match, int depth, int agreement);
const float *estimates(int s);
void observe_labels(int s, int lane);

// steps.c: a step's lane caps (a draft's block, a lane's most rows)
enum { NARROW = Q4_DBLOCK, WIDE = Q4_VROWS };
extern struct Forced { int rows, cap, warm; } forced; // the measurement's step, or 0; warm: the start's warmup runs
extern double history_cost;
double step_price(int n, int rows, int cap);
void chances_reset(int s);
void chances_keep(int s, int lane);
double choose_rows(int n, const int *sess, int *rows);
void observe_wall(int n, int total, int cap, double passes, double ms);
int measure_steps(const char *model, const char *draft);
void steps_reset(void); // no tables, no chances: as at the start
void decode_reset(void); // no step walls measured (decode.c)
void untimed(void); // other work follows the last step: its wall is not measured
void prompt_reset(void); // no state captured (prompt.c)
