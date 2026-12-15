// lisa-core: interface between the portable core and a GPU backend (src/metal on Apple Silicon).
#pragma once
#include <stddef.h>
#include <stdint.h>

// Kernel arguments: device addresses, integers and floats, passed by value with every dispatch.
typedef struct { uint64_t p[12]; int32_t i[12]; float f[4]; } A; // p10, p11: session stride and row table, set by dispatch (ops.c)

// Map the n weight files (host mappings) and allocate a zeroed scratch area of the given bytes; returns its device address.
uint64_t gpu_init(void *const *files, const size_t *sizes, int n, size_t scratch);
size_t gpu_max_buffer(void); // largest single allocation, which bounds the scratch area
uint64_t gpu_file(int f);    // device address of weight file f
void gpu_file_drop(int f);   // weight file f leaves the GPU's memory (the GPU idle): nothing reads it any more
uint64_t gpu_extent(size_t bytes, void **host); // more resident memory, past the scratch, which every encoder declares
// the same, declared only by the encoders that reach it (gpu_reach), as Splash's encoders declare only what their
// dispatches reach (EncoderResidency): a cached state's slot
uint64_t gpu_extent_reached(size_t bytes, void **host);
void gpu_reach(uint64_t a); // the current encoder declares the extent holding address a
int gpu_cores(void); // the GPU's cores, 0 if unknown
void *gpu_host(uint64_t a);  // host view of a scratch address (unified memory)
// Run lisa's kernel fn specialized by the GGUF type ty on gx * gy groups of th threads.
// Dispatches of one submission run in order; bytes is the weight traffic, for the profile.
void gpu_run(const char *fn, int ty, A a, int gx, int gy, int th, long bytes);
// Run Splash's kernel fn: function constants fc, buffer i bound at address b[i] (0: none), the parameters par at index pidx
void gpu_sp(const char *fn, const unsigned *fc, int nfc, const uint64_t *b, int nb, const void *par, int plen, int pidx, int gx, int gy, int gz, int th, long bytes);
void gpu_begin(void);        // open a submission
int gpu_submit(void);        // close and queue it; returns a ticket
// Host work the open submission needs done before it is queued: fn(ctx) runs when it is (gpu_submit, or gpu_release of
// a held one), after every earlier submission has completed, so that it reads what they wrote; dropped with a held
// submission that is dropped. ctx must outlive the submission.
void gpu_precommit(void (*fn)(void *), void *ctx);
void gpu_idle(void);         // wait for the last submission (the queue runs in order)
int gpu_last(void);          // the last submission's ticket
void gpu_span(int ticket, double *start, double *end); // a completed submission's GPU start and end (one of the last eight)
void gpu_wait(int ticket);   // wait for a queued submission (the last eight are tracked)
void gpu_pre_after(int ticket); // the open submission's precommit jobs wait for this one, not for the last
double gpu_time(int ticket); // seconds a finished submission ran on the GPU
void gpu_hold(void);         // close the submission without queuing it
int gpu_release(int run);    // queue the held submission (run: returns its ticket) or drop it; -1 when none is held
void gpu_report(int steps);  // with gpu_prof: GPU time per kernel and step
extern int gpu_prof;         // time every dispatch on its own
extern double gpu_compile_s;  // seconds spent compiling kernel libraries (at their first dispatch)
extern uint64_t gpu_indirect; // the next dispatch's grid from these 3 uints (a kernel wrote them), its x and y unused
