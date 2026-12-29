// lisa-core: interface between the portable core and a GPU backend (src/backends: metal on Apple Silicon, hsa for AMD cards on Linux).
#pragma once
#include <stddef.h>
#include <stdint.h>

// One shared buffer holds the scratch area and the sessions; weight files and later extents are buffers of their own.
// Everything is addressed by device address.
size_t gpu_max_buffer(void); // largest single allocation, which bounds the scratch area
size_t gpu_room(void);       // the memory the system lets the GPU hold (macOS: iogpu.wired_limit_mb, else a share of the RAM)
int gpu_cores(void);         // the GPU's cores (40 when unknown)
int gpu_matrix(void);        // whether it runs the decode matrix tile (gguf_matrix_*)
// Map the n weight files (host mappings; NULL: later, by gpu_file_back) and allocate a zeroed scratch area of the given bytes; returns its device address.
uint64_t gpu_init(void *const *files, const size_t *sizes, int n, size_t scratch);
// Every buffer given back, for another gpu_init: the scratch, the weight files and the extents leave the GPU's memory
// (the queue waited for, a held submission dropped). The device, its queue and the compiled kernels stay.
void gpu_reset(void);
void *gpu_host(uint64_t a);  // host view of a scratch address (unified memory)
uint64_t gpu_file(int f);    // device address of weight file f
void gpu_file_drop(int f);   // weight file f leaves the GPU's memory (the GPU idle): nothing reads it any more
void gpu_file_back(int f, void *map, size_t size); // and comes back, at another address
uint64_t gpu_mapped(const void *at, size_t bytes); // part of a weight file that stays in the GPU's memory without the rest; 0 if refused
uint64_t gpu_scratch(size_t bytes); // another zeroed scratch area in place of the last (the GPU idle); its address, 0 if refused. 0 bytes: none
// More resident memory, past the scratch; 0 if the device refuses. Every encoder declares it (every), or only those that
// reach it (gpu_reach), as Splash's encoders declare only what their dispatches reach (EncoderResidency).
uint64_t gpu_extent(size_t bytes, void **host, int every);
#ifdef __linux__
size_t gpu_near_room(void); // what the card's own memory still takes, the first that gpu_extent gives
#endif
void gpu_reach(uint64_t a);
uint64_t gpu_far(size_t bytes, void **host); // an extent in the machine's memory, for what the card reads little of (HSA alone)
void gpu_read(void *to, uint64_t from, size_t bytes); // the card's memory, once written, into a gpu_far's, at PCIe's speed: the processor reads it hundreds of times slower (HSA alone)
int gpu_near(uint64_t a);    // whether an address is in the card's own memory (HSA alone: a Mac has one memory)
void gpu_drop(uint64_t a);   // an extent given back (the GPU idle)

// Run a kernel. key: its name, then its function constants (unsigned, in order), separated by blanks; the pipeline is
// built at the key's first use. Buffer i is bound at device address b[i]; the parameters (par, plen bytes) go where an
// address is 0, else after the last. g: the grid in threadgroups and the threads of each. Dispatches of one submission
// run in order. gpu_indirect, when set, gives the grid of the next dispatch: 3 uints a kernel wrote.
typedef struct { int x, y, z, th; } Grid;
void gpu_run(const char *key, const uint64_t *b, int nb, const void *par, size_t plen, Grid g);
extern uint64_t gpu_indirect;

// Submissions: opened, then closed and queued (its ticket returned), or held and later queued or dropped. The last eight
// are tracked.
void gpu_begin(void);
int gpu_submit(void);
void gpu_hold(void);         // close the submission without queuing it
int gpu_release(int run);    // queue the held submission (run: returns its ticket) or drop it; -1 when none is held
// Host work the open submission needs done before it is queued: fn(ctx) runs then, once submission `after` (-1: every
// earlier one) has completed, so that it reads what they wrote; dropped with a held submission that is dropped. ctx must
// outlive the submission.
void gpu_precommit(void (*fn)(void *), void *ctx, int after);
void gpu_wait(int ticket);
void gpu_idle(void);         // wait for the last submission (the queue runs in order)
int gpu_last(void);          // the last submission's ticket
void gpu_span(int ticket, double *start, double *end); // a completed submission's GPU start and end
double gpu_time(int ticket); // seconds it ran
void gpu_report(int steps);  // with checks.prof: GPU time per kernel and step
extern double gpu_compile_s; // seconds spent compiling kernel libraries (at their first dispatch)
