// lisa-core: interface between the portable core and a GPU backend (src/metal on Apple Silicon).
#pragma once
#include <stddef.h>
#include <stdint.h>

// Kernel arguments: device addresses, integers and floats, passed by value with every dispatch.
typedef struct { uint64_t p[12]; int32_t i[12]; float f[4]; } A; // p10, p11: session stride and row table, set by go5

// Map the n weight files (host mappings) and allocate a zeroed scratch area of the given bytes; returns its device address.
uint64_t gpu_init(void *const *files, const size_t *sizes, int n, size_t scratch);
size_t gpu_max_buffer(void); // largest single allocation, which bounds the scratch area
uint64_t gpu_file(int f);    // device address of weight file f
void *gpu_host(uint64_t a);  // host view of a scratch address (unified memory)
// Run kernel fn specialized by the constants k (type, epilogue, rows, tokens, K split) on gx * gy groups of th threads.
// Dispatches of one submission run in order; bytes is the weight traffic, for the profile.
void gpu_run(const char *fn, const int k[5], A a, int gx, int gy, int th, long bytes);
void gpu_begin(void);        // open a submission
int gpu_submit(void);        // close and queue it; returns a ticket
void gpu_wait(int ticket);   // wait for a queued submission (the last four are tracked)
double gpu_time(int ticket); // seconds a finished submission ran on the GPU
void gpu_hold(void);         // close the submission without queuing it
int gpu_release(int run);    // queue the held submission (run: returns its ticket) or drop it; -1 when none is held
void gpu_report(int steps);  // with gpu_prof: GPU time per kernel and step
extern int gpu_prof;         // time every dispatch on its own
extern uint64_t gpu_indirect; // the next dispatch's grid from these 3 uints (a kernel wrote them), its x and y unused
