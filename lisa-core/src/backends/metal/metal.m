// lisa-core Metal backend: one way to run a kernel, pipelines built at their first use, all memory in one residency set.
#import <Metal/Metal.h>
#include "../../core/checks.h"
#include "../../core/gpu.h"
#include "../../core/util.h"
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <compression.h>
#endif
#include <stdatomic.h>

static id<MTLDevice> dev; static id<MTLCommandQueue> queue; static id<MTLFence> fence;
static _Noreturn void fail(const char *what, NSError *e) { fatal("%s: %s", what, e ? e.description.UTF8String : "failed"); }
static MTLSize size3(int x, int y, int z) { return MTLSizeMake((NSUInteger)x, (NSUInteger)y, (NSUInteger)z); }

// The kernels' Metal sources, embedded by make (tools/kpack.c: the size as 8 little-endian bytes, then an LZMA stream)
// and compiled at run time, a library a unit, at the first use of one of its kernels, so that a unit nothing uses is
// never compiled. Apple's shader cache keeps compiled libraries across runs. The bundle: each file as "\1name", the
// numbers of the headers it needs in order, each the character '!' + its place in the bundle, a line break, its text.
static const _Alignas(8) uint8_t k_lz[] = {
#embed KERNELS // the engine's bundle, which its Makefile names
};
static const char *k_file[96]; static int nfile;
static void bundle_load(void) { // libcompression opened at run time, so that nothing more links (iOS: linked)
    const uint64_t n = *(const uint64_t *)k_lz;
#if TARGET_OS_IPHONE
    size_t (*decode)(void *, size_t, const void *, size_t, void *, int) = (void *)compression_decode_buffer;
#else
    void *lib = dlopen("/usr/lib/libcompression.dylib", RTLD_LAZY);
    size_t (*decode)(void *, size_t, const void *, size_t, void *, int) = lib ? dlsym(lib, "compression_decode_buffer") : NULL;
#endif
    char *s = malloc(n + 1);
    if (!decode || decode(s, n, k_lz + 8, sizeof k_lz - 8, NULL, 0x306 /* COMPRESSION_LZMA */) != n) fail("the kernels' sources", nil);
    s[n] = 0;
    for (char *p = s; (p = strchr(p, 1)); p++) { *p = 0; k_file[nfile++] = p + 1; } // a file ends where the next begins
}
// The unit of a kernel of Splash's by its name's prefix (the first match); any other is lisa's, in the file that defines it
static const struct { const char *prefix, *unit; } units[] = {
    {"gguf_prefill_", "linear/gguf_linear"}, {"gguf_column_", "linear/linear_gguf_column"}, {"gguf_matrix_", "linear/linear_gguf_matrix"},
    {"gguf_float_", "linear/gguf_float"}, {"moe_expert_gguf_", "experts/moe_gguf"}, {"moe_", "experts/moe"},
    {"hyper_connection_", "model/hyper_connection"}, {"block_indexer_", "attention/block_indexer"}, {"attention_q8_qkv", "attention/attention_qkv"},
    {"attention_q8_commit", "attention/kv_path_commit"}, {"attention_", "attention/sparse_attention"}, {"verify_gdn_", "recurrent/gdn_decode"},
    {"prefill_gdn_", "recurrent/gdn_prefill"}, {"rope_", "attention/rope"}, {"dense_attention_", "vision/dense_attention"}, {"dense_linear_", "vision/dense_linear"}, {"norm_layer", "vision/layer_norm"}, {"state_", "recurrent/state_codec"}, {"ngram_", "model/ngram_embedding"}};
double gpu_compile_s;
static id<MTLLibrary> library(const char *fn) {
    static struct { char key[96]; id<MTLLibrary> lib; } libs[48]; static int nlibs;
    if (!nfile) bundle_load();
    const char *unit = NULL, *file = NULL; char sig[64], k[96];
    NSDictionary *macros = nil;
    for (size_t i = 0; i < sizeof units / sizeof *units && !unit; i++) if (!strncmp(fn, units[i].prefix, strlen(units[i].prefix))) unit = units[i].unit;
    snprintf(sig, sizeof sig, "kernel void %s(", fn);
    for (int i = 0; i < nfile && !file; i++) if (unit ? !strncmp(k_file[i], unit, strlen(unit)) && k_file[i][strlen(unit)] == ' ' : strstr(k_file[i], sig) != NULL) file = k_file[i];
    if (!file) fail(fn, nil);
    snprintf(k, sizeof k, "%.*s", (int)strcspn(file, " "), file);
    if (unit == units[0].unit) { // the prefill tile is built a format a library (LISA_FMT_F, LISA_FMT_f), gguf_prefill_u apart
        const char *f = fn + strlen(units[0].prefix); const int n = (int)strcspn(f, "_");
        NSString *name = [[NSString alloc] initWithBytes:f length:(NSUInteger)n encoding:NSUTF8StringEncoding];
        macros = f[n] ? @{@"LISA_FMT_F": [@"Fmt" stringByAppendingString:name.uppercaseString], @"LISA_FMT_f": name} : @{@"LISA_FMT_NONE": @"1"};
        snprintf(k, sizeof k, "%s %.*s", unit, n, f);
    }
    for (int i = 0; i < nlibs; i++) if (!strcmp(libs[i].key, k)) return libs[i].lib;
    const double t0 = now();
    NSMutableString *src = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"]; NSError *e;
    for (const char *h = strchr(file, ' ') + 1; *h != '\n'; h++) [src appendFormat:@"%s", strchr(k_file[*h - '!'], '\n') + 1];
    [src appendFormat:@"%s", strchr(file, '\n') + 1];
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0; o.mathMode = MTLMathModeFast; o.preprocessorMacros = macros;
    id<MTLLibrary> l = [dev newLibraryWithSource:src options:o error:&e];
    if (!l || nlibs == 48) fail(k, e);
    strcpy(libs[nlibs].key, k); libs[nlibs++].lib = l;
    gpu_compile_s += now() - t0;
    return l;
}
// Pipelines by key, through a hash table of indexes (Splash resolves its pipelines through a hash map); with
// checks.prof, the key's GPU time and dispatches.
static struct Pipe { char key[96]; id<MTLComputePipelineState> p; double t; int n; } pipes[512];
static struct Pipe *pipeline(const char *k) {
    static short at[2048]; static int npipes;
    uint32_t h = 2166136261u;
    for (const char *c = k; *c; c++) h = (h ^ (uint8_t)*c) * 16777619u;
    for (; at[h &= 2047]; h++) if (!strcmp(pipes[at[h] - 1].key, k)) return &pipes[at[h] - 1];
    char fn[96]; const char *c = k + strcspn(k, " ");
    snprintf(fn, sizeof fn, "%.*s", (int)(c - k), k);
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new]; NSError *e;
    for (NSUInteger i = 0; *c; i++) { const unsigned v = (unsigned)strtoul(c, (char **)&c, 10); [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:i]; }
    id<MTLFunction> f = [library(fn) newFunctionWithName:@(fn) constantValues:cv error:&e];
    struct Pipe *p = &pipes[npipes];
    if (npipes == 512 || !f || !(p->p = [dev newComputePipelineStateWithFunction:f error:&e])) fail(k, e);
    strcpy(p->key, k); at[h] = (short)++npipes;
    return p;
}

// The GPU's cores (Splash's DeviceCapabilities::plannedGpuCores: the IORegistry's gpu-core-count of the AGX
// accelerator), IOKit opened at run time so that nothing more links. iOS keeps the registry from apps: an iPhone Pro's 6.
int gpu_cores(void) {
#if TARGET_OS_IPHONE
    return 6;
#else
    static int cores;
    if (cores) return cores;
    cores = 40;
    void *io = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
    if (!io) return cores;
    CFMutableDictionaryRef (*matching)(const char *) = dlsym(io, "IOServiceMatching");
    unsigned (*first)(unsigned, CFDictionaryRef) = dlsym(io, "IOServiceGetMatchingService");
    CFTypeRef (*prop)(unsigned, CFStringRef, CFAllocatorRef, unsigned) = dlsym(io, "IORegistryEntryCreateCFProperty");
    const unsigned gpu = first(0, matching("AGXAccelerator"));
    NSNumber *v = gpu ? CFBridgingRelease(prop(gpu, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0)) : nil;
    if (v.intValue > 0) cores = v.intValue;
    return cores;
#endif
}

// Memory: the scratch first, then the weight files, then the extents; used: those every encoder declares.
typedef struct { uint64_t at, len; char *host; } Mem;
static id<MTLBuffer> bufs[4356], used[260]; static Mem mem[4356]; static int nmem, nused;
static id<MTLResidencySet> res;
static int put(int m, id<MTLBuffer> b, int every) {
    if (!b || (every && nused == 260)) return 0;
    @autoreleasepool { // Metal hands the buffer out autoreleased here: a pool of the caller's thread would keep it
        bufs[m] = b; mem[m] = (Mem){b.gpuAddress, b.length, b.contents};
        if (every) used[nused++] = b;
        [res addAllocation:b]; [res commit];
    }
    return 1;
}
static int add(id<MTLBuffer> b, int every) {
    if (nmem == 4356 || !put(nmem, b, every)) return 0;
    nmem++;
    return 1;
}
static int find(uint64_t a) {
    for (int i = 0; i < nmem; i++) if (a - mem[i].at < mem[i].len) return i;
    fatal("device address %llx in no buffer", (unsigned long long)a);
}
enum { SHARED = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked };
// The decode matrix tile writes outside its bounds on Apple9 GPUs (M3, M4, A17 Pro: wrong numbers), where Splash runs no
// plan of it (LinearGguf.cpp addGgufMatrix). On iOS no family runs it: only an A17 Pro has been measured.
int gpu_matrix(void) {
#if TARGET_OS_IPHONE
    return 0;
#else
    static int runs = -1;
    if (runs < 0) runs = [dev supportsFamily:MTLGPUFamilyApple10];
    return runs;
#endif
}
size_t gpu_max_buffer(void) {
    if (!dev) dev = MTLCreateSystemDefaultDevice();
#if TARGET_OS_SIMULATOR
    fatal("the engine needs Metal 4, which the simulator does not have: run on a device");
#elif TARGET_OS_IPHONE
    if (![dev supportsFamily:MTLGPUFamilyApple9]) fatal("the engine needs an A17 Pro, A18 or M3 chip or later"); // Splash's least
#endif
    if (checks.ram) return ((size_t)checks.ram << 30) / 8 * 5;
    return dev.maxBufferLength;
}
size_t gpu_room(void) { gpu_max_buffer(); return checks.ram ? ((size_t)checks.ram << 30) / 4 * 3 : dev.recommendedMaxWorkingSetSize; }
void *gpu_host(uint64_t a) { return mem[0].host + (a - mem[0].at); }
uint64_t gpu_file(int f) { if (!mem[1 + f].len) fatal("weight file %d is no longer in GPU memory", f); return mem[1 + f].at; }
static int kept; // the scratch's and the weight files' places, which stay theirs
static void forget(int m) {
    if (!mem[m].len) return;
    @autoreleasepool { [res removeAllocation:bufs[m]]; [res commit]; }
    for (int i = 0; i < nused; i++) if (used[i] == bufs[m]) { used[i] = used[--nused]; used[nused] = nil; break; }
    bufs[m] = nil; mem[m].len = 0;
    while (nmem > kept && !mem[nmem - 1].len) nmem--; // their places are free again
}
void gpu_file_drop(int f) { forget(1 + f); } // its pages stay in the page cache, which the system may reclaim; they are no longer wired
static id<MTLBuffer> mapped(void *map, size_t size) { return [dev newBufferWithBytesNoCopy:map length:size options:SHARED deallocator:nil]; }
void gpu_file_back(int f, void *map, size_t size) { if (!mem[1 + f].len && !put(1 + f, mapped(map, size), 1)) fatal("weight file %d does not fit a GPU buffer", f); }
uint64_t gpu_mapped(const void *at, size_t bytes) { // whole pages around them; the mapping stays
    const uint64_t from = (uint64_t)at & ~16383ull, end = ((uint64_t)at + bytes + 16383) & ~16383ull;
    return add(mapped((void *)from, end - from), 1) ? mem[nmem - 1].at + ((uint64_t)at - from) : 0;
}
uint64_t gpu_scratch(size_t bytes) { forget(0); return bytes && put(0, [dev newBufferWithLength:bytes options:SHARED], 1) ? mem[0].at : 0; }
void gpu_drop(uint64_t a) { forget(find(a)); }
uint64_t gpu_extent(size_t bytes, void **h, int every) {
    if (!add([dev newBufferWithLength:bytes options:SHARED], every)) return 0;
    *h = mem[nmem - 1].host;
    return mem[nmem - 1].at;
}

// Residency as Splash keeps it (metal/Residency.hpp): a request holds the set wired only about two seconds, so a
// heartbeat requests it every 500 ms while a command ran in the last RES_KEEP seconds; then it ends residency, which
// Metal applies at its next GPU operation: one dispatch of rkick on a queue of its own. A command after a lapse requests
// it again at once (gpu_begin). Without the heartbeat a request after a few idle seconds waited ~0.4 s for the memory.
enum { RES_KEEP = 600 };
static id<MTLCommandQueue> kickq; static id<MTLBuffer> kickb; static id<MTLComputePipelineState> kick;
static dispatch_queue_t resq; static dispatch_source_t beat;
static _Atomic double res_last; static _Atomic int res_held;
static void res_beat(void) {
    if (now() - res_last < RES_KEEP) { [res requestResidency]; return; }
    res_held = 0;
    dispatch_source_set_timer(beat, DISPATCH_TIME_FOREVER, 0, 0);
    [res endResidency];
    @autoreleasepool {
        id<MTLCommandBuffer> c = [kickq commandBuffer]; id<MTLComputeCommandEncoder> k = [c computeCommandEncoder];
        [k setComputePipelineState:kick]; [k setBuffer:kickb offset:0 atIndex:0];
        [k dispatchThreadgroups:size3(1, 1, 1) threadsPerThreadgroup:size3(1, 1, 1)]; [k endEncoding]; [c commit];
    }
}
static void res_use(void) {
    res_last = now();
    if (atomic_exchange(&res_held, 1)) return;
    dispatch_async(resq, ^{
        [res requestResidency];
        dispatch_source_set_timer(beat, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC), 500 * NSEC_PER_MSEC, 50 * NSEC_PER_MSEC);
    });
}
uint64_t gpu_init(void *const *files, const size_t *sizes, int n, size_t scratch) {
    NSError *e;
    gpu_max_buffer();
    if (!queue) { // once: a gpu_reset keeps them for the next
        queue = [dev newCommandQueue]; fence = [dev newFence];
        res = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e]; // never attached to the queue (Splash): each encoder uses what it binds
        kickq = [dev newCommandQueue]; kickb = [dev newBufferWithLength:4 options:MTLResourceStorageModePrivate]; kick = pipeline("rkick")->p;
        resq = dispatch_queue_create("lisa.residency", DISPATCH_QUEUE_SERIAL);
        beat = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, resq);
        dispatch_source_set_event_handler(beat, ^{ res_beat(); });
        dispatch_activate(beat);
    }
    if (!add([dev newBufferWithLength:scratch options:SHARED], 1)) fatal("cannot allocate %.1f GiB of GPU memory", scratch / 1073741824.0);
    for (int f = 0; f < n; f++) if (!files[f]) nmem++; else if (!add(mapped(files[f], sizes[f]), 1)) fatal("weight file %d does not fit a GPU buffer", f);
    kept = nmem;
    return mem[0].at;
}

// Submissions. An open one, a held one at most, and the last eight queued; each open or held with its precommit jobs.
typedef struct { void (*fn)(void *); void *ctx; int after; } Job;
static struct { Job job[32]; int n; } jobs, hjobs;
static id<MTLCommandBuffer> cur, held, sub[8]; static id<MTLComputeCommandEncoder> enc; static int nsub;
void gpu_begin(void) {
    res_use();
    @autoreleasepool { // Metal hands both out autoreleased: a pool of the caller's thread would keep them, and what they bound, until it drains
        cur = [queue commandBufferWithUnretainedReferences];
        enc = [cur computeCommandEncoder]; // serial, as Splash encodes: each dispatch sees what the ones before it wrote
    }
    [enc useResources:used count:(NSUInteger)nused usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [enc waitForFence:fence];
}
void gpu_reach(uint64_t a) { [enc useResource:bufs[find(a)] usage:MTLResourceUsageRead | MTLResourceUsageWrite]; }
void gpu_precommit(void (*fn)(void *), void *ctx, int after) {
    if (jobs.n == 32) fatal("too many precommit jobs in one submission");
    jobs.job[jobs.n++] = (Job){fn, ctx, after};
}
static void end(void) { [enc updateFence:fence]; [enc endEncoding]; enc = nil; }
// Every submission up to t done, each looked at once: a failed one (out of memory, a hang) leaves its results unwritten,
// and everything after it would compute on them.
static int seen;
void gpu_wait(int t) {
    for (; seen <= t; seen++) {
        id<MTLCommandBuffer> c = sub[seen & 7];
        [c waitUntilCompleted];
        if (c.status == MTLCommandBufferStatusError) fail("a GPU command", c.error);
    }
}
static int enqueue(id<MTLCommandBuffer> c, const Job *j, int n) {
    if (nsub >= 8) gpu_wait(nsub - 8); // the one whose place it takes
    for (; n--; j++) { if (j->after < 0) gpu_idle(); else gpu_wait(j->after); j->fn(j->ctx); }
    [c commit]; sub[nsub & 7] = c;
    return nsub++;
}
int gpu_submit(void) { end(); const int n = jobs.n; jobs.n = 0; return enqueue(cur, jobs.job, n); }
void gpu_hold(void) { end(); held = cur; hjobs = jobs; jobs.n = 0; }
int gpu_release(int run) {
    id<MTLCommandBuffer> c = held; held = nil;
    return c && run ? enqueue(c, hjobs.job, hjobs.n) : -1;
}
void gpu_idle(void) { if (nsub) gpu_wait(nsub - 1); }
void gpu_reset(void) {
    if (!queue) return;
    held = nil; hjobs.n = jobs.n = 0;
    if (enc) [enc endEncoding]; // a submission a failure left open: never queued
    enc = nil; cur = nil;
    for (; seen < nsub; seen++) [sub[seen & 7] waitUntilCompleted]; // a failed one is no failure of this
    for (int i = 0; i < 8; i++) sub[i] = nil;
    @autoreleasepool {
        for (int m = 0; m < nmem; m++) if (mem[m].len) [res removeAllocation:bufs[m]];
        [res commit];
    }
    for (int m = 0; m < nmem; m++) bufs[m] = nil, mem[m] = (Mem){0};
    for (int i = 0; i < nused; i++) used[i] = nil;
    nmem = nused = kept = 0;
    dispatch_sync(resq, ^{ // the heartbeat stops; the next gpu_begin requests residency again
        res_held = 0;
        dispatch_source_set_timer(beat, DISPATCH_TIME_FOREVER, 0, 0);
        [res endResidency];
    });
}
int gpu_last(void) { return nsub - 1; }
void gpu_span(int t, double *start, double *e) { *start = sub[t & 7].GPUStartTime; *e = sub[t & 7].GPUEndTime; }
double gpu_time(int t) { double a, b; gpu_span(t, &a, &b); return b - a; }

// The checks of a dispatch: with checks.prof it runs as a submission of its own, timed; with checks.dlist a line in that
// file (Splash's decode-profile --dispatch-list): its key, grid and threads, its GPU time in us when timed
static void dispatch_check(struct Pipe *p, Grid g) {
    static FILE *f;
    double s = 0;
    if (checks.prof) { const int t = gpu_submit(); gpu_wait(t); s = gpu_time(t); gpu_begin(); p->t += s; p->n++; }
    if (!checks.dlist || (!f && !(f = fopen(checks.dlist, "w")))) return;
    fprintf(f, "%s %dx%dx%d %d", p->key, g.x, g.y, g.z, g.th); fprintf(f, checks.prof ? " %.2f\n" : "\n", s * 1e6); fflush(f);
}
uint64_t gpu_indirect;
void gpu_run(const char *k, const uint64_t *b, int nb, const void *par, size_t plen, Grid g) {
    struct Pipe *p = pipeline(k);
    int at = nb;
    [enc setComputePipelineState:p->p];
    for (int j = 0; j < nb; j++) {
        if (!b[j]) { if (at == nb) at = j; continue; }
        const int m = find(b[j]);
        [enc setBuffer:bufs[m] offset:b[j] - mem[m].at atIndex:(NSUInteger)j];
    }
    [enc setBytes:par length:plen atIndex:(NSUInteger)at];
    if (gpu_indirect) [enc dispatchThreadgroupsWithIndirectBuffer:bufs[0] indirectBufferOffset:gpu_indirect - mem[0].at threadsPerThreadgroup:size3(g.th, 1, 1)];
    else [enc dispatchThreadgroups:size3(g.x, g.y, g.z) threadsPerThreadgroup:size3(g.th, 1, 1)];
    gpu_indirect = 0;
    if (checks.prof || checks.dlist) dispatch_check(p, g);
}
void gpu_report(int steps) { // steps 0: reset only
    double all = 0;
    for (struct Pipe *p = pipes; p < pipes + 512; p++) all += p->t;
    for (struct Pipe *p = pipes; p < pipes + 512; p++) {
        if (steps && p->n) fprintf(stderr, "%-24s %6d calls %8.3f ms/step %5.1f%%\n", p->key, p->n / steps, p->t * 1e3 / steps, 100 * p->t / all);
        p->t = p->n = 0;
    }
    if (steps) fprintf(stderr, "sum %.3f ms/step\n", all * 1e3 / steps);
}
