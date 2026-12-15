// lisa-core Metal backend: bindless dispatch of the embedded kernels, all memory in one residency set.
#import <Metal/Metal.h>
#include "../core/checks.h"
#include "../core/gpu.h"
#include <dlfcn.h>

// The kernels' Metal sources, embedded by make (build/kernels.src: each file as "\1path\n" then its text; stripped of
// comments and blanks and compressed as raw DEFLATE by tools/kpack.c: its size as 8 little-endian bytes, then the stream) and
// compiled at run time: a library a source unit, built at the first dispatch of one of its kernels, so a kernel nothing
// dispatches is never compiled. Apple's shader cache keeps compiled libraries across runs.
__asm__(".section __TEXT,__const\n.globl _k_lz\n_k_lz:\n.incbin \"build/kernels.deflate\"\n.globl _k_lz_end\n_k_lz_end:\n.text\n");
extern const uint8_t k_lz[], k_lz_end[];
static char *k_src; // the bundle, decompressed at the first library (libcompression opened at run time, as IOKit is)

int gpu_prof;
uint64_t gpu_indirect;
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static id<MTLFence> fence;
static id<MTLComputeCommandEncoder> enc; static id<MTLCommandBuffer> cur, sub[8], held; static int nsub;
static id<MTLBuffer> fbuf[4], sbuf;
static struct { char k[96]; id<MTLComputePipelineState> p; double t; long b; int n; } ps[512]; static int nps;
// Pipelines by key: a hash table of indexes into ps (Splash resolves its pipelines through a hash map)
static short pix[2048];
static int pfind(const char *key) {
    uint32_t h = 2166136261u; for (const char *c = key; *c; c++) h = (h ^ (uint8_t)*c) * 16777619u;
    for (uint32_t j = h & 2047;; j = (j + 1) & 2047) {
        if (!pix[j]) { pix[j] = (short)(nps + 1); return -1 - (int)j; }
        if (!strcmp(ps[pix[j] - 1].k, key)) return pix[j] - 1;
    }
}

// Residency as Splash keeps it (metal/Residency.hpp): a request holds the set wired only about two seconds, so a
// heartbeat requests it every 500 ms while a command ran in the last RES_KEEP seconds; then it ends residency, which
// Metal applies at its next GPU operation: one dispatch of rkick on a queue of its own. A command after a lapse requests
// it again at once (gpu_begin). Without the heartbeat a request after a few idle seconds waited ~0.4 s for the memory.
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include <time.h>
enum { RES_KEEP = 600 };
static id<MTLResidencySet> res; static id<MTLCommandQueue> kickq; static id<MTLBuffer> kickb; static id<MTLComputePipelineState> kick;
static dispatch_queue_t resq; static dispatch_source_t beat;
static _Atomic uint64_t res_last; static _Atomic int res_held;
static void res_beat(void) {
    if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - atomic_load(&res_last) < (uint64_t)RES_KEEP * 1000000000ull) { [res requestResidency]; return; }
    atomic_store(&res_held, 0);
    dispatch_source_set_timer(beat, DISPATCH_TIME_FOREVER, 0, 0);
    [res endResidency];
    id<MTLCommandBuffer> c = [kickq commandBuffer]; id<MTLComputeCommandEncoder> k = [c computeCommandEncoder];
    [k setComputePipelineState:kick]; [k setBuffer:kickb offset:0 atIndex:0];
    [k dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)]; [k endEncoding]; [c commit];
}
static void res_use(void) {
    atomic_store(&res_last, clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    if (atomic_exchange(&res_held, 1)) return;
    dispatch_async(resq, ^{
        [res requestResidency];
        dispatch_source_set_timer(beat, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC), 500 * NSEC_PER_MSEC, 50 * NSEC_PER_MSEC);
    });
}

static void fail(const char *what, NSError *e) { fprintf(stderr, "%s: %s\n", what, e ? e.description.UTF8String : "failed"); exit(1); }

// An embedded source file by its path from src/, as the vendored files' includes name it.
static void src_load(void) {
    uint64_t n = 0;
    for (int b = 0; b < 8; b++) n |= (uint64_t)k_lz[b] << (8 * b);
    void *lib = dlopen("/usr/lib/libcompression.dylib", RTLD_LAZY);
    size_t (*decode)(uint8_t *, size_t, const uint8_t *, size_t, void *, int) = lib ? dlsym(lib, "compression_decode_buffer") : NULL;
    k_src = malloc(n + 1);
    if (!decode || !k_src || decode((uint8_t *)k_src, n, k_lz + 8, (size_t)(k_lz_end - k_lz - 8), NULL, 0x205 /* COMPRESSION_ZLIB: raw DEFLATE */) != n) {
        fprintf(stderr, "lisa: cannot decompress the kernel sources\n"); exit(1);
    }
    k_src[n] = 0;
}
static const char *src_file(const char *path, size_t *n) {
    if (!k_src) src_load();
    const size_t pl = strlen(path);
    for (const char *p = strchr(k_src, 1); p; p = strchr(p + 1, 1))
        if (!strncmp(p + 1, path, pl) && p[1 + pl] == '\n') {
            const char *s = p + pl + 2, *e = strchr(s, 1);
            *n = e ? (size_t)(e - s) : strlen(s);
            return s;
        }
    fprintf(stderr, "lisa: no kernel source %s\n", path); exit(1);
}
// The file's text with its local includes in place, each file once (the headers are all include-once).
static void src_inline(NSMutableData *out, const char *path, NSMutableSet *seen) {
    if ([seen containsObject:@(path)]) return;
    [seen addObject:@(path)];
    size_t n; const char *s = src_file(path, &n), *e = s + n, *from = s;
    for (const char *l = s; l < e;) {
        const char *nl = memchr(l, '\n', (size_t)(e - l)), *c = l;
        nl = nl ? nl + 1 : e;
        while (c < nl && (*c == ' ' || *c == '\t')) c++;
        if (nl - c > 10 && !strncmp(c, "#include", 8)) {
            const char *q0 = memchr(c, '"', (size_t)(nl - c)), *q1 = q0 ? memchr(q0 + 1, '"', (size_t)(nl - q0 - 1)) : NULL;
            if (q1) {
                char inc[256]; snprintf(inc, sizeof inc, "%.*s", (int)(q1 - q0 - 1), q0 + 1);
                [out appendBytes:from length:(size_t)(l - from)];
                src_inline(out, inc, seen);
                from = nl;
            }
        }
        l = nl;
    }
    [out appendBytes:from length:(size_t)(e - from)];
    if (e > s && e[-1] != '\n') [out appendBytes:"\n" length:1]; // a file's last line ends before the next file's
}
// A library by key: the files' sources in order, compiled once with the offline build's language and fast math.
static struct { char k[96]; id<MTLLibrary> l; } libs[48]; static int nlibs;
double gpu_compile_s; // the run's time compiling libraries
static id<MTLLibrary> unit_lib(const char *key, const char *const *paths, int n, NSDictionary *macros) {
    for (int i = 0; i < nlibs; i++) if (!strcmp(libs[i].k, key)) return libs[i].l;
    if (nlibs == 48) fail(key, nil);
    const double t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
    NSMutableData *s = [NSMutableData new]; NSMutableSet *seen = [NSMutableSet new];
    for (int i = 0; i < n; i++) src_inline(s, paths[i], seen);
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0; o.mathMode = MTLMathModeFast; o.preprocessorMacros = macros;
    NSError *e; NSString *src = [[NSString alloc] initWithData:s encoding:NSUTF8StringEncoding];
    id<MTLLibrary> l = src ? [dev newLibraryWithSource:src options:o error:&e] : nil;
    if (!l) fail(key, e);
    snprintf(libs[nlibs].k, sizeof libs[nlibs].k, "%s", key); libs[nlibs++].l = l;
    gpu_compile_s += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9 - t0;
    return l;
}
// lisa's kernels: the file that defines fn, after common/prelude.h.
static const char *const lisa_src[] = {"kernels/common/prelude.h", "kernels/linear/weights.metal", "kernels/model/sampling.metal", "kernels/model/qwen4.metal",
    "kernels/draft/dflash.metal", "kernels/draft/tree.metal"};
static id<MTLLibrary> lisa_lib(const char *fn) {
    char a[96], b[96]; snprintf(a, sizeof a, "kernel void %s(", fn); snprintf(b, sizeof b, "host_name(\"%s\")", fn);
    for (int i = 0; i < (int)(sizeof lisa_src / sizeof *lisa_src); i++) {
        size_t n; const char *s = src_file(lisa_src[i], &n);
        if (memmem(s, n, a, strlen(a)) || memmem(s, n, b, strlen(b))) return unit_lib(lisa_src[i], (const char *const[]){lisa_src[0], lisa_src[i]}, i ? 2 : 1, nil);
    }
    fprintf(stderr, "lisa: no kernel %s\n", fn); exit(1);
}
// Splash's kernels: the unit by name prefix (first match). The prompt tile (gguf_prefill_<format>_a...) is built a
// format a library: the unit compiled with LISA_FMT_F / LISA_FMT_f, the formats lisa maps weights to (sp_fmt).
static const struct { const char *pre, *unit; } sp_units[] = {
    {"gguf_prefill_", "linear/gguf_linear.metal"}, {"gguf_column_", "linear/linear_gguf_column.metal"},
    {"gguf_matrix_", "linear/linear_gguf_matrix.metal"}, {"gguf_float_", "linear/gguf_float.metal"},
    {"moe_expert_gguf_", "experts/moe_gguf.metal"}, {"moe_", "experts/moe.metal"},
    {"hyper_connection_", "model/hyper_connection.metal"}, {"block_indexer_", "attention/block_indexer.metal"},
    {"attention_q8_qkv", "attention/attention_qkv.metal"}, {"attention_q8_commit", "attention/kv_path_commit.metal"},
    {"attention_", "attention/sparse_attention.metal"}, {"verify_gdn_", "recurrent/gdn_decode.metal"}, {"prefill_gdn_", "recurrent/gdn_prefill.metal"},
    {"rope_", "attention/rope.metal"}, {"state_", "recurrent/state_codec.metal"}, {"ngram_", "model/ngram_embedding.metal"}};
static const struct { const char *f, *F; } sp_formats[] = {{"q4k", "FmtQ4K"}, {"iq4xs", "FmtIQ4XS"}, {"iq4nl", "FmtIQ4NL"},
    {"q5k", "FmtQ5K"}, {"q6k", "FmtQ6K"}, {"q80", "FmtQ80"}, {"af4g64", "FmtAF4G64"}, {"bf16", "FmtBF16"}};
static id<MTLLibrary> sp_lib(const char *fn) {
    for (size_t i = 0; i < sizeof sp_units / sizeof *sp_units; i++) {
        const size_t pl = strlen(sp_units[i].pre);
        if (strncmp(fn, sp_units[i].pre, pl)) continue;
        char path[96], key[96]; snprintf(path, sizeof path, "kernels/%s", sp_units[i].unit);
        const char *p[1] = {path};
        if (i) return unit_lib(path, p, 1, nil);
        for (size_t f = 0; f < sizeof sp_formats / sizeof *sp_formats; f++) {
            const size_t fl = strlen(sp_formats[f].f);
            if (strncmp(fn + pl, sp_formats[f].f, fl) || fn[pl + fl] != '_') continue;
            snprintf(key, sizeof key, "%s %s", path, sp_formats[f].f);
            return unit_lib(key, p, 1, @{@"LISA_FMT_F": @(sp_formats[f].F), @"LISA_FMT_f": @(sp_formats[f].f)});
        }
        snprintf(key, sizeof key, "%s none", path); // gguf_prefill_u alone
        return unit_lib(key, p, 1, @{@"LISA_FMT_NONE": @"1"});
    }
    fprintf(stderr, "lisa: no Splash kernel %s\n", fn); exit(1);
}
// The GPU's cores (Splash's DeviceCapabilities::plannedGpuCores: the IORegistry's gpu-core-count of the AGX
// accelerator), IOKit opened at run time so nothing more links; 0 if unknown.
int gpu_cores(void) {
    static int cores = -1;
    if (cores >= 0) return cores;
    cores = 0;
    void *io = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
    if (!io) return 0;
    CFMutableDictionaryRef (*matching)(const char *) = dlsym(io, "IOServiceMatching");
    unsigned (*first)(unsigned, CFDictionaryRef) = dlsym(io, "IOServiceGetMatchingService");
    CFTypeRef (*prop)(unsigned, CFStringRef, CFAllocatorRef, unsigned) = dlsym(io, "IORegistryEntryCreateCFProperty");
    int (*release)(unsigned) = dlsym(io, "IOObjectRelease");
    if (!matching || !first || !prop || !release) return 0;
    const unsigned svc = first(0, matching("AGXAccelerator"));
    if (!svc) return 0;
    CFTypeRef v = prop(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (v && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue(v, kCFNumberIntType, &cores);
    if (v) CFRelease(v);
    release(svc);
    return cores;
}
size_t gpu_max_buffer(void) { if (!dev) dev = MTLCreateSystemDefaultDevice(); return dev.maxBufferLength; }
uint64_t gpu_init(void *const *files, const size_t *sizes, int n, size_t scratch) {
    NSError *e;
    gpu_max_buffer(); q = [dev newCommandQueue]; fence = [dev newFence];
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
    MTLResourceOptions ro = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    for (int f = 0; f < n; f++) {
        if (sizes[f] > dev.maxBufferLength) fail("weights", [NSError errorWithDomain:@"file larger than the buffer limit" code:0 userInfo:nil]);
        if (!(fbuf[f] = [dev newBufferWithBytesNoCopy:files[f] length:sizes[f] options:ro deallocator:nil])) fail("weights", nil);
        [rs addAllocation:fbuf[f]];
    }
    if (!(sbuf = [dev newBufferWithLength:scratch options:ro])) {
        fprintf(stderr, "cannot allocate %.1f GiB of GPU memory\n", scratch / 1073741824.0); exit(1);
    }
    [rs addAllocation:sbuf];
    [rs commit]; // never attached to the queue (Splash, Residency.hpp): each encoder uses what it binds
    res = rs; kickq = [dev newCommandQueue]; kickb = [dev newBufferWithLength:4 options:MTLResourceStorageModePrivate];
    if (!(kick = [dev newComputePipelineStateWithFunction:[lisa_lib("rkick") newFunctionWithName:@"rkick"] error:&e])) fail("rkick", e);
    resq = dispatch_queue_create("lisa.residency", DISPATCH_QUEUE_SERIAL);
    beat = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, resq);
    dispatch_source_set_event_handler(beat, ^{ res_beat(); });
    dispatch_activate(beat);
    res_use();
    return sbuf.gpuAddress;
}
uint64_t gpu_file(int f) {
    if (!fbuf[f]) { fprintf(stderr, "lisa: weight file %d is no longer in GPU memory\n", f); exit(1); }
    return fbuf[f].gpuAddress;
}
// The file's pages stay in the page cache, which the system may reclaim; they are no longer wired for the GPU.
void gpu_file_drop(int f) {
    if (!fbuf[f]) return;
    [res removeAllocation:fbuf[f]]; [res commit];
    fbuf[f] = nil;
}
// Memory past the scratch (the KV pool's later extents, as Splash's KvPool grows): resident with the rest; its host view
// in *host, its device address returned; 0 if the device refuses.
static id<MTLBuffer> ext[4352], used[4352]; static int next, nused; // every extent; those every encoder declares
static uint64_t extent(size_t bytes, void **host, int every) {
    if (next == 4352) return 0;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!b) return 0;
    ext[next++] = b; [res addAllocation:b]; [res commit];
    if (every) used[nused++] = b;
    *host = b.contents;
    return b.gpuAddress;
}
uint64_t gpu_extent(size_t bytes, void **host) { return extent(bytes, host, 1); }
uint64_t gpu_extent_reached(size_t bytes, void **host) { return extent(bytes, host, 0); }
void *gpu_host(uint64_t a) { return (char *)sbuf.contents + (a - sbuf.gpuAddress); }
void gpu_begin(void) {
    res_use();
    cur = [q commandBufferWithUnretainedReferences];
    enc = [cur computeCommandEncoder]; // serial, as Splash encodes: each dispatch sees what the ones before it wrote
    [enc useResource:sbuf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    for (int f = 0; f < 4; f++) if (fbuf[f]) [enc useResource:fbuf[f] usage:MTLResourceUsageRead];
    if (nused) [enc useResources:used count:(NSUInteger)nused usage:MTLResourceUsageRead | MTLResourceUsageWrite]; // the KV pool's later extents
    [enc waitForFence:fence];
}
enum { NPRE = 32 };
static struct { void (*fn)(void *); void *ctx; } pre[NPRE], hpre[NPRE];
static int npre, nhpre;
void gpu_precommit(void (*fn)(void *), void *ctx) {
    if (npre == NPRE) { fprintf(stderr, "lisa: too many precommit jobs in one submission\n"); exit(1); }
    pre[npre].fn = fn; pre[npre++].ctx = ctx;
}
static FILE *dl_f; static int dl_on = -1;
// The submission the open one's precommit jobs wait for, where they read what that one wrote and nothing later: the
// submissions between then run while the jobs do. Else they wait for the last.
static int pre_after = -1;
void gpu_pre_after(int ticket) { pre_after = ticket; }
int gpu_submit(void) {
    if (npre) { if (pre_after >= 0) gpu_wait(pre_after); else gpu_idle(); for (int i = 0; i < npre; i++) pre[i].fn(pre[i].ctx); npre = 0; }
    pre_after = -1;
    if (dl_on > 0 && !gpu_prof) fprintf(dl_f, "== submit %d\n", nsub);
    [enc updateFence:fence]; [enc endEncoding]; [cur commit]; sub[nsub & 7] = cur; return nsub++;
}
void gpu_hold(void) {
    [enc updateFence:fence]; [enc endEncoding]; held = cur; cur = nil;
    memcpy(hpre, pre, sizeof pre); nhpre = npre; npre = 0;
}
int gpu_release(int run) {
    if (!held) return -1;
    if (run) {
        if (nhpre) { gpu_idle(); for (int i = 0; i < nhpre; i++) hpre[i].fn(hpre[i].ctx); }
        [held commit]; sub[nsub & 7] = held;
    }
    nhpre = 0;
    held = nil;
    return run ? nsub++ : -1;
}
void gpu_wait(int t) { [sub[t & 7] waitUntilCompleted]; }
int gpu_last(void) { return nsub - 1; }
void gpu_span(int t, double *start, double *end) { *start = sub[t & 7].GPUStartTime; *end = sub[t & 7].GPUEndTime; }
void gpu_idle(void) { if (nsub) [sub[(nsub - 1) & 7] waitUntilCompleted]; }
double gpu_time(int t) { return sub[t & 7].GPUEndTime - sub[t & 7].GPUStartTime; }
// A check (LISA_DLIST=file): every dispatch in order, its grid and threads, with --prof its GPU time in us; a line a
// submission when not profiling (Splash's decode-profile --dispatch-list)
static void dlist(const char *fn, int gx, int gy, int th, double s) {
    if (dl_on < 0) { dl_f = checks.dlist ? fopen(checks.dlist, "w") : NULL; dl_on = dl_f != NULL; }
    if (!dl_on) return;
    if (s < 0) fprintf(dl_f, "%s %dx%d %d\n", fn, gx, gy, th); else fprintf(dl_f, "%s %dx%d %d %.2f\n", fn, gx, gy, th, s * 1e6);
}
void gpu_run(const char *fn, int ty, A a, int gx, int gy, int th, long bytes) {
    char key[48]; snprintf(key, 48, "%s %d", fn, ty);
    int i = pfind(key);
    if (i < 0) { i = nps; // specialize and cache the pipeline
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new]; NSError *e;
        [cv setConstantValue:&ty type:MTLDataTypeInt atIndex:0];
        id<MTLFunction> f = [lisa_lib(fn) newFunctionWithName:@(fn) constantValues:cv error:&e];
        if (!f || !(ps[i].p = [dev newComputePipelineStateWithFunction:f error:&e])) fail(key, e);
        strcpy(ps[nps++].k, key);
    }
    [enc setComputePipelineState:ps[i].p];
    [enc setBytes:&a length:sizeof a atIndex:0];
    if (gpu_indirect) [enc dispatchThreadgroupsWithIndirectBuffer:sbuf indirectBufferOffset:gpu_indirect - sbuf.gpuAddress threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
    else [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
    gpu_indirect = 0;
    if (!gpu_prof) { dlist(fn, gx, gy, th, -1); return; }
    id<MTLCommandBuffer> c = cur; gpu_wait(gpu_submit()); gpu_begin();
    ps[i].t += c.GPUEndTime - c.GPUStartTime; ps[i].b += bytes; ps[i].n++;
    dlist(fn, gx, gy, th, c.GPUEndTime - c.GPUStartTime);
}
// A Splash kernel with its own bindings: buffer i bound at device address b[i] (0: none), the parameters at index pidx,
// function constants 0 .. nfc - 1 as uints; grid (gx, gy, gz) of th threads.
static id<MTLBuffer> buf_of(uint64_t a, NSUInteger *off) {
    if (a >= sbuf.gpuAddress && a < sbuf.gpuAddress + sbuf.length) { *off = a - sbuf.gpuAddress; return sbuf; }
    for (int f = 0; f < 4; f++) if (fbuf[f] && a >= fbuf[f].gpuAddress && a < fbuf[f].gpuAddress + fbuf[f].length) { *off = a - fbuf[f].gpuAddress; return fbuf[f]; }
    for (int e = 0; e < next; e++) if (a >= ext[e].gpuAddress && a < ext[e].gpuAddress + ext[e].length) { *off = a - ext[e].gpuAddress; return ext[e]; }
    fprintf(stderr, "gpu_sp: address %llx in no buffer\n", (unsigned long long)a); exit(1);
}
void gpu_reach(uint64_t a) {
    for (int e = 0; e < next; e++) if (a >= ext[e].gpuAddress && a < ext[e].gpuAddress + ext[e].length) { [enc useResource:ext[e] usage:MTLResourceUsageRead | MTLResourceUsageWrite]; return; }
}
void gpu_sp(const char *fn, const unsigned *fc, int nfc, const uint64_t *b, int nb, const void *par, int plen, int pidx, int gx, int gy, int gz, int th, long bytes) {
    char key[96]; int w = snprintf(key, 96, "%s", fn);
    for (int j = 0; j < nfc && w < 95; j++) w += snprintf(key + w, 96 - w, " %u", fc[j]);
    int i = pfind(key);
    if (i < 0) { i = nps;
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new]; NSError *e;
        for (int j = 0; j < nfc; j++) [cv setConstantValue:&fc[j] type:MTLDataTypeUInt atIndex:j];
        id<MTLFunction> f = [sp_lib(fn) newFunctionWithName:@(fn) constantValues:cv error:&e];
        if (!f || !(ps[i].p = [dev newComputePipelineStateWithFunction:f error:&e])) fail(key, e);
        strcpy(ps[nps++].k, key);
    }
    [enc setComputePipelineState:ps[i].p];
    for (int j = 0; j < nb; j++) if (b[j]) { NSUInteger off; id<MTLBuffer> m = buf_of(b[j], &off); [enc setBuffer:m offset:off atIndex:j]; }
    if (par) [enc setBytes:par length:plen atIndex:pidx];
    if (gpu_indirect) [enc dispatchThreadgroupsWithIndirectBuffer:sbuf indirectBufferOffset:gpu_indirect - sbuf.gpuAddress threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
    else [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
    gpu_indirect = 0;
    if (!gpu_prof) { dlist(fn, gx, gy, th, -1); return; }
    id<MTLCommandBuffer> c = cur; gpu_wait(gpu_submit()); gpu_begin();
    ps[i].t += c.GPUEndTime - c.GPUStartTime; ps[i].b += bytes; ps[i].n++;
    dlist(fn, gx, gy, th, c.GPUEndTime - c.GPUStartTime);
}
void gpu_report(int steps) { // steps 0: reset only
    double tot = 0; for (int i = 0; i < nps && steps; i++) tot += ps[i].t;
    for (int i = 0; i < nps && steps; i++) if (ps[i].n)
        fprintf(stderr, "%-24s %6d calls %8.3f ms/step %5.1f%%  %6.1f GB/s\n", ps[i].k, ps[i].n / steps, ps[i].t * 1e3 / steps, 100 * ps[i].t / tot, ps[i].b / ps[i].t / 1e9);
    if (steps) fprintf(stderr, "sum %.3f ms/step\n", tot * 1e3 / steps);
    for (int i = 0; i < nps; i++) ps[i].t = ps[i].b = ps[i].n = 0;
}
