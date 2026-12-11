// lisa-core Metal backend: bindless dispatch of the embedded kernels, all memory in one residency set.
#import <Metal/Metal.h>
#include "../core/gpu.h"

// Kernel sources, compiled together at start-up in this order (paths from the repository root, where make runs).
#define EMBED(sym, path) __asm__(".section __TEXT,__const\n.globl _" #sym "\n_" #sym ":\n.incbin \"" path "\"\n.byte 0\n.text\n"); extern const char sym[];
EMBED(k_common, "src/metal/common.metal")
EMBED(k_linear, "src/metal/linear.metal")
EMBED(k_qwen4, "src/models/qwen4/qwen4.metal")
EMBED(k_dflash, "src/models/qwen4/dflash.metal")

int gpu_prof;
uint64_t gpu_indirect;
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static id<MTLLibrary> lib; static id<MTLFence> fence;
static id<MTLComputeCommandEncoder> enc; static id<MTLCommandBuffer> cur, sub[4], held; static int nsub;
static id<MTLBuffer> fbuf[4], sbuf;
static struct { char k[48]; id<MTLComputePipelineState> p; double t; long b; int n; } ps[512]; static int nps;

static void fail(const char *what, NSError *e) { fprintf(stderr, "%s: %s\n", what, e ? e.description.UTF8String : "failed"); exit(1); }
size_t gpu_max_buffer(void) { if (!dev) dev = MTLCreateSystemDefaultDevice(); return dev.maxBufferLength; }
uint64_t gpu_init(void *const *files, const size_t *sizes, int n, size_t scratch) {
    NSError *e;
    gpu_max_buffer(); q = [dev newCommandQueue]; fence = [dev newFence];
    MTLCompileOptions *o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion4_0; o.mathMode = MTLMathModeRelaxed; o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    NSString *src = [NSString stringWithFormat:@"%s\n%s\n%s\n%s", k_common, k_linear, k_qwen4, k_dflash];
    if (!(lib = [dev newLibraryWithSource:src options:o error:&e])) fail("kernels", e);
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
    [rs commit]; [rs requestResidency]; [q addResidencySet:rs];
    return sbuf.gpuAddress;
}
uint64_t gpu_file(int f) { return fbuf[f].gpuAddress; }
void *gpu_host(uint64_t a) { return (char *)sbuf.contents + (a - sbuf.gpuAddress); }
void gpu_begin(void) {
    cur = [q commandBufferWithUnretainedReferences];
    enc = [cur computeCommandEncoder]; // serial, as Splash encodes: each dispatch sees what the ones before it wrote
    [enc waitForFence:fence];
}
int gpu_submit(void) { [enc updateFence:fence]; [enc endEncoding]; [cur commit]; sub[nsub & 3] = cur; return nsub++; }
void gpu_hold(void) { [enc updateFence:fence]; [enc endEncoding]; held = cur; cur = nil; }
int gpu_release(int run) {
    if (!held) return -1;
    if (run) { [held commit]; sub[nsub & 3] = held; }
    held = nil;
    return run ? nsub++ : -1;
}
void gpu_wait(int t) { [sub[t & 3] waitUntilCompleted]; }
double gpu_time(int t) { return sub[t & 3].GPUEndTime - sub[t & 3].GPUStartTime; }
void gpu_run(const char *fn, const int k[5], A a, int gx, int gy, int th, long bytes) {
    char key[48]; snprintf(key, 48, "%s %d %d %d %d %d", fn, k[0], k[1], k[2], k[3], k[4]);
    int i = 0; while (i < nps && strcmp(ps[i].k, key)) i++;
    if (i == nps) { // specialize and cache the pipeline
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new]; NSError *e;
        for (int j = 0; j < 5; j++) [cv setConstantValue:&k[j] type:MTLDataTypeInt atIndex:j];
        id<MTLFunction> f = [lib newFunctionWithName:@(fn) constantValues:cv error:&e];
        if (!f || !(ps[i].p = [dev newComputePipelineStateWithFunction:f error:&e])) fail(key, e);
        strcpy(ps[nps++].k, key);
    }
    [enc setComputePipelineState:ps[i].p];
    [enc setBytes:&a length:sizeof a atIndex:0];
    if (gpu_indirect) [enc dispatchThreadgroupsWithIndirectBuffer:sbuf indirectBufferOffset:gpu_indirect - sbuf.gpuAddress threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
    else [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
    gpu_indirect = 0;
    if (!gpu_prof) return;
    id<MTLCommandBuffer> c = cur; gpu_wait(gpu_submit()); gpu_begin();
    ps[i].t += c.GPUEndTime - c.GPUStartTime; ps[i].b += bytes; ps[i].n++;
}
void gpu_report(int steps) { // steps 0: reset only
    double tot = 0; for (int i = 0; i < nps && steps; i++) tot += ps[i].t;
    for (int i = 0; i < nps && steps; i++) if (ps[i].n)
        fprintf(stderr, "%-24s %6d calls %8.3f ms/step %5.1f%%  %6.1f GB/s\n", ps[i].k, ps[i].n / steps, ps[i].t * 1e3 / steps, 100 * ps[i].t / tot, ps[i].b / ps[i].t / 1e9);
    if (steps) fprintf(stderr, "sum %.3f ms/step\n", tot * 1e3 / steps);
    for (int i = 0; i < nps; i++) ps[i].t = ps[i].b = ps[i].n = 0;
}
