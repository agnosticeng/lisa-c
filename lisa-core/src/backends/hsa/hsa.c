// lisa-core AMD backend: gpu.h over HSA (ROCm's lowest user library), without HIP. Kernel launches are AQL packets
// written straight into a queue of the GPU's. Memory: the scratch and the extents in VRAM, which the host reaches over the
// PCIe bar; a weight file in VRAM when it fits, else in pinned RAM, which the GPU reads over PCIe.
#include "../../core/checks.h"
#include "../../core/gpu.h"
#include "kernels.h"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/stat.h>
#include <unistd.h>

enum { RESERVE_MB = 500, SPARE_MB = 3072, RING = 16384, SUBS = 10, ARGS = 4 << 20, WAIT_S = 30, WIDE = 512 }; // WIDE: the most groups of a chained launch
static void ck(hsa_status_t s, const char *what) {
    if (s == HSA_STATUS_SUCCESS || s == HSA_STATUS_INFO_BREAK) return;
    const char *m = "unknown error"; hsa_status_string(s, &m);
    fatal("%s: %s", what, m);
}
static hsa_agent_t cpu, gpu; static hsa_amd_memory_pool_t vram, ram, kernarg; static hsa_queue_t *queue;
static double tick; static volatile int broken;
static const char *timed; // checks.prof: the kernel that runs alone

static hsa_status_t agent(hsa_agent_t a, void *u) {
    char name[64] = {0}; hsa_device_type_t t; (void)u;
    hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t); hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
    if (t == HSA_DEVICE_TYPE_CPU && !cpu.handle) cpu = a;
    if (t == HSA_DEVICE_TYPE_GPU && !strcmp(name, "gfx1201") && !gpu.handle) gpu = a; // never the processor's own GPU
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t pool(hsa_amd_memory_pool_t p, void *of_gpu) {
    hsa_amd_segment_t seg; uint32_t f = 0;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f);
    const int coarse = !!(f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED);
    if (of_gpu) { if (coarse) vram = p; }
    else if (f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) kernarg = p;
    else if (coarse) ram = p;
    return HSA_STATUS_SUCCESS;
}
static void queue_error(hsa_status_t s, hsa_queue_t *q, void *u) { (void)q; (void)u; broken = (int)s; }
static void open_device(void) {
    if (gpu.handle) return;
    // The machine's memory from the driver: by default it is the program's own pages, and each time Linux moves or swaps
    // one the driver stops the queue until all are found again, for seconds when the memory is short.
    setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0);
    ck(hsa_init(), "HSA"); ck(hsa_iterate_agents(agent, NULL), "HSA agents");
    if (!gpu.handle) fatal("no RDNA4 card (gfx1201)");
    ck(hsa_amd_agent_iterate_memory_pools(gpu, pool, &gpu), "VRAM"); ck(hsa_amd_agent_iterate_memory_pools(cpu, pool, NULL), "RAM");
    uint64_t hz; hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &hz); tick = 1.0 / (double)hz;
    ck(hsa_queue_create(gpu, RING, HSA_QUEUE_TYPE_SINGLE, queue_error, NULL, UINT32_MAX, UINT32_MAX, &queue), "a GPU queue");
    ck(hsa_amd_profiling_set_profiler_enabled(queue, 1), "GPU times");
}

// Memory: the scratch first, then the weight files, then the extents
typedef struct { uint64_t at, len; int far; } Mem; // far: in the machine's memory
static Mem mem[4356]; static int nmem, kept;
static void *room_for(hsa_amd_memory_pool_t p, size_t n) {
    void *a = NULL; const hsa_agent_t both[2] = {cpu, gpu};
    if (hsa_amd_memory_pool_allocate(p, (n + 4095) & ~4095ull, 0, &a) != HSA_STATUS_SUCCESS) return NULL;
    ck(hsa_amd_agents_allow_access(2, both, NULL, a), "host access to GPU memory");
    return a;
}
static int in_vram(const void *a) {
    hsa_amd_pointer_info_t i = {.size = sizeof i};
    return hsa_amd_pointer_info(a, &i, NULL, NULL, NULL) == HSA_STATUS_SUCCESS && i.agentOwner.handle == gpu.handle;
}
static int put(int m, void *a, size_t n) { if (!a) return 0; mem[m] = (Mem){(uint64_t)a, n, !in_vram(a)}; return 1; }
static void forget(int m) {
    if (!mem[m].len) return;
    ck(hsa_amd_memory_pool_free((void *)mem[m].at), "freeing GPU memory"); mem[m] = (Mem){0};
    while (nmem > kept && !mem[nmem - 1].len) nmem--;
}
static size_t vram_left(void) {
    uint64_t n = 0; open_device();
    ck(hsa_agent_get_info(gpu, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL, &n), "free VRAM");
    return n > (uint64_t)RESERVE_MB << 20 ? n - ((uint64_t)RESERVE_MB << 20) : 0;
}
static void *zeroed(size_t n) {
    void *a = n <= vram_left() ? room_for(vram, n) : NULL;
    if (a) ck(hsa_amd_memory_fill(a, 0, ((n + 4095) & ~4095ull) / 4), "clearing GPU memory");
    return a;
}
static int file_in(int m, const void *map, size_t n) {
    void *a = n <= vram_left() ? room_for(vram, n) : NULL;
    if (!a && !(a = room_for(ram, n))) return 0;
    memcpy(a, map, n);
    return put(m, a, n);
}
size_t gpu_max_buffer(void) { size_t n = 0; open_device(); ck(hsa_amd_memory_pool_get_info(vram, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE, &n), "VRAM"); return n; }
static size_t ram_left(void) { // what the system can still give up, less SPARE_MB for everything else
    char l[128]; size_t kb = 0; FILE *f = fopen("/proc/meminfo", "r");
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %zu", &kb) == 1) break;
    if (f) fclose(f);
    size_t left = kb >> 10 > SPARE_MB ? (kb << 10) - ((size_t)SPARE_MB << 20) : 0, pages = 0, used = (size_t)1 << 30; // for the files' parts on their way in
    // and what the driver lets GPUs have of it, half of the machine's by default
    if ((f = fopen("/sys/module/ttm/parameters/pages_limit", "r"))) { if (fscanf(f, "%zu", &pages) != 1) pages = 0; fclose(f); }
    for (int m = 0; m < nmem; m++) if (mem[m].far) used += mem[m].len;
    if (pages) { const size_t most = pages * 4096 > used ? pages * 4096 - used : 0; if (most < left) left = most; }
    return left;
}
size_t gpu_near_room(void) { return vram_left(); }
size_t gpu_room(void) {
    if (checks.ram) return ((size_t)checks.ram << 30) / 4 * 3;
    size_t was = 0, is = vram_left() + ram_left(); // a process that just ended gives its memory back over a second or more
    for (int calm = 0, i = 0; calm < 3 && i < 50; i++) { usleep(100000); was = is; is = vram_left() + ram_left(); calm = is > was + (64 << 20) ? 0 : calm + 1; }
    return is;
}
int gpu_cores(void) { uint32_t n = 0; open_device(); hsa_agent_get_info(gpu, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &n); return (int)n; }
int gpu_matrix(void) { return 0; }
void *gpu_host(uint64_t a) { return (void *)a; }
uint64_t gpu_file(int f) { if (!mem[1 + f].len) fatal("weight file %d is no longer in GPU memory", f); return mem[1 + f].at; }
void gpu_file_drop(int f) { forget(1 + f); }
void gpu_file_back(int f, void *map, size_t size) { if (!mem[1 + f].len && !file_in(1 + f, map, size)) fatal("no memory for weight file %d", f); }
uint64_t gpu_mapped(const void *at, size_t bytes) { if (nmem == 4356 || !file_in(nmem, at, bytes)) return 0; return mem[nmem++].at; }
uint64_t gpu_scratch(size_t bytes) { forget(0); return bytes && put(0, zeroed(bytes), bytes) ? mem[0].at : 0; }
static uint64_t extent(size_t bytes, void **h, int card) {
    if (nmem == 4356) return 0;
    void *a = card ? zeroed(bytes) : NULL;
    if (!a && bytes <= ram_left() && (a = room_for(ram, bytes))) memset(a, 0, bytes); // the GPU reads it over PCIe
    if (!put(nmem, a, bytes)) return 0;
    if (checks.stat) fprintf(stderr, "extent of %zu MiB in %s\n", bytes >> 20, in_vram(a) ? "VRAM" : "RAM");
    *h = (void *)mem[nmem].at;
    return mem[nmem++].at;
}
uint64_t gpu_extent(size_t bytes, void **h, int every) { (void)every; return extent(bytes, h, 1); }
uint64_t gpu_far(size_t bytes, void **h) { return extent(bytes, h, 0); }
int gpu_near(uint64_t a) { return in_vram((const void *)a); }
void gpu_reach(uint64_t a) { (void)a; } // every allocation is always mapped
void gpu_drop(uint64_t a) {
    for (int i = 0; i < nmem; i++) if (a - mem[i].at < mem[i].len) { forget(i); return; }
    fatal("device address %llx in no buffer", (unsigned long long)a);
}

// Kernels (kernels.c): each made a pipeline at its first use
double gpu_compile_s;
static struct Pipe { char key[112]; uint64_t object; uint32_t args, group, priv; double t; int n; } pipes[512];
static uint64_t hash(uint64_t h, const char *s) { for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull; return h; }
static struct Pipe *pipeline(const char *k, int th) {
    static short at[2048]; static int npipes; char full[112];
    if (snprintf(full, sizeof full, "%s/%d", k, th) >= (int)sizeof full) fatal("%s: key too long", k);
    uint32_t h = (uint32_t)hash(2166136261u, full);
    for (; at[h &= 2047]; h++) if (!strcmp(pipes[at[h] - 1].key, full)) return &pipes[at[h] - 1];
    if (npipes == 512) fatal("too many kernels");
    const double t0 = now(); char fn[96];
    snprintf(fn, sizeof fn, "%.*s", (int)strcspn(k, " "), k);
    size_t n; const char *co = kernel_code(full, &n);
    hsa_code_object_reader_t r; hsa_executable_t x; hsa_executable_symbol_t s; struct Pipe *p = &pipes[npipes];
    ck(hsa_code_object_reader_create_from_memory(co, n, &r), k);
    ck(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &x), k);
    ck(hsa_executable_load_agent_code_object(x, gpu, r, NULL, NULL), k); ck(hsa_executable_freeze(x, NULL), k);
    strcat(fn, ".kd"); ck(hsa_executable_get_symbol_by_name(x, fn, &gpu, &s), k);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &p->object);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &p->args);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &p->group);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &p->priv);
    strcpy(p->key, full); at[h] = (short)++npipes; gpu_compile_s += now() - t0; // the code object stays: HSA may read it
    return p;
}

// Submissions: recorded, then copied into the ring at once, so that a held one costs nothing until it runs. The last
// eight queued are tracked, beside the open and the held one.
typedef struct { void (*fn)(void *); void *ctx; int after; } Job;
typedef struct { hsa_kernel_dispatch_packet_t k; uint64_t indirect; uint32_t *sizes; int chained; } Launch; // sizes: the hidden arguments, or NULL
typedef struct {
    Launch *l; int n, cap; char *args, *card; size_t used; // the arguments, and their copy in the card's memory
    hsa_signal_t first, last; Job job[32]; int jobs, ticket, busy;
} Sub;
static Sub subs[SUBS], *cur, *held, *sent[8]; static int nsub, seen;
static uint64_t *groups_done, groups; // the groups the GPU is done with, those launched

static void wait_for(hsa_signal_t s) { // every wait has an end: a hung GPU stops the program, not the machine
    const double t0 = now();
    while (hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)(0.05 / tick), HSA_WAIT_STATE_BLOCKED) >= 1) {
        if (broken) { const char *m = "unknown error"; hsa_status_string((hsa_status_t)broken, &m); fatal("a GPU command: %s", m); }
        if (now() - t0 > (timed ? 15 : WAIT_S)) fatal("a GPU command did not finish: %s; signal %lld, packets read %llu of %llu", timed ? timed : "(LISA_PROF names it)", (long long)hsa_signal_load_scacquire(s),
                                                             (unsigned long long)hsa_queue_load_read_index_scacquire(queue), (unsigned long long)hsa_queue_load_write_index_relaxed(queue));
    }
}
void gpu_read(void *to, uint64_t from, size_t bytes) {
    static hsa_signal_t s;
    if (!s.handle) ck(hsa_signal_create(1, 0, NULL, &s), "a signal");
    hsa_signal_store_relaxed(s, 1);
    ck(hsa_amd_memory_async_copy(to, cpu, (const void *)from, gpu, bytes, 0, NULL, s), "reading GPU memory");
    wait_for(s);
}
static void push(const void *packet) { // the header last: the GPU reads a packet once it is valid
    const uint64_t i = hsa_queue_add_write_index_relaxed(queue, 1); const double t0 = now();
    while (i - hsa_queue_load_read_index_scacquire(queue) >= queue->size) if (broken || now() - t0 > WAIT_S) fatal("the GPU queue is stuck");
    uint32_t *at = (uint32_t *)queue->base_address + (i & (queue->size - 1)) * 16;
    memcpy(at + 1, (const uint32_t *)packet + 1, 60);
    __atomic_store_n(at, *(const uint32_t *)packet, __ATOMIC_RELEASE);
}
static void ring(void) { hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)hsa_queue_load_write_index_relaxed(queue) - 1); }
static uint16_t header(int type, int barrier, int acquire, int release) {
    return (uint16_t)(type << HSA_PACKET_HEADER_TYPE | barrier << HSA_PACKET_HEADER_BARRIER | acquire << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE | release << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
}
static void drain(hsa_signal_t s) { // a packet that ends once everything before it has, its results visible to the host
    hsa_barrier_and_packet_t b = {.header = header(HSA_PACKET_TYPE_BARRIER_AND, 1, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM), .completion_signal = s};
    hsa_signal_store_relaxed(s, 1); push(&b); ring();
}

void gpu_begin(void) {
    cur = NULL;
    for (int i = 0; i < SUBS && !cur; i++) if (!subs[i].busy) cur = &subs[i];
    if (!cur) { gpu_wait(nsub - 8); for (int i = 0; i < SUBS && !cur; i++) if (!subs[i].busy) cur = &subs[i]; }
    if (!cur) fatal("too many GPU submissions");
    if (!cur->args) {
        if (!(cur->args = aligned_alloc(64, ARGS)) || !(cur->card = room_for(vram, ARGS))) fatal("no memory for the kernels' arguments");
        if (!groups_done && !(groups_done = room_for(vram, 64))) fatal("no memory for the chain's counter");
        if (!groups) *(volatile uint64_t *)groups_done = 0;
        ck(hsa_signal_create(1, 0, NULL, &cur->first), "a signal"); ck(hsa_signal_create(1, 0, NULL, &cur->last), "a signal");
    }
    cur->n = cur->jobs = 0; cur->used = 0; cur->busy = 1;
}
void gpu_precommit(void (*fn)(void *), void *ctx, int after) {
    if (cur->jobs == 32) fatal("too many precommit jobs in one submission");
    cur->job[cur->jobs++] = (Job){fn, ctx, after};
}
void gpu_wait(int t) { for (; seen <= t; seen++) { wait_for(sent[seen & 7]->last); sent[seen & 7]->busy = 0; } }
// The arguments lie in the card's memory: read from the machine's, every launch waited twice for PCIe on every core.
// What the host wrote is there once it can be read back, past the write buffers of the processor and of the card (HDP).
static void arrived(char *at) {
    static hsa_amd_hdp_flush_t hdp;
    if (!hdp.HDP_MEM_FLUSH_CNTL) ck(hsa_agent_get_info(gpu, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_HDP_FLUSH, &hdp), "the card's write buffer");
    __builtin_ia32_sfence();
    *(volatile uint32_t *)hdp.HDP_MEM_FLUSH_CNTL = 1;
    (void)*(volatile uint32_t *)at;
}
// Chained launches: a kernel's groups wait for the count of the groups launched before it (launch_chain in kernels/amd/common/opencl.h) instead of
// the queue's barrier. Not behind a wide launch, whose groups would share the cores with those that wait, nor in a
// submission with an indirect launch, whose groups are not known when the records are written.
static uint64_t groups_of(const hsa_kernel_dispatch_packet_t *k) { return (uint64_t)(k->grid_size_x / k->workgroup_size_x) * k->grid_size_y * k->grid_size_z; }
static void link_up(Sub *s) {
    int indirect = 0; uint64_t before = 0, n = groups;
    for (int i = 0; i < s->n; i++) indirect |= s->l[i].indirect != 0;
    for (int i = 0; i < s->n; i++) {
        Launch *l = &s->l[i]; const uint64_t own = indirect ? 0 : groups_of(&l->k);
        l->chained = i && !indirect && before <= WIDE && own <= WIDE;
        uint64_t *r = (uint64_t *)(s->args + ((char *)l->k.kernarg_address - s->card)) - 8;
        r[0] = l->chained ? n : 0; r[1] = (uint64_t)groups_done;
        n += own; before = own;
    }
}
static int enqueue(Sub *s) {
    static hsa_signal_t mid;
    if (nsub >= 8) gpu_wait(nsub - 8);
    for (int i = 0; i < s->jobs; i++) { if (s->job[i].after < 0) gpu_idle(); else gpu_wait(s->job[i].after); s->job[i].fn(s->job[i].ctx); }
    link_up(s);
    if (s->n) memcpy(s->card, s->args, s->used), arrived(s->card + s->used - 4);
    for (int i = 0; i < s->n; i++) {
        Launch *l = &s->l[i];
        if (l->indirect) { // AQL has no indirect launch: the host reads the grid the kernels before it wrote
            if (!mid.handle) ck(hsa_signal_create(1, 0, NULL, &mid), "a signal");
            drain(mid); wait_for(mid);
            const uint32_t *g = (const uint32_t *)l->indirect;
            l->k.grid_size_x = g[0] * l->k.workgroup_size_x; l->k.grid_size_y = g[1]; l->k.grid_size_z = g[2];
            if (!g[0] || !g[1] || !g[2]) continue;
            if (l->sizes) memcpy(s->card + ((char *)l->sizes - s->args), g, 12), arrived(s->card);
        }
        if (!i) { hsa_signal_store_relaxed(s->first, 1); l->k.completion_signal = s->first; }
        groups += groups_of(&l->k);
        if (l->chained) l->k.header = header(HSA_PACKET_TYPE_KERNEL_DISPATCH, 0, HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_NONE);
        else l->k.header = header(HSA_PACKET_TYPE_KERNEL_DISPATCH, 1, i ? HSA_FENCE_SCOPE_AGENT : HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_AGENT);
        push(&l->k);
    }
    drain(s->last);
    s->ticket = nsub; sent[nsub & 7] = s;
    return nsub++;
}
int gpu_submit(void) { Sub *s = cur; cur = NULL; return enqueue(s); }
void gpu_hold(void) { held = cur; cur = NULL; }
int gpu_release(int run) {
    Sub *s = held; held = NULL;
    if (s && run) return enqueue(s);
    if (s) s->busy = 0;
    return -1;
}
void gpu_idle(void) { if (nsub) gpu_wait(nsub - 1); }
int gpu_last(void) { return nsub - 1; }
void gpu_span(int t, double *start, double *end) {
    hsa_amd_profiling_dispatch_time_t a = {0}, b = {0}; Sub *s = sent[t & 7];
    if (s->n) hsa_amd_profiling_get_dispatch_time(gpu, s->first, &a);
    hsa_amd_profiling_get_dispatch_time(gpu, s->last, &b);
    *end = (double)b.end * tick; *start = s->n ? (double)a.start * tick : *end;
}
double gpu_time(int t) { double a, b; gpu_span(t, &a, &b); return b - a; }
uint64_t gpu_init(void *const *files, const size_t *sizes, int n, size_t scratch) {
    open_device();
    if (!put(0, zeroed(scratch), scratch)) fatal("cannot allocate %.1f GiB of GPU memory", scratch / 1073741824.0);
    nmem = 1;
    for (int f = 0; f < n; f++, nmem++) if (files[f] && !file_in(nmem, files[f], sizes[f])) fatal("no memory for weight file %d", f);
    kept = nmem;
    return mem[0].at;
}
void gpu_reset(void) {
    if (!queue) return;
    gpu_idle();
    if (cur) cur->busy = 0;
    if (held) held->busy = 0;
    cur = held = NULL; kept = 0;
    for (int m = nmem; m-- > 0; ) forget(m);
    nmem = 0;
}

uint64_t gpu_indirect;
void gpu_run(const char *k, const uint64_t *b, int nb, const void *par, size_t plen, Grid g) {
    struct Pipe *p = pipeline(k, g.th); Sub *s = cur; int at = nb;
    for (int i = nb; i-- > 0; ) if (!b[i]) at = i;
    const size_t need = p->args > 8 * (size_t)(nb + 1) ? p->args : 8 * (size_t)(nb + 1), words = (need + 63) & ~63ull, all = 64 + ((words + plen + 63) & ~63ull);
    if (s->used + all > ARGS) fatal("too many kernel arguments in one submission");
    if (s->n == s->cap && !(s->l = realloc(s->l, sizeof *s->l * (size_t)(s->cap = s->cap ? 2 * s->cap : 1024)))) fatal("out of memory");
    char *a = s->args + s->used + 64; s->used += all; // the chain's record, the buffers' addresses, then the parameters, which one of them points to
    memset(a - 64, 0, 64 + words); memcpy(a, b, 8 * (size_t)nb); ((uint64_t *)a)[at] = (uint64_t)(s->card + (a - s->args) + words); memcpy(a + words, par, plen);
    uint32_t *sizes = p->args > 256 ? (uint32_t *)(a + p->args - 256) : NULL; // the launch's size, where the kernel asks for it (code object v5)
    if (sizes) { sizes[0] = (uint32_t)g.x; sizes[1] = (uint32_t)g.y; sizes[2] = (uint32_t)g.z; const uint16_t of[3] = {(uint16_t)g.th, 1, 1}; memcpy(sizes + 3, of, 6); sizes[16] = 3; }
    s->l[s->n++] = (Launch){{.setup = 3, .workgroup_size_x = (uint16_t)g.th, .workgroup_size_y = 1, .workgroup_size_z = 1,
        .grid_size_x = (uint32_t)(g.x * g.th), .grid_size_y = (uint32_t)g.y, .grid_size_z = (uint32_t)g.z, .private_segment_size = p->priv,
        .group_segment_size = p->group, .kernel_object = p->object, .kernarg_address = s->card + (a - s->args)}, gpu_indirect, sizes, 0};
    gpu_indirect = 0;
    if (checks.prof) { timed = p->key; const int t = gpu_submit(); gpu_wait(t); p->t += gpu_time(t); p->n++; timed = NULL; gpu_begin(); }
}
void gpu_report(int steps) {
    double all = 0;
    for (struct Pipe *p = pipes; p < pipes + 512; p++) all += p->t;
    for (struct Pipe *p = pipes; p < pipes + 512; p++) {
        if (steps && p->n) fprintf(stderr, "%-24s %6d calls %8.3f ms/step %5.1f%%\n", p->key, p->n / steps, p->t * 1e3 / steps, 100 * p->t / all);
        p->t = p->n = 0;
    }
    if (steps) fprintf(stderr, "sum %.3f ms/step\n", all * 1e3 / steps);
}
