// lisa-text: the pages of the key/value caches (models.h), as Splash's ops/PageStorage, engine/KvPool and KvCache keep them.
#include "models.h"
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif

struct Pool pool;
struct Extent extent[257];
static uint32_t extents, pages, free_pages, own_pages, most_pages; // own_pages: the sessions'
static int (*reclaim)(void); // lets go of one cached state when the pool is at its budget
// A page: its users, and its key when a cached state's full page (0: none): its tokens' hash after its parent's key
// (Splash's KvCache block dedup). Pages of one bucket are chained: next is a page + 1, or 0.
static struct { uint64_t key; uint32_t next, ref; } *page;
static uint32_t *free_list, bucket[1 << 16];
static struct { uint32_t *page; int n; } held[GSES]; // each session's pages

int part_io(void *p, size_t n, FILE *f, int write) { return (write ? fwrite(p, 1, n, f) : fread(p, 1, n, f)) == n ? 0 : -1; }
size_t ram_room(size_t mapped) {
#if TARGET_OS_IPHONE
    // what iOS still lets this app take, less 256 MiB for the app itself; mapped files do not count against it
    const size_t left = os_proc_available_memory(), app = (size_t)256 << 20;
    if (left) return left > app ? left - app : 0; // 0: the simulator, whose memory is the Mac's
#endif
    uint64_t mem; size_t ml = sizeof mem; sysctlbyname("hw.memsize", &mem, &ml, 0, 0);
    if (checks.ram) mem = (uint64_t)checks.ram << 30;
    const uint64_t rest = (uint64_t)8 << 30, gpu = gpu_room();
    uint64_t room = mem > rest ? mem - rest : 0;
    if (gpu < room) room = gpu;
    return room > mapped ? room - mapped : 0;
}

static uint32_t *bucket_of(uint64_t k) { return &bucket[(k * 0x9E3779B97F4A7C15ull) >> 48]; }
static void unkey(uint32_t g) {
    if (!page[g].key) return;
    uint32_t *at = bucket_of(page[g].key);
    while (*at != g + 1) at = &page[*at - 1].next;
    *at = page[g].next; page[g].key = 0;
}
static void pool_add(uint64_t at, uint8_t *h) {
    const uint64_t aligned = (at + 0xffff) & ~0xffffull;
    extent[extents].at = aligned; extent[extents++].host = h + (aligned - at);
    page = realloc(page, (pages + pool.extent) * sizeof *page); memset(page + pages, 0, pool.extent * sizeof *page);
    free_list = realloc(free_list, (pages + pool.extent) * sizeof *free_list);
    for (uint32_t i = pool.extent; i-- > 0;) free_list[free_pages++] = pages + i;
    pages += pool.extent;
}
void pages_init(int nsess, uint64_t at, size_t n, uint32_t most) {
    at = (at + 0xffff) & ~0xffffull;
    for (size_t i = 0; (i + 1) * pool.extent_bytes < n; i++) pool_add(at + i * pool.extent_bytes, host(at + i * pool.extent_bytes));
    most_pages = own_pages = most ? most : pages;
    for (int i = 0; i < nsess; i++) held[i].page = malloc(pool.table * sizeof(uint32_t));
}
void pages_reset(void) {
    for (int i = 0; i < GSES; i++) free(held[i].page);
    free(page); free(free_list);
    page = NULL; free_list = NULL; reclaim = NULL;
    memset(held, 0, sizeof held); memset(bucket, 0, sizeof bucket); memset(extent, 0, sizeof extent); memset(&pool, 0, sizeof pool);
    extents = pages = free_pages = own_pages = most_pages = 0;
}
void pages_cache(size_t bytes, int (*fn)(void)) { most_pages = own_pages + (uint32_t)(bytes / pool.extent_bytes) * pool.extent; reclaim = fn; }

static uint32_t page_take(void) {
    while (!free_pages) { // a new extent within the budget, or the cache lets go of a state (Splash's reclaim)
        void *h; uint64_t a = 0;
        if (pages + pool.extent <= most_pages && extents < 256 && (a = gpu_extent(pool.extent_bytes + 0x10000, &h, 1))) pool_add(a, h);
        else if (!reclaim || !reclaim()) fatal("the KV pool is full (%u pages)", pages);
    }
    const uint32_t g = free_list[--free_pages];
    page[g].ref = 1;
    return g;
}
static uint32_t page_new(const uint32_t *from) { // a page of its own: from's bytes, or zeros (KvPool::clearPage)
    const uint32_t g = page_take();
    for (uint32_t i = 0; i < pool.parts; i++) { const Part d = pool.part(g, (int)i); if (from) memcpy(d.at, pool.part(*from, (int)i).at, d.n); else memset(d.at, 0, d.n); }
    return g;
}
static void page_drop(uint32_t g) { if (!--page[g].ref) { unkey(g); free_list[free_pages++] = g; } }
static void page_put(int s, int i, uint32_t g) { pool.put(s, i, g); held[s].page[i] = g; }
void pages_need(int s, int first, int end) {
    const int K = (int)pool.tokens;
    if (end > (int)pool.table * K) end = (int)pool.table * K;
    for (int i = first / K; i < held[s].n; i++) {
        const uint32_t old = held[s].page[i];
        if (page[old].ref == 1) { unkey(old); continue; } // its own page, written: no cached block any more
        page_put(s, i, page_new(i * K < first ? &old : NULL)); page_drop(old);
    }
    while (held[s].n * K < end) page_put(s, held[s].n, page_new(NULL)), held[s].n++;
}
void pages_drop(int s) { while (held[s].n) page_drop(held[s].page[--held[s].n]); }
void pages_copy(int d, int s, int n) { // the pages wholly before n shared, the one of position n copied
    const int K = (int)pool.tokens;
    pages_drop(d);
    for (int i = 0; i <= n / K && i < held[s].n; i++) {
        uint32_t g = held[s].page[i];
        if (i < n / K) page[g].ref++; else g = page_new(&g);
        page_put(d, i, g); held[d].n = i + 1;
    }
}
static int page_io(uint32_t g, FILE *f, int write) {
    for (uint32_t i = 0; i < pool.parts; i++) { const Part p = pool.part(g, (int)i); if (part_io(p.at, p.n, f, write)) return -1; }
    return 0;
}
int pages_of(int n) { return ((n + 8 < sess_ctx ? n + 8 : sess_ctx) + (int)pool.tokens - 1) / (int)pool.tokens; }
void pages_free(const uint32_t *ids, int np) { for (int i = 0; i < np; i++) if (ids[i] < pages && page[ids[i]].ref) page_drop(ids[i]); }
int pages_save(const uint32_t *ids, int np, FILE *f) { for (int i = 0; i < np; i++) if (page_io(ids[i], f, 1)) return -1; return 0; }
// A full page the session holds, under its key k: a page the cache has under it already takes its place
// (KvCache::insert's writer), else it becomes the cache's.
static void page_share(int s, int i, uint64_t k) {
    const uint32_t g = held[s].page[i];
    uint32_t *b = bucket_of(k), h = *b;
    while (h && page[h - 1].key != k) h = page[h - 1].next;
    if (h && h - 1 != g) { page[h - 1].ref++; page_put(s, i, h - 1); page_drop(g); }
    else if (!h && !page[g].key) { page[g].key = k; page[g].next = *b; *b = g + 1; }
}
int pages_io(int s, int n, FILE *f, int write, int ref) { // references: a cached state in memory (Splash's KvCache: the blocks shared)
    const int np = pages_of(n), K = (int)pool.tokens, *tok = sess_tokens(s);
    uint64_t k = 0;
    if (!write) pages_drop(s);
    if (write || !ref) pages_need(s, write ? np * K : 0, np * K);
    for (int i = 0; i < np; i++) {
        if (!ref) { if (page_io(held[s].page[i], f, write)) return -1; continue; }
        if (write && (i + 1) * K <= n) {
            k ^= 1469598103934665603ull; // FNV-1a over the parent's key and the page's tokens
            for (int t = 0; t < K; t++) k = (k ^ (uint32_t)tok[i * K + t]) * 1099511628211ull;
            k += !k;
            page_share(s, i, k);
        }
        uint32_t g = write ? held[s].page[i] : 0;
        if (part_io(&g, 4, f, write) || g >= pages || !page[g].ref) return -1;
        if (!write) page_put(s, i, g), held[s].n = i + 1;
        page[g].ref++;
    }
    return 0;
}
