// lisa serve: the cached states, in memory and on disk, and where a prompt leaves them.
#include "serve.h"
#include <dirent.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

// The cached states, as Splash's prefix cache keeps them: a request resumes from the longest one whose tokens begin
// its prompt. Each is a session snapshot in memory (lisa_stash: its tokens, its recurrent states as int8 codes, its
// caches up to its length), within mem_max bytes; what leaves memory is written to the disk tier, as Splash's SSD
// cache writes the states its reclaim evicts.
typedef struct {
    void *data; size_t bytes;
    const int *tok; int n;      // its tokens, inside data
    int kind;
    long owner;                 // a checkpoint's request while it may still retire (0 once it stays)
    double used, made;
} Cache;
static Cache *cache;
static int ncache;
long mem_used, mem_max = -1; // -1: 8 GiB, or what the engine leaves (main)

// The disk tier: states that leave memory are snapshot files (the bytes of lisa_stash) in disk_dir, so they also
// outlive the server; the oldest files go past disk_max bytes.
typedef struct { char *path; int *tok, n; double used; long bytes; } Disk;
static Disk *disk;
static int ndisk;
char disk_dir[1024];
long disk_max = 32l << 30;
static double wall(void) { return (double)time(NULL); } // file times are wall clock
static void disk_use(int i) { disk[i].used = wall(); utimes(disk[i].path, NULL); } // recency survives a restart
static void disk_drop(int i) { unlink(disk[i].path); free(disk[i].path); free(disk[i].tok); disk[i] = disk[--ndisk]; }
static void disk_add(const char *path, const int *tok, int n, double used) {
    struct stat st;
    if (stat(path, &st)) return;
    disk = realloc(disk, sizeof *disk * (size_t)(ndisk + 1));
    disk[ndisk++] = (Disk){strdup(path), memcpy(malloc(sizeof(int) * (size_t)n), tok, sizeof(int) * (size_t)n), n, used, (long)st.st_size};
    long tot = 0;
    for (int i = 0; i < ndisk; i++) tot += disk[i].bytes;
    while (tot > disk_max && ndisk > 1) {
        int lru = 0;
        for (int i = 1; i < ndisk; i++) if (disk[i].used < disk[lru].used) lru = i;
        tot -= disk[lru].bytes; disk_drop(lru);
    }
}
void disk_init(void) {
    if (!disk_max) return;
    if (!*disk_dir) {
        const char *h = getenv("HOME");
        snprintf(disk_dir, sizeof disk_dir, "%s/.lisa", h ? h : "."); mkdir(disk_dir, 0755);
        strncat(disk_dir, "/cache", sizeof disk_dir - strlen(disk_dir) - 1);
    }
    mkdir(disk_dir, 0755);
    DIR *d = opendir(disk_dir);
    if (!d) { fprintf(stderr, "lisa serve: no disk cache: cannot open %s\n", disk_dir); disk_max = 0; return; }
    int cap = lisa_ctx(), *tok = malloc(sizeof(int) * (size_t)cap);
    for (struct dirent *e; (e = readdir(d));) {
        size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".lsnp")) continue;
        char p[2048]; snprintf(p, sizeof p, "%s/%s", disk_dir, e->d_name);
        struct stat st; int n = lisa_peek(p, tok, cap);
        if (n > 0 && n <= cap && !stat(p, &st)) disk_add(p, tok, n, (double)st.st_mtime); // another model's are left alone
    }
    closedir(d); free(tok);
    if (ndisk) fprintf(stderr, "lisa serve: %d cached prompts on disk (%s)\n", ndisk, disk_dir);
}
static void disk_write(const Cache *c) {
    if (!disk_max) return;
    for (int i = 0; i < ndisk; i++)
        if (disk[i].n == c->n && !memcmp(disk[i].tok, c->tok, sizeof(int) * (size_t)c->n)) { disk_use(i); return; }
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < c->n; i++) h = (h ^ (uint32_t)c->tok[i]) * 1099511628211ull;
    char p[2048];
    snprintf(p, sizeof p, "%s/%016llx-%d.lsnp", disk_dir, (unsigned long long)h, c->n);
    if (lisa_stash_save(c->data, c->bytes, p)) { fprintf(stderr, "lisa serve: disk cache: %s\n", lisa_error()); return; } // its pages' bytes
    disk_add(p, c->tok, c->n, wall());
}
Slot *slots[64];
int nslots;

static int running(long owner) { for (int i = 0; i < nslots; i++) if (slots[i]->uid == owner && !slots[i]->done) return 1; return 0; }
static void cache_drop(int i) { mem_used -= (long)lisa_stash_size(cache[i].data, cache[i].bytes); lisa_stash_free(cache[i].data, cache[i].bytes); cache[i] = cache[--ncache]; }
// Is state i history: superseded by a later state of its conversation (one made after it whose tokens extend it)?
static int history(int i) {
    for (int j = 0; j < ncache; j++)
        if (j != i && cache[j].kind == PT_STATE && cache[j].made > cache[i].made && cache[j].n > cache[i].n &&
            !memcmp(cache[j].tok, cache[i].tok, sizeof(int) * (size_t)cache[i].n)) return 1;
    return 0;
}
// The state that leaves memory first, in Splash's order (Cache::phaseAfter): the checkpoints no running request
// recovers from, oldest first; then history, oldest first; then every other state by recency.
static int victim(void) {
    int v = -1;
    for (int i = 0; i < ncache; i++)
        if (cache[i].kind == PT_CHECK && !running(cache[i].owner) && (v < 0 || cache[i].made < cache[v].made)) v = i;
    if (v >= 0) return v;
    for (int i = 0; i < ncache; i++)
        if (cache[i].kind == PT_STATE && history(i) && (v < 0 || cache[i].made < cache[v].made)) v = i;
    if (v >= 0) return v;
    for (int i = 0; i < ncache; i++) if (v < 0 || cache[i].used < cache[v].used) v = i;
    return v;
}
static void evict(int i) { disk_write(&cache[i]); cache_drop(i); }
// The KV pool at its budget: one cached state leaves memory, its pages with it (Splash's reclaim of the cache)
int reclaim(void) { if (!ncache) return 0; evict(victim()); return 1; }

// A session for tok[0..n): the longest cached state whose tokens begin it, restored (*reused tokens), or a new one.
// The rest is prefilled by the main loop, a chunk at a time between decode steps.
// An exact session needs at least one token appended: its first pick comes from the logits that append leaves.
static int longest(const int *tok, int n, int exact) { // the longest cached state that begins tok[0..n)
    int best = -1, bl = 0;
    for (int i = 0; i < ncache; i++) {
        Cache *c = &cache[i];
        if (c->n <= n - exact && c->n > bl && !memcmp(c->tok, tok, sizeof(int) * (size_t)c->n)) { best = i; bl = c->n; }
    }
    return best;
}
int start(const int *tok, int n, int exact, int *reused) {
    int best = longest(tok, n, exact), bl = best < 0 ? 0 : cache[best].n;
    int db = -1; // a longer prefix on disk
    for (int i = 0; i < ndisk; i++)
        if (disk[i].n <= n - exact && disk[i].n > bl && (db < 0 || disk[i].n > disk[db].n) && !memcmp(disk[i].tok, tok, sizeof(int) * disk[i].n)) db = i;
    int s = lisa_session();
    *reused = 0;
    if (s < 0) return -1;
    if (db >= 0) { // the restore's pages may make the cache let go of states (reclaim): indices found again after it
        char *path = strdup(disk[db].path);
        const int dn = disk[db].n, bad = lisa_restore(s, path);
        for (db = 0; db < ndisk && strcmp(disk[db].path, path); db++) {}
        free(path);
        if (!bad) { if (db < ndisk) disk_use(db); *reused = dn; return s; }
        fprintf(stderr, "lisa serve: disk cache: %s\n", lisa_error());
        if (db < ndisk) disk_drop(db);
        lisa_free(s); s = lisa_session(); // a failed restore leaves the session empty
        if (s < 0) return -1;
        best = longest(tok, n, exact);
    }
    if (best >= 0) {
        if (!lisa_unstash(s, cache[best].data, cache[best].bytes)) { cache[best].used = now(); *reused = cache[best].n; return s; }
        fprintf(stderr, "lisa serve: cached state: %s\n", lisa_error());
        cache_drop(best);
        lisa_free(s); s = lisa_session();
    }
    return s;
}
// A cached state already holding tok[0..n), touched (and made ordinary for kind PT_STATE): 1, or 0 if none.
int known(const int *tok, int n, int kind) {
    for (int i = 0; i < ncache; i++)
        if (cache[i].n == n && !memcmp(cache[i].tok, tok, sizeof(int) * (size_t)n)) {
            cache[i].used = now();
            if (kind == PT_STATE) cache[i].kind = PT_STATE, cache[i].owner = 0;
            return 1;
        }
    return 0;
}
static void keep_data(void *d, size_t b, const int *tok, int n, int kind, long owner) {
    int m;
    const int *t = lisa_stash_tokens(d, b, &m);
    if (!mem_max || !t || m <= 0 || (tok && (m != n || memcmp(t, tok, sizeof(int) * (size_t)n))) || known(t, m, kind)) { lisa_stash_free(d, b); return; }
    n = m;
    const long held = (long)lisa_stash_size(d, b); // with its recurrent states in GPU memory
    while (ncache && mem_used + held > mem_max) evict(victim());
    cache = realloc(cache, sizeof *cache * (size_t)(ncache + 1));
    double t0 = now();
    cache[ncache++] = (Cache){d, b, t, n, kind, owner, t0, t0};
    mem_used += held;
    while (ncache && mem_used > mem_max) evict(victim()); // one larger than the whole budget goes to the disk at once
}
// Session s's state at its length, kept as a cached state of this kind; its tokens are tok[0..n), or with tok NULL
// whatever the session holds.
void keep(int s, const int *tok, int n, int kind, long owner) {
    if (!tok) tok = lisa_tokens(s, &n); // a state the cache holds already is not serialized again (Splash publishes by reference)
    if (!mem_max || n <= 0 || known(tok, n, kind)) return;
    void *d; size_t b;
    if (!lisa_stash(s, &d, &b)) keep_data(d, b, tok, n, kind, owner);
}
// A cached state's bytes (lisa_stash's), taken over: kept unless it is not tok[0..n) (any tokens with tok NULL) or
// already known.
// Where a request's prefill keeps states, Splash's plan: its head (the system prompt and tools) at the head's last
// whole 32-token page; rolling checkpoints every 4096 tokens, none within one prefill chunk (2048 tokens) of where it
// resumed or of its replay boundary; its replay point at the last whole page before the generation prompt. Only
// points past where it resumed count. The next one past fill (its kind in *kind), or 0.
int next_point(const Slot *x, int *kind) {
    int r = x->replay > x->cached ? x->replay : x->np, best = 0;
    *kind = PT_STATE;
    if (!mem_max) return 0; // no cache: a prompt's forwards keep nothing
    if (x->head > x->cached && x->head > x->fill) best = x->head;
    for (int c = 4096; c <= r - 2048; c += 4096)
        if (c - x->cached >= 2048 && c > x->fill) {
            if (!best || c < best) best = c, *kind = PT_CHECK;
            break;
        }
    if (x->replay > x->cached && x->replay > x->fill && (!best || x->replay < best)) best = x->replay, *kind = PT_STATE;
    if (best && best == x->head) *kind = PT_STATE;
    return best;
}
// The state at fill, where a point of the plan ends a chunk, kept as Splash publishes it: a checkpoint retires the
// request's previous one; the head's state and the replay point keep the last checkpoint below them cached.
// d: the state at `at`, which the forward captured inside it (lisa_append_at); NULL: the session's own, at fill.
void publish(Slot *x, int kind, int at, void *d, size_t b) {
    for (int i = 0; i < ncache; i++)
        if (cache[i].kind == PT_CHECK && cache[i].owner == x->uid) {
            if (kind == PT_CHECK) { cache_drop(i); break; }
            cache[i].owner = 0;
        }
    if (d) keep_data(d, b, x->ptok, at, kind, kind == PT_CHECK ? x->uid : 0);
    else keep(x->s, x->ptok, x->fill, kind, kind == PT_CHECK ? x->uid : 0);
}
