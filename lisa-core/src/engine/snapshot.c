// lisa-core: sessions saved, stashed and restored.
#include "engine.h"
#include <unistd.h>

static FILE *snap_open(const char *path, Snap *h) {
    FILE *f = fopen(path, "rb");
    if (!f) { fail("cannot open %s", path); return NULL; }
    if (fread(h, sizeof *h, 1, f) != 1 || memcmp(h->magic, "LISASNP1", 8) || strncmp(h->id, q4_identity(), sizeof h->id)) {
        fclose(f); fail("%s: not a snapshot of this model and cache format", path); return NULL;
    }
    return f;
}
static int snap_write(int s, FILE *f, int ref) {
    Snap h = {.magic = "LISASNP1", .len = S[s].len, .draft = S[s].draft};
    snprintf(h.id, sizeof h.id, "%s", q4_identity());
    memcpy(h.acc, S[s].acc, sizeof h.acc); memcpy(h.tries, S[s].tries, sizeof h.tries);
    return fwrite(&h, sizeof h, 1, f) != 1 || q4_snapshot(s, S[s].len, f, 1 | ref << 1);
}
int lisa_save(int s, const char *path) {
    if (s < 0 || s >= ns || !S[s].live) return fail("no session %d", s);
    settle(); // the GPU may still be writing the session
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return fail("cannot write %s", tmp);
    int bad = snap_write(s, f, 0);
    bad |= fclose(f) != 0;
    if (bad || rename(tmp, path)) { unlink(tmp); return fail("cannot write %s", path); }
    return 0;
}
int lisa_peek(const char *path, int *tok, int cap) {
    Snap h; FILE *f = snap_open(path, &h);
    if (!f) return -1;
    int n = h.len < cap ? h.len : cap, ok = fread(tok, sizeof(int), (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok ? h.len : fail("%s: truncated", path);
}
static int snap_read(int s, FILE *f, const Snap *h, const char *what, int ref) {
    if (h->len + DEPTH + 4 > q4_ctx) { fclose(f); return fail("%s: %d tokens do not fit the context (%d)", what, h->len, q4_ctx); }
    settle();
    lg_none();
    int bad = q4_snapshot(s, h->len, f, ref << 1);
    fclose(f);
    if (bad) { q4_clear(s); S[s].len = 0; S[s].draft = 0; return fail("%s: truncated", what); }
    S[s].fresh = 0; S[s].len = h->len; S[s].draft = h->draft; S[s].gpick = 0;
    memcpy(S[s].acc, h->acc, sizeof h->acc); memcpy(S[s].tries, h->tries, sizeof h->tries);
    return 0;
}
int lisa_restore(int s, const char *path) {
    if (s < 0 || s >= ns || !S[s].live) return fail("no session %d", s);
    Snap h; FILE *f = snap_open(path, &h);
    if (!f) return -1;
    return snap_read(s, f, &h, path, 0);
}
int lisa_stash(int s, void **data, size_t *bytes) {
    if (s < 0 || s >= ns || !S[s].live) return fail("no session %d", s);
    settle();
    char *p = NULL; size_t n = 0;
    FILE *f = open_memstream(&p, &n);
    if (!f) return fail("no memory for a cached state");
    int bad = snap_write(s, f, 1);
    bad |= fclose(f) != 0;
    if (bad) { free(p); return fail("no memory for a cached state"); }
    *data = p; *bytes = n;
    return 0;
}
int lisa_unstash(int s, const void *data, size_t bytes) {
    if (s < 0 || s >= ns || !S[s].live) return fail("no session %d", s);
    Snap h;
    FILE *f = bytes >= sizeof h ? fmemopen((void *)data, bytes, "rb") : NULL;
    if (!f || fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "LISASNP1", 8) || strncmp(h.id, q4_identity(), sizeof h.id)) {
        if (f) fclose(f);
        return fail("not a cached state of this model and cache format");
    }
    return snap_read(s, f, &h, "cached state", 1);
}
// A cached state's page references, q4_kv_pages(len) words, then its GPU state slot: the snapshot's last parts
static const uint32_t *stash_pages(const void *data, size_t bytes, int *np) {
    const Snap *h = data;
    if (!data || bytes < sizeof *h || memcmp(h->magic, "LISASNP1", 8) || strncmp(h->id, q4_identity(), sizeof h->id)) return NULL;
    *np = q4_kv_pages(h->len);
    if (bytes < sizeof *h + 4 * (size_t)*np + 4) return NULL;
    return (const uint32_t *)((const char *)data + bytes - 4 * (size_t)*np - 4);
}
void lisa_stash_free(void *data, size_t bytes) {
    int np; const uint32_t *ids = stash_pages(data, bytes, &np);
    if (ids) { q4_pages_free(ids, np); q4_state_free((int)ids[np]); }
    free(data);
}
size_t lisa_stash_size(const void *data, size_t bytes) { int np; return bytes + (stash_pages(data, bytes, &np) ? q4_state_bytes() : 0); }
int lisa_stash_save(const void *data, size_t bytes, const char *path) {
    int np; const uint32_t *ids = stash_pages(data, bytes, &np);
    if (!ids) return fail("not a cached state of this model and cache format");
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return fail("cannot write %s", tmp);
    const size_t head = bytes - 4 * (size_t)np - 4;
    int bad = fwrite(data, 1, head, f) != head || q4_pages_save(ids, np, f) || q4_state_save((int)ids[np], f);
    bad |= fclose(f) != 0;
    if (bad || rename(tmp, path)) { unlink(tmp); return fail("cannot write %s", path); }
    return 0;
}
void lisa_cache_pages(size_t bytes, int (*reclaim)(void)) { q4_cache_pages(bytes, reclaim); }
const int *lisa_stash_tokens(const void *data, size_t bytes, int *n) {
    const Snap *h = data;
    if (bytes < sizeof *h || bytes < sizeof *h + sizeof(int) * (size_t)h->len) return NULL;
    *n = h->len;
    return (const int *)((const char *)data + sizeof *h);
}
