// lisa-text: sessions' states cached in memory, saved to files and restored.
#include "engine.h"
#include "snapshot.h"
#include <unistd.h>

// A snapshot: a header (magic, the model's identity, the length, the draft flag and the acceptance statistics), then the
// session's memory for its tokens (model->stash), whose first part is the tokens themselves. A cached state ends in its
// references: its KV pages, pages_of(len) words, and its recurrent states' GPU slot; a file holds their bytes there.
typedef struct { char magic[8], id[120]; int len, draft; float acc[DEPTH], tries[DEPTH]; } Snap;
static const char magic[9] = "LISASNP1";
static int ours(const Snap *h) { return !memcmp(h->magic, magic, 8) && !strncmp(h->id, model->identity(), sizeof h->id); }

int stash(int s, int cap, int len, void **data, size_t *bytes) {
    ENTRY(-1)
    settle(); // the GPU may still be writing the session; its states quantize on it
    Snap h = {.len = len, .draft = !cap && S[s].draft}; // a captured state holds no pending draft
    memcpy(h.magic, magic, 8); snprintf(h.id, sizeof h.id, "%s", model->identity());
    memcpy(h.acc, S[s].acc, sizeof h.acc); memcpy(h.tries, S[s].tries, sizeof h.tries);
    char *p = NULL; size_t n = 0;
    FILE *f = open_memstream(&p, &n);
    int bad = !f || fwrite(&h, sizeof h, 1, f) != 1 || model->stash(s, cap, len, f);
    if (f) bad |= fclose(f) != 0;
    if (bad) { free(p); return fail("no memory for a cached state"); }
    *data = p; *bytes = n;
    return 0;
}
int lisa_stash(int s, void **data, size_t *bytes) { return session_ok(s) ? stash(s, 0, S[s].len, data, bytes) : -1; }

// A snapshot into session s (a cached state: ref) from f, which it closes; f NULL: it could not be opened
static int restore(int s, FILE *f, const char *what, int ref) {
    ENTRY(-1)
    Snap h;
    int r = -1;
    if (!f || fread(&h, sizeof h, 1, f) != 1 || !ours(&h)) fail("%s: not a snapshot of this model and cache format", what);
    else if (h.len + DEPTH + 4 > sess_ctx) fail("%s: %d tokens do not fit the context (%d)", what, h.len, sess_ctx);
    else if (session_ok(s)) {
        settle(); lg_none();
        r = model->unstash(s, h.len, f, ref);
        if (r) model->clear(s), h.len = h.draft = 0, fail("%s: truncated", what);
        S[s].fresh = S[s].gpick = 0; S[s].len = h.len; S[s].draft = h.draft;
        memcpy(S[s].acc, h.acc, sizeof h.acc); memcpy(S[s].tries, h.tries, sizeof h.tries);
    }
    if (f) fclose(f);
    return r;
}
int lisa_restore(int s, const char *path) { return restore(s, fopen(path, "rb"), path, 0); }
int lisa_unstash(int s, const void *data, size_t bytes) { return restore(s, bytes ? fmemopen((void *)data, bytes, "rb") : NULL, "cached state", 1); }
int lisa_peek(const char *path, int *tok, int cap) {
    Snap h; FILE *f = fopen(path, "rb");
    int ok = f && fread(&h, sizeof h, 1, f) == 1 && ours(&h);
    const size_t n = ok ? (size_t)(h.len < cap ? h.len : cap) : 0;
    ok = ok && fread(tok, sizeof(int), n, f) == n;
    if (f) fclose(f);
    return ok ? h.len : fail("%s: not a snapshot of this model and cache format", path);
}

static const uint32_t *references(const void *data, size_t bytes, int *np) {
    const Snap *h = data;
    if (!data || bytes < sizeof *h || !ours(h)) return NULL;
    *np = pages_of(h->len);
    const size_t tail = 4 * (size_t)*np + 4;
    return bytes < sizeof *h + tail ? NULL : (const uint32_t *)((const char *)data + bytes - tail);
}
void lisa_stash_free(void *data, size_t bytes) {
    int np; const uint32_t *ref = references(data, bytes, &np);
    if (ref) pages_free(ref, np), model->state_free((int)ref[np]);
    free(data);
}
size_t lisa_stash_size(const void *data, size_t bytes) { int np; return bytes + (references(data, bytes, &np) ? model->state_bytes() : 0); }
int lisa_stash_save(const void *data, size_t bytes, const char *path) {
    int np; const uint32_t *ref = references(data, bytes, &np);
    if (!ref) return fail("not a cached state of this model and cache format");
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    const size_t head = (size_t)((const char *)ref - (const char *)data);
    FILE *f = fopen(tmp, "wb");
    int bad = !f || fwrite(data, 1, head, f) != head || pages_save(ref, np, f) || model->state_save((int)ref[np], f);
    if (f) bad |= fclose(f) != 0;
    if (!bad && !rename(tmp, path)) return 0;
    unlink(tmp);
    return fail("cannot write %s", path);
}
int lisa_save(int s, const char *path) {
    void *data; size_t bytes;
    if (lisa_stash(s, &data, &bytes)) return -1;
    const int r = lisa_stash_save(data, bytes, path);
    lisa_stash_free(data, bytes);
    return r;
}
const int *lisa_stash_tokens(const void *data, size_t bytes, int *n) {
    const Snap *h = data;
    if (bytes < sizeof *h || bytes < sizeof *h + sizeof(int) * (size_t)h->len) return NULL;
    *n = h->len;
    return (const int *)(h + 1);
}
void lisa_cache_pages(size_t bytes, int (*reclaim)(void)) { pages_cache(bytes, reclaim); }
