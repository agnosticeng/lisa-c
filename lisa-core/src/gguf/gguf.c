// lisa-core: GGUF and safetensors parsing. The files stay mapped; tensors point into them.
#include "gguf.h"
#include <fcntl.h>
#include <glob.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

uint8_t *fmap[4]; size_t fsz[4], fdat[4];
static Ten ten[2048]; static int nten;
static struct { const char *k; int kl, ty; const uint8_t *v; } kvs[128]; static int nkv;
static Ten *ten_new(int f) {
    if (nten == 2048) fatal("too many tensors");
    ten[nten] = (Ten){.f = f, .ne = {1, 1, 1, 1}};
    return &ten[nten++];
}
static const uint8_t *rp; // the reader's place
static uint64_t u64(void) { uint64_t v; memcpy(&v, rp, 8); rp += 8; return v; }
static uint32_t u32(void) { uint32_t v; memcpy(&v, rp, 4); rp += 4; return v; }
enum { STRING = 8, ARRAY = 9 };
static const uint8_t vsz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}; // a value's bytes by type
static void skip(int ty) {
    if (ty == STRING) { const uint64_t n = u64(); rp += n; return; }
    if (ty != ARRAY) { rp += vsz[ty]; return; }
    const int of = (int)u32(); const uint64_t n = u64();
    for (uint64_t i = 0; i < n; i++) skip(of);
}
static void map(int f, const char *path) {
    const int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) fatal("cannot open %s", path);
    fsz[f] = (st.st_size + 16383) & ~16383ull;
    fmap[f] = mmap(0, fsz[f], PROT_READ, MAP_SHARED, fd, 0);
    if (fmap[f] == MAP_FAILED) fatal("cannot map %s", path);
    close(fd);
}
static void gguf(int f, const char *path) {
    map(f, path);
    rp = fmap[f];
    if (u32() != 0x46554747) fatal("%s: not GGUF", path);
    u32(); const uint64_t nt = u64(), nk = u64();
    for (uint64_t i = 0; i < nk; i++) {
        const int kl = (int)u64(); const char *k = (const char *)rp; rp += kl;
        const int ty = (int)u32();
        if (!f && nkv < 128) kvs[nkv].k = k, kvs[nkv].kl = kl, kvs[nkv].ty = ty, kvs[nkv++].v = rp;
        skip(ty);
    }
    for (uint64_t i = 0; i < nt; i++) {
        Ten *t = ten_new(f);
        const size_t l = u64();
        memcpy(t->name, rp, l < 63 ? l : 63); rp += l;
        const int nd = (int)u32();
        for (int d = 0; d < nd; d++) t->ne[d] = (int64_t)u64();
        t->ty = (int)u32(); t->off = u64();
    }
    fdat[f] = ((size_t)(rp - fmap[f]) + 31) & ~31ull;
}
static int kv_find(const char *k) {
    for (int i = 0; i < nkv; i++) if (kvs[i].kl == (int)strlen(k) && !memcmp(kvs[i].k, k, kvs[i].kl)) return i;
    fatal("missing key %s", k);
}
const void *kv(const char *k) { return kvs[kv_find(k)].v; }
int64_t kvi(const char *k) { const int i = kv_find(k); int64_t r = 0; memcpy(&r, kvs[i].v, vsz[kvs[i].ty]); return r; }
float kvf(const char *k) { float f; memcpy(&f, kv(k), 4); return f; }
const void *kva(const char *k, uint64_t *n) { rp = (const uint8_t *)kv(k) + 4; *n = u64(); return rp; }
Ten *tn_at(int i) { return i < nten ? &ten[i] : NULL; }
Ten *tn(const char *fmt, ...) {
    char s[64]; va_list v; va_start(v, fmt); vsnprintf(s, sizeof s, fmt, v); va_end(v);
    for (int i = 0; i < nten; i++) if (!strcmp(ten[i].name, s)) return &ten[i];
    return NULL;
}

// The snapshot directory of a Hugging Face cache id org/name[:QUANT] (its refs/main)
static void hf_snap(const char *id, char *dir, size_t n) {
    char repo[600], ref[64] = "";
    int k = snprintf(repo, sizeof repo, "%s/.cache/huggingface/hub/models--", getenv("HOME"));
    for (const char *s = id; *s && *s != ':' && k < (int)sizeof repo - 3; s++) if (*s == '/') repo[k++] = '-', repo[k++] = '-'; else repo[k++] = *s;
    repo[k] = 0;
    snprintf(dir, n, "%s/refs/main", repo);
    FILE *f = fopen(dir, "r");
    if (!f || !fgets(ref, sizeof ref, f)) fatal("model %s not in the Hugging Face cache", id);
    fclose(f);
    snprintf(dir, n, "%s/snapshots/%.*s", repo, (int)strcspn(ref, "\n"), ref);
}
static char model_dir[1024];
void gguf_close(void) {
    for (int f = 0; f < 4; f++) {
        if (fmap[f] && fmap[f] != MAP_FAILED) munmap(fmap[f], fsz[f]);
        fmap[f] = NULL; fsz[f] = fdat[f] = 0;
    }
    nten = nkv = 0; *model_dir = 0;
}
// A split model published without its second file (ISTA-DASLab's Qwen 4 quants share one n-gram table): a table of the folder
// ngram beside it, else unsloth's from the cache, one file for all its quants up to Q4; the smallest where there are several
static int smallest(const char *pattern, char *path, size_t n) {
    glob_t g = {0}; struct stat st; off_t least = 0;
    glob(pattern, 0, 0, &g);
    for (size_t i = 0; i < g.gl_pathc; i++) if (!stat(g.gl_pathv[i], &st) && (!least || st.st_size < least)) least = st.st_size, snprintf(path, n, "%s", g.gl_pathv[i]);
    globfree(&g);
    return least > 0;
}
static void second(char *path, size_t n) {
    char at[1100]; const char *home = getenv("HOME"), *name = strrchr(path, '/');
    snprintf(at, sizeof at, "%.*sngram/*ngram*.gguf", name ? (int)(name - path) + 1 : 0, path);
    if (smallest(at, path, n)) return;
    snprintf(at, sizeof at, "%s/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-*/*-00002-of-00002.gguf", home ? home : "");
    if (smallest(at, path, n)) return;
    fatal("%s is missing, the n-gram table: hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-BF16.gguf", name ? name + 1 : path);
}
int gguf_file(int f, const char *model, const char *quant) {
    char path[1024]; glob_t g = {0};
    snprintf(path, sizeof path, "%s", model);
    if (!strstr(model, ".gguf")) {
        const char *given = strchr(model, ':');
        hf_snap(model, path, sizeof path);
        const size_t l = strlen(path);
        quant = given ? given + 1 : quant;
        snprintf(path + l, sizeof path - l, "/%s/*.gguf", quant); // a directory a quant, or files beside each other: name-QUANT.gguf
        if (glob(path, 0, 0, &g) || !g.gl_pathc) snprintf(path + l, sizeof path - l, "/*-%s.gguf", quant), glob(path, 0, 0, &g);
        if (!g.gl_pathc) snprintf(path + l, sizeof path - l, "/*-%s-00001-of-*.gguf", quant), glob(path, 0, 0, &g);
        if (!g.gl_pathc) fatal("no GGUF matches %s", path);
        size_t best = 0; // the shortest: Q4_0 is not QAD-Q4_0
        for (size_t i = 1; i < g.gl_pathc; i++) if (strlen(g.gl_pathv[i]) < strlen(g.gl_pathv[best])) best = i;
        snprintf(path, sizeof path, "%s", g.gl_pathv[best]); globfree(&g);
    }
    gguf(f, path);
    const char *name = strrchr(path, '/');
    if (!f) snprintf(model_dir, sizeof model_dir, "%.*s", name ? (int)(name - path) : 1, name ? path : ".");
    char *shard = strstr(path, "00001-of-");
    if (!shard) return 1;
    shard[4] = '2';
    if (access(path, F_OK)) second(path, sizeof path);
    gguf(f + 1, path);
    return 2;
}
int gguf_open(const char *model) { return gguf_file(0, model, "UD-Q4_K_M"); }

static int vision_path(char *path, size_t n) {
    static const char *const at[2] = {"%s/mmproj*.gguf", "%s/../mmproj*.gguf"}; // BF16 sorts before F16 and F32
    for (int i = 0; i < 2; i++) {
        glob_t g = {0}; char all[1100]; snprintf(all, sizeof all, at[i], model_dir);
        const int found = !glob(all, 0, 0, &g) && g.gl_pathc;
        if (found) snprintf(path, n, "%s", g.gl_pathv[0]);
        globfree(&g);
        if (found) return 1;
    }
    return 0;
}
int gguf_sees(void) { char path[1100]; return vision_path(path, sizeof path); }
int gguf_vision(void) {
    char path[1100];
    if (!vision_path(path, sizeof path)) fatal("no vision file (mmproj-*.gguf) beside the model: it reads no images");
    gguf(3, path);
    return 3;
}

static char *text(const char *path) { // a small file's text
    FILE *f = fopen(path, "r");
    if (!f) fatal("cannot open %s", path);
    char *b = calloc(1, 1 << 16);
    fread(b, 1, (1 << 16) - 1, f); fclose(f);
    return b;
}
const char *st_open(int f, const char *id) {
    char dir[1024], path[1100]; struct stat st;
    snprintf(dir, sizeof dir, "%s", id);
    const size_t l = strlen(id);
    if (l > 12 && !strcmp(id + l - 12, ".safetensors")) { char *s = strrchr(dir, '/'); if (s) *s = 0; else strcpy(dir, "."); snprintf(path, sizeof path, "%s", id); }
    else {
        if (stat(id, &st) || !S_ISDIR(st.st_mode)) hf_snap(id, dir, sizeof dir);
        snprintf(path, sizeof path, "%s/model.safetensors", dir);
    }
    map(f, path);
    const uint64_t n = *(const uint64_t *)fmap[f];
    if (n > fsz[f] - 8) fatal("%s: not safetensors", path);
    fdat[f] = 8 + n;
    // the header: {"name":{"dtype":"BF16","shape":[rows,columns],"data_offsets":[from,to]},...}
    char *h = strndup((const char *)fmap[f] + 8, n);
    for (char *p = h, *q, *e; (p = strchr(p, '"')) && (q = strchr(p + 1, '"')) && (e = strchr(q, '}')); p = e + 1) {
        *q = *e = 0;
        const char *bf = strstr(q + 1, "\"BF16\""), *shape = strstr(q + 1, "\"shape\""), *at = strstr(q + 1, "\"data_offsets\"");
        if (!strcmp(p + 1, "__metadata__")) continue;
        if (!shape || !at || !(shape = strchr(shape, '[')) || !(at = strchr(at, '[')) || (!bf && !strstr(q + 1, "\"F32\""))) fatal("%s: tensor %s is neither BF16 nor F32", path, p + 1);
        Ten *t = ten_new(f);
        snprintf(t->name, sizeof t->name, "df.%s", p + 1);
        t->ty = bf ? 30 : 0; t->off = strtoull(at + 1, NULL, 10);
        for (char *c = (char *)shape; *c && *c != ']' && c[1] != ']'; ) { memmove(t->ne + 1, t->ne, 3 * sizeof *t->ne); t->ne[0] = strtol(c + 1, &c, 10); } // the last is the row's
    }
    free(h);
    snprintf(path, sizeof path, "%s/config.json", dir);
    return text(path);
}
