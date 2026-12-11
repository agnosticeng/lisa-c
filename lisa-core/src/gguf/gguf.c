// lisa-core: GGUF parsing. The files stay mapped; tensors point into them.
#include "gguf.h"
#include <fcntl.h>
#include <glob.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const char *k; int kl, ty; const uint8_t *v; } KV;
static Ten ten[2048]; static int nten;
static KV kvs[128]; static int nkv;
uint8_t *fmap[3]; size_t fsz[3], fdat[3];
static const uint8_t *rp;
static uint64_t u64(void) { uint64_t v; memcpy(&v, rp, 8); rp += 8; return v; }
static uint32_t u32(void) { uint32_t v; memcpy(&v, rp, 4); rp += 4; return v; }
static const int vsz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
static void skip(int ty) {
    if (ty == 8) { rp += u64(); return; }
    if (ty != 9) { rp += vsz[ty]; return; }
    int at = u32(); uint64_t n = u64();
    if (at != 8 && at != 9) { rp += n * vsz[at]; return; }
    while (n--) skip(at);
}
static void map(int f, const char *path) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) die("cannot open %s", path);
    fsz[f] = (st.st_size + 16383) & ~16383ull;
    fmap[f] = mmap(0, fsz[f], PROT_READ, MAP_SHARED, fd, 0);
    if (fmap[f] == MAP_FAILED) die("cannot map %s", path);
    close(fd);
}
static void gguf(int f, const char *path) {
    map(f, path);
    rp = fmap[f];
    if (u32() != 0x46554747) die("%s: not GGUF", path);
    u32(); uint64_t nt = u64(), nk = u64();
    for (uint64_t i = 0; i < nk; i++) {
        KV kv; kv.kl = (int)u64(); kv.k = (const char *)rp; rp += kv.kl; kv.ty = u32(); kv.v = rp;
        if (f == 0) kvs[nkv++] = kv;
        skip(kv.ty);
    }
    for (uint64_t i = 0; i < nt; i++) {
        if (nten == 2048) die("%s: too many tensors", path);
        Ten *t = &ten[nten++]; int l = (int)u64();
        memcpy(t->name, rp, l); rp += l; t->f = f;
        int nd = u32(); t->ne[1] = t->ne[2] = t->ne[3] = 1;
        for (int d = 0; d < nd; d++) t->ne[d] = u64();
        t->ty = u32(); t->off = u64();
    }
    fdat[f] = ((rp - fmap[f]) + 31) & ~31ull;
}
const uint8_t *kv(const char *k, int *ty) {
    for (int i = 0; i < nkv; i++)
        if (kvs[i].kl == (int)strlen(k) && !memcmp(kvs[i].k, k, kvs[i].kl)) { *ty = kvs[i].ty; return kvs[i].v; }
    die("missing key %s", k); return 0;
}
int64_t kvi(const char *k) { int ty; const uint8_t *v = kv(k, &ty); int64_t r = 0; memcpy(&r, v, vsz[ty]); return r; }
const uint8_t *kva(const char *k, uint64_t *n) { int ty; rp = kv(k, &ty); rp += 4; *n = u64(); return rp; }
Ten *tn(const char *fmt, ...) {
    char s[64]; va_list v; va_start(v, fmt); vsnprintf(s, 64, fmt, v);
    for (int i = 0; i < nten; i++) if (!strcmp(ten[i].name, s)) return &ten[i];
    return 0;
}

float kvf(const char *k) { int ty; float f; memcpy(&f, kv(k, &ty), 4); return f; }

// The snapshot directory of a Hugging Face cache id org/name (its refs/main), into dir; 0 when not cached.
static int hf_snap(const char *id, char *dir, size_t n) {
    char repo[256], ref[64] = {0}, pat[1024];
    snprintf(repo, sizeof repo, "%s", id);
    char *c = strchr(repo, ':'); if (c) *c = 0;
    char d[600] = {0}; int k = snprintf(d, sizeof d, "%s/.cache/huggingface/hub/models--", getenv("HOME"));
    for (const char *s = repo; *s && k < (int)sizeof d - 3; s++) { if (*s == '/') d[k++] = '-', d[k++] = '-'; else d[k++] = *s; }
    snprintf(pat, sizeof pat, "%s/refs/main", d); FILE *f = fopen(pat, "r");
    if (!f) return 0;
    int ok = fgets(ref, sizeof ref, f) != NULL; fclose(f);
    if (!ok) return 0;
    ref[strcspn(ref, "\n")] = 0;
    snprintf(dir, n, "%s/snapshots/%s", d, ref);
    return 1;
}

void gguf_open(const char *model) {
    char p0[1024], p1[1024];
    if (strstr(model, ".gguf")) snprintf(p0, sizeof p0, "%s", model);
    else { // Hub id with quant: org/name:QUANT from the Hugging Face cache
        char quant[64] = "UD-Q4_K_M", dir[800], pat[1024];
        const char *c = strchr(model, ':'); if (c) snprintf(quant, sizeof quant, "%s", c + 1);
        if (!hf_snap(model, dir, sizeof dir)) die("model %s not in the Hugging Face cache", model);
        snprintf(pat, sizeof pat, "%s/%s/*.gguf", dir, quant);
        glob_t g; if (glob(pat, 0, 0, &g) || !g.gl_pathc) die("no GGUF matches %s", pat);
        snprintf(p0, sizeof p0, "%s", g.gl_pathv[0]); globfree(&g);
    }
    gguf(0, p0);
    snprintf(p1, sizeof p1, "%s", p0); char *s = strstr(p1, "00001-of-");
    if (s) { s[4] = '2'; gguf(1, p1); }
}

// The first number after key in [p, e), or -1.
static long jnum(const char *p, const char *e, const char *key) {
    size_t kl = strlen(key);
    for (; p + kl < e; p++) if (!memcmp(p, key, kl)) {
        for (p += kl; p < e && !(*p >= '0' && *p <= '9'); p++) {}
        return p < e ? strtol(p, 0, 10) : -1;
    }
    return -1;
}
static const char *jfind(const char *p, const char *e, const char *key) {
    size_t kl = strlen(key);
    for (; p + kl < e; p++) if (!memcmp(p, key, kl)) return p + kl;
    return 0;
}
int st_open(int f, const char *id, const char *prefix, char *cfg, size_t ncfg) {
    char dir[800], path[1024];
    size_t l = strlen(id);
    if (l > 12 && !strcmp(id + l - 12, ".safetensors")) { snprintf(path, sizeof path, "%s", id); snprintf(dir, sizeof dir, "%s", id); char *sl = strrchr(dir, '/'); if (sl) *sl = 0; else strcpy(dir, "."); }
    else {
        struct stat st;
        if (!stat(id, &st) && S_ISDIR(st.st_mode)) snprintf(dir, sizeof dir, "%s", id);
        else if (!hf_snap(id, dir, sizeof dir)) die("draft %s not in the Hugging Face cache", id);
        snprintf(path, sizeof path, "%s/model.safetensors", dir);
    }
    map(f, path);
    uint64_t n; memcpy(&n, fmap[f], 8);
    if (n > fsz[f] - 8) die("%s: not safetensors", path);
    fdat[f] = 8 + n;
    const char *p = (const char *)fmap[f] + 8, *e = p + n;
    int added = 0;
    while ((p = memchr(p, '"', e - p))) {
        const char *q = memchr(p + 1, '"', e - p - 1), *o, *c;
        if (!q || !(o = memchr(q, '{', e - q)) || !(c = memchr(o, '}', e - o))) break;
        char nm[96]; int nl = (int)(q - p - 1);
        if (nl > 80) nl = 80;
        memcpy(nm, p + 1, nl); nm[nl] = 0;
        p = c + 1;
        if (!strcmp(nm, "__metadata__")) continue;
        const char *dt = jfind(o, c, "\"dtype\""), *sh = jfind(o, c, "\"shape\""), *of = jfind(o, c, "\"data_offsets\"");
        if (!dt || !sh || !of) die("%s: tensor %s without dtype, shape or offsets", path, nm);
        if (nten == 2048) die("%s: too many tensors", path);
        Ten *t = &ten[nten++];
        if ((int)strlen(prefix) + nl >= (int)sizeof t->name) die("%s: tensor name %s too long", path, nm);
        snprintf(t->name, sizeof t->name, "%s%s", prefix, nm);
        const char *v = memchr(dt, '"', c - dt); // the dtype's value
        t->f = f; t->ty = v && !strncmp(v, "\"BF16\"", 6) ? 30 : v && !strncmp(v, "\"F32\"", 5) ? 0 : -1;
        if (t->ty < 0) die("%s: tensor %s is neither BF16 nor F32", path, nm);
        // shape [.., out, in] -> ne[0] = in
        long d[4] = {1, 1, 1, 1}; int nd = 0;
        const char *b = memchr(sh, '[', c - sh), *be = b ? memchr(b, ']', c - b) : 0;
        if (!be) die("%s: tensor %s: bad shape", path, nm);
        for (const char *r = b + 1; r < be && nd < 4;) {
            while (r < be && !(*r >= '0' && *r <= '9')) r++;
            if (r >= be) break;
            d[nd++] = strtol(r, (char **)&r, 10);
        }
        t->ne[0] = t->ne[1] = t->ne[2] = t->ne[3] = 1;
        for (int i = 0; i < nd; i++) t->ne[i] = d[nd - 1 - i];
        t->off = (uint64_t)jnum(of, c, "[");
        added++;
    }
    if (cfg && ncfg) {
        cfg[0] = 0;
        snprintf(path, sizeof path, "%s/config.json", dir);
        FILE *cf = fopen(path, "r");
        if (cf) { size_t r = fread(cfg, 1, ncfg - 1, cf); cfg[r] = 0; fclose(cf); }
    }
    return added;
}
long json_num(const char *s, const char *key) { return s ? jnum(s, s + strlen(s), key) : -1; }
