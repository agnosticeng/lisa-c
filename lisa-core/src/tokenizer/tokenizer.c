// lisa-core: byte-level BPE tokenizer.
#include "tokenizer.h"
#include "../gguf/gguf.h"

static const char **vs; static int *vl, *vh, nv; static uint8_t *vt;
static const char **ms; static int *ml, *mh;
#define HN (1 << 20)
static uint64_t fnv(const char *s, int n) { uint64_t h = 1469598103934665603ull; while (n--) h = (h ^ (uint8_t)*s++) * 1099511628211ull; return h; }
static void hput(int *h, const char *s, int n, int id) { uint64_t i = fnv(s, n) & (HN - 1); while (h[i]) i = (i + 1) & (HN - 1); h[i] = id + 1; }
static int hget(int *h, const char **ss, int *ll, const char *s, int n) {
    for (uint64_t i = fnv(s, n) & (HN - 1); h[i]; i = (i + 1) & (HN - 1))
        if (ll[h[i] - 1] == n && !memcmp(ss[h[i] - 1], s, n)) return h[i] - 1;
    return -1;
}
static int b2u[256], u2b[512];
static int special0; // the first control token
void tok_set(int n, const char **s, int *l, uint8_t *type, int nm, const char **m, int *mlen) {
    nv = n; vs = s; vl = l; vt = type; ms = m; ml = mlen; vh = calloc(HN, 4); mh = calloc(HN, 4);
    for (int i = 0; i < nv; i++) hput(vh, vs[i], vl[i], i);
    for (int i = 0; i < nm; i++) hput(mh, ms[i], ml[i], i);
    for (special0 = 0; special0 < nv && vt[special0] != 3; special0++) {}
    for (int b = 0, k = 0; b < 256; b++) { b2u[b] = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : 256 + k++; u2b[b2u[b]] = b; }
}
static const char **strings(const char *k, uint64_t *n, int **l) { // a string array of the metadata
    const uint8_t *p = kva(k, n); const char **s = malloc(*n * sizeof *s); *l = malloc(*n * 4);
    for (uint64_t i = 0; i < *n; i++) { (*l)[i] = (int)*(uint64_t *)p; s[i] = (const char *)p + 8; p += 8 + (*l)[i]; }
    return s;
}
void tok_init(void) {
    uint64_t n, nm, nt; int *l, *m;
    const char **s = strings("tokenizer.ggml.tokens", &n, &l), **t = strings("tokenizer.ggml.merges", &nm, &m);
    const int32_t *ty = (const int32_t *)kva("tokenizer.ggml.token_type", &nt); uint8_t *type = malloc(n);
    for (uint64_t i = 0; i < n; i++) type[i] = (uint8_t)ty[i];
    tok_set((int)n, s, l, type, (int)nm, t, m);
}
static int u8dec(const char *s, int *c) {
    uint8_t b = s[0];
    if (b < 0x80) { *c = b; return 1; }
    int n = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : 2; *c = b & (0x7F >> n);
    for (int i = 1; i < n; i++) *c = (*c << 6) | (s[i] & 63);
    return n;
}
static int u8enc(int c, char *o) {
    if (c < 0x80) { o[0] = c; return 1; }
    if (c < 0x800) { o[0] = 0xC0 | c >> 6; o[1] = 0x80 | (c & 63); return 2; }
    o[0] = 0xE0 | c >> 12; o[1] = 0x80 | ((c >> 6) & 63); o[2] = 0x80 | (c & 63); return 3;
}
static int cat(int c) { // 0 symbol, 1 letter or mark, 2 number, 3 space
    if (c < 128) return ((c | 32) >= 'a' && (c | 32) <= 'z') ? 1 : (c >= '0' && c <= '9') ? 2 : (c == ' ' || (c >= 9 && c <= 13)) ? 3 : 0;
    if (c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return 3;
    if ((c >= 0x660 && c <= 0x669) || (c >= 0xFF10 && c <= 0xFF19) || c == 0xB2 || c == 0xB3 || c == 0xB9 ||
        (c >= 0xBC && c <= 0xBE) || c == 0x2070 || (c >= 0x2074 && c <= 0x2079) || (c >= 0x2080 && c <= 0x2089) || (c >= 0x2150 && c <= 0x2189) ||
        (c >= 0x2460 && c <= 0x249B) || (c >= 0x24EA && c <= 0x24FF) || (c >= 0x2776 && c <= 0x2793)) return 2; // fractions, sub- and superscripts, circled
    if ((c >= 0xA1 && c <= 0xBF && c != 0xAA && c != 0xB5 && c != 0xBA) || c == 0xD7 || c == 0xF7 || (c >= 0x2010 && c <= 0x2BFF) ||
        (c >= 0x3001 && c <= 0x303F) || (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) ||
        (c >= 0xFF5B && c <= 0xFF65) || c >= 0x1F000) return 0;
    return 1;
}
static int bpe(const char *s, int n, int *out) {
    char w[4096]; int wn = 0, st[1024], ln[1024], m = 0;
    for (int i = 0; i < n && wn < 4000; i++) wn += u8enc(b2u[(uint8_t)s[i]], w + wn);
    int id = hget(vh, vs, vl, w, wn);
    if (id >= 0 && vt[id] != 3) { out[0] = id; return 1; }
    for (int i = 0; i < wn && m < 1024; m++) { int c; st[m] = i; ln[m] = u8dec(w + i, &c); i += ln[m]; }
    for (;;) {
        int best = -1, br = 1 << 30; char pair[512];
        for (int k = 0; k + 1 < m; k++) {
            int pl = ln[k] + 1 + ln[k + 1]; if (pl > 500) continue;
            memcpy(pair, w + st[k], ln[k]); pair[ln[k]] = ' '; memcpy(pair + ln[k] + 1, w + st[k + 1], ln[k + 1]);
            int r = hget(mh, ms, ml, pair, pl);
            if (r >= 0 && r < br) { br = r; best = k; }
        }
        if (best < 0) break;
        ln[best] += ln[best + 1]; m--;
        for (int k = best + 1; k < m; k++) { st[k] = st[k + 1]; ln[k] = ln[k + 1]; }
    }
    int k = 0;
    for (int i = 0; i < m; i++) if ((id = hget(vh, vs, vl, w + st[i], ln[i])) >= 0 && vt[id] != 3) out[k++] = id;
    return k;
}
static int split(const char *s, int n, int i) { // end of the pre-token starting at i
    int c0, l0 = u8dec(s + i, &c0), c, k;
#define CP(j) (u8dec(s + (j), &c), c)
    if (c0 == '\'' && i + 1 < n) {
        int a = s[i + 1] | 32, b = i + 2 < n ? s[i + 2] | 32 : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
    k = (cat(c0) != 1 && cat(c0) != 2 && c0 != '\r' && c0 != '\n') ? i + l0 : i;
    if (k < n && cat(CP(k)) == 1) { while (k < n && cat(CP(k)) == 1) k += u8dec(s + k, &c); return k; }
    if (cat(c0) == 2) return i + l0;
    k = c0 == ' ' ? i + 1 : i;
    if (k < n && cat(CP(k)) == 0) {
        while (k < n && cat(CP(k)) == 0) k += u8dec(s + k, &c);
        while (k < n && (s[k] == '\r' || s[k] == '\n')) k++;
        return k;
    }
    int e = i, nl = i, last = 0;
    while (e < n && cat(CP(e)) == 3) { last = u8dec(s + e, &c); e += last; if (c == '\r' || c == '\n') nl = e; }
    if (nl > i) return nl;
    if (e == n || e - last == i) return e;
    return e - last;
}
int tokenize(const char *s, int n, int special, int *out) {
    int k = 0;
    for (int i = 0; i < n;) {
        int sp = -1, sl = 0, e = special ? i : n;
        for (; e < n; e++) if (s[e] == '<') { // control tokens are matched verbatim
            for (int t = special0; t < nv; t++) if (vt[t] == 3 && vl[t] > sl && e + vl[t] <= n && !memcmp(s + e, vs[t], vl[t])) { sp = t; sl = vl[t]; }
            if (sp >= 0) break;
        }
        for (int j = i; j < e;) {
            int x = split(s, e, j);
            while (x - j > 1000) { // bpe works on pieces of at most 1000 bytes: cut long runs on a character boundary
                int c = j + 1000;
                while (c > j + 1 && ((uint8_t)s[c] & 0xC0) == 0x80) c--;
                k += bpe(s + j, c - j, out + k); j = c;
            }
            k += bpe(s + j, x - j, out + k); j = x;
        }
        if (sp >= 0) out[k++] = sp;
        i = e + sl;
    }
    return k;
}
int tok_control(int id) { return id >= 0 && id < nv && vt[id] == 3; }
int tok_piece(int id, char *b, int cap) {
    int n = 0;
    if (id < 0 || id >= nv) return 0;
    if (vt[id] == 3) { for (; n < vl[id] && n < cap; n++) b[n] = vs[id][n]; return n; }
    for (int i = 0, c; i < vl[id] && n < cap;) { i += u8dec(vs[id] + i, &c); b[n++] = c < 512 ? (char)u2b[c] : '?'; }
    return n;
}

