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
static int digits = 1; // the most digits of a pre-token
void tok_set(int n, const char **s, int *l, uint8_t *type, int nm, const char **m, int *mlen) {
    nv = n; vs = s; vl = l; vt = type; ms = m; ml = mlen; vh = calloc(HN, 4); mh = calloc(HN, 4);
    for (int i = 0; i < nv; i++) hput(vh, vs[i], vl[i], i);
    for (int i = 0; i < nm; i++) hput(mh, ms[i], ml[i], i);
    for (special0 = 0; special0 < nv && vt[special0] != 3; special0++) {}
    for (int b = 0, k = 0; b < 256; b++) { b2u[b] = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : 256 + k++; u2b[b2u[b]] = b; }
}
void tok_free(void) {
    free(vs); free(vl); free(vt); free(ms); free(ml); free(vh); free(mh);
    vs = ms = NULL; vl = ml = vh = mh = NULL; vt = NULL; nv = 0;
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
    for (uint64_t i = 0; i < n; i++) type[i] = ty[i] == 4 ? 3 : (uint8_t)ty[i]; // a user-defined token is matched as a control token is
    const uint8_t *pre = kv("tokenizer.ggml.pre"); // a string: its length, then its bytes
    digits = *pre == 4 && !memcmp(pre + 8, "lfm2", 4) ? 3 : 1; // LFM's (Llama 3's) pre-tokenizer takes up to three digits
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
// The combining marks (Unicode's category M) up to U+FFFF: first, and how many follow it
static const struct { uint16_t at, more; } marks[] = {
    {0x300, 111}, {0x483, 6}, {0x591, 44}, {0x5BF, 0}, {0x5C1, 1}, {0x5C4, 1}, {0x5C7, 0}, {0x610, 10}, {0x64B, 20}, {0x670, 0}, {0x6D6, 6},
    {0x6DF, 5}, {0x6E7, 1}, {0x6EA, 3}, {0x711, 0}, {0x730, 26}, {0x7A6, 10}, {0x7EB, 8}, {0x7FD, 0}, {0x816, 3}, {0x81B, 8}, {0x825, 2}, {0x829, 4},
    {0x859, 2}, {0x8D3, 14}, {0x8E3, 32}, {0x93A, 2}, {0x93E, 17}, {0x951, 6}, {0x962, 1}, {0x981, 2}, {0x9BC, 0}, {0x9BE, 15}, {0x9D7, 0},
    {0x9E2, 1}, {0x9FE, 5}, {0xA3C, 21}, {0xA70, 1}, {0xA75, 0}, {0xA81, 2}, {0xABC, 0}, {0xABE, 15}, {0xAE2, 1}, {0xAFA, 9}, {0xB3C, 0}, {0xB3E, 25},
    {0xB62, 1}, {0xB82, 0}, {0xBBE, 15}, {0xBD7, 0}, {0xC00, 4}, {0xC3E, 24}, {0xC62, 1}, {0xC81, 2}, {0xCBC, 0}, {0xCBE, 24}, {0xCE2, 1}, {0xD00, 3},
    {0xD3B, 1}, {0xD3E, 15}, {0xD57, 0}, {0xD62, 1}, {0xD81, 2}, {0xDCA, 21}, {0xDF2, 1}, {0xE31, 0}, {0xE34, 6}, {0xE47, 7}, {0xEB1, 0}, {0xEB4, 8},
    {0xEC8, 5}, {0xF18, 1}, {0xF35, 0}, {0xF37, 0}, {0xF39, 0}, {0xF3E, 1}, {0xF71, 19}, {0xF86, 1}, {0xF8D, 47}, {0xFC6, 0}, {0x102B, 19},
    {0x1056, 3}, {0x105E, 2}, {0x1062, 2}, {0x1067, 6}, {0x1071, 3}, {0x1082, 11}, {0x108F, 0}, {0x109A, 3}, {0x135D, 2}, {0x1712, 2}, {0x1732, 2},
    {0x1752, 1}, {0x1772, 1}, {0x17B4, 31}, {0x17DD, 0}, {0x180B, 2}, {0x1885, 1}, {0x18A9, 0}, {0x1920, 27}, {0x1A17, 4}, {0x1A55, 42}, {0x1AB0, 84},
    {0x1B34, 16}, {0x1B6B, 8}, {0x1B80, 2}, {0x1BA1, 12}, {0x1BE6, 13}, {0x1C24, 19}, {0x1CD0, 2}, {0x1CD4, 20}, {0x1CED, 0}, {0x1CF4, 0},
    {0x1CF7, 2}, {0x1DC0, 63}, {0x20D0, 32}, {0x2CEF, 2}, {0x2D7F, 0}, {0x2DE0, 31}, {0x302A, 5}, {0x3099, 1}, {0xA66F, 3}, {0xA674, 9}, {0xA69E, 1},
    {0xA6F0, 1}, {0xA802, 0}, {0xA806, 0}, {0xA80B, 0}, {0xA823, 4}, {0xA82C, 0}, {0xA880, 1}, {0xA8B4, 17}, {0xA8E0, 17}, {0xA8FF, 0}, {0xA926, 7},
    {0xA947, 12}, {0xA980, 3}, {0xA9B3, 13}, {0xA9E5, 0}, {0xAA29, 13}, {0xAA43, 0}, {0xAA4C, 1}, {0xAA7B, 2}, {0xAAB0, 0}, {0xAAB2, 2}, {0xAAB7, 1},
    {0xAABE, 1}, {0xAAC1, 0}, {0xAAEB, 4}, {0xAAF5, 1}, {0xABE3, 7}, {0xABEC, 1}, {0xFB1E, 0}, {0xFE00, 15}, {0xFE20, 15},
};
static int mark(int c) {
    int lo = 0, hi = sizeof marks / sizeof *marks;
    while (hi - lo > 1) { const int m = (lo + hi) / 2; if (marks[m].at <= c) lo = m; else hi = m; }
    return c >= marks[lo].at && c <= marks[lo].at + marks[lo].more;
}
static int cat(int c) { // 0 symbol, 1 letter or mark (a mark is a symbol to LFM's pre-tokenizer), 2 number, 3 space
    if (c < 128) return ((c | 32) >= 'a' && (c | 32) <= 'z') ? 1 : (c >= '0' && c <= '9') ? 2 : (c == ' ' || (c >= 9 && c <= 13)) ? 3 : 0;
    if (c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return 3;
    if (digits == 3 && mark(c)) return 0;
    if ((c >= 0x966 && c <= 0xD6F && (c & 0x7F) >= 0x66 && (c & 0x7F) <= 0x6F) || (c >= 0xE50 && c <= 0xE59) || (c >= 0xED0 && c <= 0xED9) ||
        (c >= 0x6F0 && c <= 0x6F9) || (c >= 0x1D7CE && c <= 0x1D7FF)) return 2; // the Indic scripts', Thai, Lao and Persian digits, mathematical ones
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
    if (cat(c0) == 2) { for (k = i + l0, l0 = 1; l0 < digits && k < n && cat(CP(k)) == 2; l0++) k += u8dec(s + k, &c); return k; }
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

