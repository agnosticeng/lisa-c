// kpack: packs the kernels' Metal sources for embedding. Usage: kpack names out.min out.lzma src/kernels/metal/...
// A path is looked up in this project, then in lisa-text and lisa-image, which add their own kernels to the shared ones.
// out.min is the bundle src/backends/metal/metal.m reads (kept for inspection), out.lzma its size as 8 little-endian bytes, then
// its LZMA stream. The bundle: the headers, then the units given, each as "\1name", the headers it needs in the order it
// needs them, each the character '!' + its place in the bundle, a line break, then its text without its includes.
//
// The text is minified: comments, blanks and line breaks go where no token needs them, what the ABI headers hold for a
// host (the #else of __METAL_VERSION__) goes too, and every identifier is renamed to a two or three character one, the
// most used first. `names` lists the identifiers that keep theirs: those of the Metal language and library, and the
// kernels lisa dispatches by name. A Metal name missing from it fails to compile (make kernels).
#include <compression.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); rewind(f);
    char *b = malloc(*n + 1);
    if (fread(b, 1, *n, f) != *n) { perror(path); exit(1); }
    fclose(f); b[*n] = 0;
    return b;
}
static void spit(const char *path, const void *b, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(b, 1, n, f) != n || fclose(f)) { perror(path); exit(1); }
}

// The identifiers: their uses, whether they keep their name, the one they get
typedef struct { char *s; int uses, keep; char to[4]; } Id;
static Id ids[8192];
static int nid;
static Id *id_of(const char *s, size_t n) {
    for (int i = 0; i < nid; i++) if (!strncmp(ids[i].s, s, n) && !ids[i].s[n]) return &ids[i];
    if (nid == 8192) { fprintf(stderr, "kpack: too many identifiers\n"); exit(1); }
    ids[nid].s = strndup(s, n);
    return &ids[nid++];
}
static int by_uses(const void *a, const void *b) {
    const Id *x = a, *y = b;
    return x->uses != y->uses ? y->uses - x->uses : strcmp(x->s, y->s);
}
static void rename_ids(void) {
    static const char c[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789";
    qsort(ids, (size_t)nid, sizeof *ids, by_uses);
    const int had = nid;
    int k = 0;
    for (int i = 0; i < had; i++) {
        if (ids[i].keep || strlen(ids[i].s) < 3) continue;
        for (int taken = 1; taken; k++) {
            const int two = 53 * 63;
            char *t = ids[i].to;
            if (k < two) { t[0] = c[k / 63]; t[1] = c[k % 63]; t[2] = 0; }
            else { const int j = k - two; t[0] = c[j / 3969]; t[1] = c[j / 63 % 63]; t[2] = c[j % 63]; t[3] = 0; }
            taken = 0;
            for (int j = 0; j < had && !taken; j++) taken = !strcmp(ids[j].s, t);
        }
    }
}

// The next token of s from *i, its length in *n: '\n', ' ' for blanks, comments and continuations,
// 'a' an identifier, '0' a number, '"' a literal, else a punctuation character; 0 at the end.
static int token(const char *s, size_t *i, size_t *n) {
    const char *p = s + *i, *q = p;
    int kind = *p;
    if (*p == '\n') q++;
    else if (*p == '\\' && p[1] == '\n') { kind = ' '; q += 2; }
    else if (isspace(*p)) { kind = ' '; while (isspace(*q) && *q != '\n') q++; }
    else if (*p == '/' && p[1] == '/') { kind = ' '; while (*q && (*q != '\n' || q[-1] == '\\')) q++; }
    else if (*p == '/' && p[1] == '*') { kind = ' '; if (!(q = strstr(p, "*/"))) { fprintf(stderr, "kpack: unterminated comment\n"); exit(1); } q += 2; }
    else if (isalpha(*p) || *p == '_') { kind = 'a'; while (isalnum(*q) || *q == '_') q++; }
    else if (isdigit(*p) || (*p == '.' && isdigit(p[1]))) { kind = '0'; while (isalnum(*q) || *q == '.' || ((*q == '+' || *q == '-') && strchr("eEpP", q[-1]))) q++; }
    else if (*p == '"' || *p == '\'') { for (q++; *q && *q != *p; q++) if (*q == '\\') q++; q++; kind = '"'; }
    else if (*p) q++;
    *n = (size_t)(q - p); *i += *n;
    return kind;
}
static int word(char c) { return isalnum(c) || c == '_'; }

// The uses of each identifier; one in a literal, or next to ##, keeps its name.
static void scan(const char *s) {
    int paste = 0, k; Id *last = NULL; char before = 0;
    for (size_t i = 0, n; (k = token(s, &i, &n));) {
        const char *t = s + i - n;
        if (k == 'a') { last = id_of(t, n); last->uses++; last->keep |= paste; paste = 0; }
        else if (k == '"') for (size_t a = 0, b; a < n; a = b + 1) { for (b = a; b < n && word(t[b]); b++) {} if (b > a && !isdigit(t[a])) id_of(t + a, b - a)->keep = 1; }
        else if (k == '#' && before == '#') { paste = 1; if (last) last->keep = 1; }
        else if (k != ' ' && k != '#') { last = NULL; paste = 0; }
        before = k;
    }
}
// A directive the bundle does without: what the includes did, and the host's side of the ABI headers (`host` is left 1
// inside it); its length, or 0.
static size_t dropped(const char *t, int *host) {
    static const char *const gone[] = {"#include \"", "#include <metal_stdlib>", "#pragma once", "#ifdef __METAL_VERSION__"};
    static int metal;
    for (int i = 0; i < 4; i++) if (!strncmp(t, gone[i], strlen(gone[i]))) { metal |= i == 3; return strcspn(t, "\n"); }
    if (!metal || (strncmp(t, "#else", 5) && strncmp(t, "#endif", 6))) return 0;
    *host = t[2] == 'l'; metal = *host;
    return strcspn(t, "\n");
}
static size_t minify(const char *s, char *out) {
    size_t o = 0; int host = 0;
    int gap = 0, directive = 0, define = 0, k; // a gap before the next token; in a directive (2: a #pragma, whose words stay); in a #define's name or parameters
    for (size_t i = 0, n; (k = token(s, &i, &n));) {
        const char *t = s + i - n;
        if (k == ' ') { gap = 1; continue; }
        if (k == '#' && !directive) { const size_t d = dropped(t, &host); if (d) { i += d - 1; continue; } }
        if (host) continue;
        if (k == '\n') {
            if (directive && out[o - 1] != '\n') out[o++] = '\n';
            directive = define = 0; gap = 1;
            continue;
        }
        if (k == '#' && !directive) { if (o && out[o - 1] != '\n') out[o++] = '\n'; const char *d = t + 1 + strspn(t + 1, " "); define = !strncmp(d, "define", 6); directive = strncmp(d, "pragma", 6) ? 1 : 2; gap = 0; }
        const Id *id = k == 'a' ? id_of(t, n) : NULL;
        if (id && id->to[0] && directive != 2) { t = id->to; n = strlen(t); }
        const char a = o ? out[o - 1] : '\n';
        // the blank after a macro's name or its parameters is what separates them from its text
        if (gap && a != '\n' && ((word(a) && (word(*t) || *t == '"')) || (a == *t && strchr("+-&|<", a)) || (a == '/' && *t == '*') || (define && (word(a) || a == ')')))) out[o++] = ' ';
        if (define == 1 && id && strncmp(s + i - 6, "define", 6)) define = s[i] == '(' ? 2 : 3;
        else if (define == 3 || (define == 2 && a == ')')) define = 0;
        memcpy(out + o, t, n); o += n; gap = 0;
    }
    if (o && out[o - 1] != '\n') out[o++] = '\n';
    return o;
}

// The files: a path as includes name it, its text; deps: the headers it needs, in order, then itself
typedef struct { char *path, *text; int deps[64], ndep, place; } File;
static File files[128];
static int nfile;
static File *file_of(const char *path, size_t n) {
    for (int i = 0; i < nfile; i++) if (!strncmp(files[i].path, path, n) && !files[i].path[n]) return &files[i];
    File *f = &files[nfile++];
    char disk[512]; size_t len;
    f->path = strndup(path, n);
    static const char *const in[] = {"", "../lisa-text/", "../lisa-image/"};
    for (int i = 0; i < 3; i++) { snprintf(disk, sizeof disk, "%ssrc/%s", in[i], f->path); if (!access(disk, R_OK)) break; }
    f->text = slurp(disk, &len);
    for (const char *l = f->text; l; l = strchr(l, '\n'), l = l ? l + 1 : NULL) {
        if (strncmp(l, "#include \"", 10)) continue;
        const File *h = file_of(l + 10, strcspn(l + 10, "\""));
        for (int d = 0; d < h->ndep; d++) {
            int seen = 0;
            for (int j = 0; j < f->ndep; j++) seen |= f->deps[j] == h->deps[d];
            if (!seen) f->deps[f->ndep++] = h->deps[d];
        }
    }
    f->deps[f->ndep++] = (int)(f - files);
    return f;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: kpack names out.min out.lzma units\n"); return 1; }
    size_t n = 0, nn, m = 0;
    char *names = slurp(argv[1], &nn);
    for (char *l = strtok(names, "\n"); l; l = strtok(NULL, "\n")) {
        if (*l == '#') continue;
        for (char *e; *(l += strspn(l, " ")); l = e) { e = l + strcspn(l, " "); id_of(l, (size_t)(e - l))->keep = 1; }
    }
    for (int i = 4; i < argc; i++) { const char *p = strstr(argv[i], "src/") + 4; file_of(p, strlen(p)); }
    for (int i = 0; i < nfile; i++) scan(files[i].text), n += strlen(files[i].text);
    rename_ids();
    char *min = malloc(n + 8192);
    for (int units = 0, place = 0; units < 2; units++) for (int i = 0; i < nfile; i++) {
        File *f = &files[i];
        const size_t len = strlen(f->path);
        if ((f->path[len - 1] == 'l') != units) continue; // .metal
        f->place = place++;
        min[m++] = 1;
        if (units) { // the unit's name, without kernels/metal/ and .metal
            m += (size_t)sprintf(min + m, "%.*s ", (int)len - 20, f->path + 14);
            for (int d = 0; d < f->ndep - 1; d++) min[m++] = (char)('!' + files[f->deps[d]].place);
        }
        min[m++] = '\n';
        m += minify(f->text, min + m);
    }
    min[m] = 0;
    spit(argv[2], min, m);
    uint8_t *z = malloc(m + 4096);
    const size_t zn = compression_encode_buffer(z + 8, m + 4088, (const uint8_t *)min, m, NULL, COMPRESSION_LZMA);
    if (!zn) { fprintf(stderr, "kpack: compression failed\n"); return 1; }
    for (int b = 0; b < 8; b++) z[b] = (uint8_t)((uint64_t)m >> (8 * b));
    spit(argv[3], z, zn + 8);
    fprintf(stderr, "kernels: %zu bytes of source, %zu minified, %zu compressed\n", n, m, zn + 8);
    return 0;
}
