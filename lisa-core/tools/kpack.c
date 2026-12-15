// kpack: the kernels' source bundle (make's build/kernels.src: each file as "\1path\n" then its text) without comments
// and redundant blanks, then compressed as raw DEFLATE (RFC 1951) for embedding in metal.o (src/metal/metal.m decompresses it).
// Usage: kpack in.src out.min out.deflate. out.min is the stripped bundle, kept for inspection; out.deflate is its size
// as 8 little-endian bytes, then the DEFLATE stream (libcompression's COMPRESSION_ZLIB).
// The stripping keeps the text's tokens and lines: a comment becomes one blank (so no tokens join), or a line break if
// it spans lines; runs of blanks become one, leading and trailing blanks and empty lines go; string and character
// literals and line continuations stay as they are, every remaining line keeping its newline.
#include <compression.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(*n + 1);
    if (fread(b, 1, *n, f) != *n) { perror(path); exit(1); }
    fclose(f); b[*n] = 0;
    return b;
}
static void spit(const char *path, const void *b, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(b, 1, n, f) != n || fclose(f)) { perror(path); exit(1); }
}

// in[0..n) to out, stripped; returns the length written
static size_t strip(const char *in, size_t n, char *out) {
    size_t o = 0, line = 0; // line: where the current output line starts
    int blank = 0;          // a blank is pending (written before the next token on the line)
    for (size_t i = 0; i < n;) {
        const char c = in[i];
        if (c == 1) { // a file header, on its own line: copied whole
            while (o > line && out[o - 1] == ' ') o--;
            if (o > line) out[o++] = '\n';
            while (i < n && in[i] != '\n') out[o++] = in[i++];
            if (i < n) out[o++] = in[i++];
            line = o; blank = 0;
            continue;
        }
        if (c == '\\' && i + 1 < n && in[i + 1] == '\n') { // a continuation: kept, the line goes on
            out[o++] = '\\'; out[o++] = '\n'; i += 2; blank = 0;
            continue;
        }
        if (c == '\n') { // end of line: trailing blanks go, an empty line goes
            while (o > line && out[o - 1] == ' ') o--;
            if (o > line) { out[o++] = '\n'; line = o; }
            blank = 0; i++;
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v') { blank = o > line; i++; continue; }
        if (c == '/' && i + 1 < n && in[i + 1] == '/') { // to the end of the line (a continuation continues it)
            while (i < n && in[i] != '\n') i += in[i] == '\\' && i + 1 < n && in[i + 1] == '\n' ? 2 : 1;
            blank = o > line;
            continue;
        }
        if (c == '/' && i + 1 < n && in[i + 1] == '*') { // one blank, or one line break if it spans lines
            const char *e = strstr(in + i + 2, "*/");
            if (!e) { fprintf(stderr, "kpack: unterminated comment\n"); exit(1); }
            const int lines = memchr(in + i, '\n', (size_t)(e - in) - i) != NULL;
            i = (size_t)(e - in) + 2;
            if (lines) {
                while (o > line && out[o - 1] == ' ') o--;
                if (o > line) { out[o++] = '\n'; line = o; }
                blank = 0;
            } else blank = o > line;
            continue;
        }
        if (blank) { out[o++] = ' '; blank = 0; }
        if (c == '"' || c == '\'') { // a literal: copied to its closing quote
            out[o++] = in[i++];
            while (i < n && in[i] != c && in[i] != '\n') {
                if (in[i] == '\\' && i + 1 < n) out[o++] = in[i++];
                out[o++] = in[i++];
            }
            if (i < n && in[i] == c) out[o++] = in[i++];
            continue;
        }
        out[o++] = in[i++];
    }
    while (o > line && out[o - 1] == ' ') o--;
    return o;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: kpack in.src out.min out.deflate\n"); return 1; }
    size_t n;
    char *in = slurp(argv[1], &n), *min = malloc(n + 1);
    const size_t m = strip(in, n, min);
    spit(argv[2], min, m);
    uint8_t *z = malloc(m + 4096);
    const size_t zn = compression_encode_buffer(z + 8, m + 4088, (const uint8_t *)min, m, NULL, COMPRESSION_ZLIB);
    if (!zn) { fprintf(stderr, "kpack: compression failed\n"); return 1; }
    for (int b = 0; b < 8; b++) z[b] = (uint8_t)((uint64_t)m >> (8 * b));
    spit(argv[3], z, zn + 8);
    fprintf(stderr, "kernels: %zu bytes of source, %zu stripped, %zu compressed\n", n, m, zn + 8);
    return 0;
}
