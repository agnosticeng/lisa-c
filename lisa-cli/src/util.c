#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

void bput(Buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2;
        if (!(b->p = realloc(b->p, b->cap))) die("out of memory");
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

void bputs(Buf *b, const char *s) { bput(b, s, strlen(s)); }

void bprintf(Buf *b, const char *fmt, ...) {
    va_list ap, aq;
    va_start(ap, fmt); va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    bput(b, "", 0);
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; if (!(b->p = realloc(b->p, b->cap))) die("out of memory"); }
    vsnprintf(b->p + b->n, n + 1, fmt, aq);
    va_end(aq);
    b->n += n;
}

void bfree(Buf *b) { free(b->p); *b = (Buf){0}; }
const char *bstr(Buf *b) { return b->p ? b->p : ""; }

void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "lisa-code: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

char *xstrdup(const char *s) { char *p = strdup(s); if (!p) die("out of memory"); return p; }

char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    Buf b = {0};
    char tmp[65536];
    size_t n;
    while ((n = fread(tmp, 1, sizeof tmp, f)) > 0) bput(&b, tmp, n);
    fclose(f);
    bput(&b, "", 0);
    if (len) *len = b.n;
    return b.p;
}

void shquote(Buf *b, const char *s) {
    bputs(b, "'");
    for (; *s; s++) if (*s == '\'') bputs(b, "'\\''"); else bput(b, s, 1);
    bputs(b, "'");
}

char *run_cmd(const char *cmd) {
    FILE *f = popen(cmd, "r");
    if (!f) return NULL;
    Buf b = {0};
    char tmp[4096];
    size_t n;
    while ((n = fread(tmp, 1, sizeof tmp, f)) > 0) bput(&b, tmp, n);
    bput(&b, "", 0);
    if (pclose(f)) { bfree(&b); return NULL; }
    while (b.n && b.p[b.n - 1] == '\n') b.p[--b.n] = 0;
    return b.p;
}

char *git_in(const char *dir, const char *args) {
    Buf c = {0};
    bputs(&c, "git -C "); shquote(&c, dir); bprintf(&c, " %s 2>/dev/null", args);
    char *r = run_cmd(c.p);
    bfree(&c);
    return r;
}

double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
