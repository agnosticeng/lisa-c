// lisa-core: the kernels' sources (src/kernels/amd) as the compiler gets them.
#include "source.h"
#include <ctype.h>

typedef struct { char *s; size_t n, cap; } Str;
static void add(Str *o, const char *s, size_t n) {
    if (o->n + n + 1 > o->cap) { o->cap = (o->n + n + 1) * 2; if (!(o->s = realloc(o->s, o->cap))) fatal("out of memory"); }
    memcpy(o->s + o->n, s, n); o->n += n; o->s[o->n] = 0;
}
static void adds(Str *o, const char *s) { add(o, s, strlen(s)); }
static int word(char c) { return isalnum((unsigned char)c) || c == '_'; }
static const char *blank(const char *p) { while (isspace((unsigned char)*p)) p++; return p; }
static const char *literal(const char *p) { // past a string or character
    const char q = *p++;
    while (*p && *p != q) p += *p == '\\' && p[1] ? 2 : 1;
    return *p ? p + 1 : p;
}
static const char *closing(const char *p) { // past the bracket that closes the one at p
    int d = 0;
    while (*p) {
        if (*p == '"' || *p == '\'') { p = literal(p); continue; }
        if (strchr("([{", *p)) d++;
        else if (strchr(")]}", *p) && !--d) return p + 1;
        p++;
    }
    fatal("a kernel's source ends inside a bracket");
}

char *source_kernel(const char *unit, const char *fn, const unsigned *constants, int n, int threads) {
    Str o = {0}; char line[64]; int found = 0; const size_t len = strlen(fn);
    for (int i = 0; i < 16; i++) { snprintf(line, sizeof line, "#define CONSTANT_%d %uu\n", i, i < n ? constants[i] : 0); adds(&o, line); }
    snprintf(line, sizeof line, "#define GROUP_THREADS %d\n", threads); adds(&o, line);
    const char *p = unit, *from = unit;
    while (*p) {
        if (*p == '"' || *p == '\'') { p = literal(p); continue; }
        if (!word(*p)) { p++; continue; }
        const char *w = p;
        while (word(*p)) p++;
        if (p - w != 6 || strncmp(w, "kernel", 6)) continue;
        const char *name = blank(p); // past its attribute and `void`
        if (!strncmp(name, "__attribute__", 13)) name = blank(closing(blank(name + 13)));
        if (strncmp(name, "void", 4) || word(name[4])) continue;
        name = blank(name + 4);
        const char *open = name;
        while (word(*open)) open++;
        const char *past = closing(blank(closing(blank(open))));
        if ((size_t)(open - name) == len && !strncmp(name, fn, len)) found = 1;
        else { add(&o, from, (size_t)(w - from)); from = past; }
        p = past;
    }
    adds(&o, from);
    if (found) return o.s;
    free(o.s); return NULL;
}
char *source_repair(const char *ll) {
    Str o = {0}; int n = 0;
    for (const char *p = ll, *e; *p; p = e) {
        e = p + strcspn(p, "\n"); e += *e == '\n';
        const char *w = p + strspn(p, " "), *c = NULL, *a = NULL;
        if (!strncmp(w, "store ptr %", 11)) { c = memchr(w, ',', (size_t)(e - w)); a = memmem(w, (size_t)(e - w), ", align 4", 9); }
        if (!a || isdigit((unsigned char)a[9])) { add(&o, p, (size_t)(e - p)); continue; }
        char t[512]; const int v = (int)(c - w - 10); // the value, its % included
        snprintf(t, sizeof t, "  %%cast.%d = addrspacecast ptr %.*s to ptr addrspace(5)\n  store ptr addrspace(5) %%cast.%d", n, v, w + 10, n); n++;
        adds(&o, t); add(&o, c, (size_t)(e - c));
    }
    return o.s;
}
