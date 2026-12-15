#include "sb.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void sb_init(Sb *s) { s->len = 0; s->cap = 8; s->buf = malloc(s->cap); s->buf[0] = 0; }

static void grow(Sb *s, size_t extra) {
    if (s->len + extra < s->cap) return;
    while (s->len + extra > s->cap) s->cap *= 2;
    s->buf = realloc(s->buf, s->cap);
}

void sb_append(Sb *s, const char *text) {
    size_t n = strlen(text);
    grow(s, n);
    memcpy(s->buf + s->len, text, n + 1);
    s->len += n;
}

void sb_appendf_int(Sb *s, long v) {
    char *tmp = malloc(16);
    sprintf(tmp, "%ld", v);
    sb_append(s, tmp);
}

void sb_join(Sb *s, const char **parts, size_t n, const char *sep) {
    for (size_t i = 0; i < n; i++) {
        if (i) sb_append(s, sep);
        sb_append(s, parts[i]);
    }
}

char *sb_take(Sb *s) {
    char *r = s->buf;
    sb_init(s);
    return r;
}

void sb_free(Sb *s) { free(s->buf); s->buf = NULL; s->len = s->cap = 0; }
