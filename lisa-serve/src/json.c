// lisa serve's JSON: see json.h.
#include "json.h"
#include <stdlib.h>
#include <string.h>

// ── JSON ────────────────────────────────────────────────────────────────────────────────────────

void jskip(const char **p) { while (**p == ' ' || **p == '\n' || **p == '\r' || **p == '\t') (*p)++; }
static int hex4(const char *p) { int v = 0; for (int i = 0; i < 4; i++) { int c = p[i]; v = v * 16 + (c <= '9' ? c - '0' : (c | 32) - 'a' + 10); } return v; }
static void utf8(Buf *b, unsigned c) {
    char o[4]; int n;
    if (c < 0x80) { o[0] = c; n = 1; }
    else if (c < 0x800) { o[0] = 0xc0 | c >> 6; o[1] = 0x80 | (c & 63); n = 2; }
    else if (c < 0x10000) { o[0] = 0xe0 | c >> 12; o[1] = 0x80 | (c >> 6 & 63); o[2] = 0x80 | (c & 63); n = 3; }
    else { o[0] = 0xf0 | c >> 18; o[1] = 0x80 | (c >> 12 & 63); o[2] = 0x80 | (c >> 6 & 63); o[3] = 0x80 | (c & 63); n = 4; }
    bput(b, o, n);
}
static char *jstring(const char **p) {
    Buf b = {0};
    bput(&b, "", 0);
    for ((*p)++; **p && **p != '"'; (*p)++) {
        if (**p != '\\') { bput(&b, *p, 1); continue; }
        char c = *++*p;
        if (c == 'u') {
            unsigned u = hex4(*p + 1); *p += 4;
            if (u >= 0xd800 && u < 0xdc00 && (*p)[1] == '\\' && (*p)[2] == 'u') { u = 0x10000 + ((u - 0xd800) << 10) + (hex4(*p + 3) - 0xdc00); *p += 6; }
            utf8(&b, u);
        } else bput(&b, c == 'n' ? "\n" : c == 't' ? "\t" : c == 'r' ? "\r" : c == 'b' ? "\b" : c == 'f' ? "\f" : *p, 1);
    }
    if (**p) (*p)++;
    return b.p;
}
J *jparse(const char **p, int depth) {
    jskip(p);
    if (depth > 64) return NULL;
    J *j = calloc(1, sizeof *j);
    j->raw = *p;
    if (**p == '{' || **p == '[') {
        int obj = **p == '{';
        j->t = obj ? JOBJ : JARR;
        (*p)++;
        J **tail = &j->kid;
        for (jskip(p); **p && **p != (obj ? '}' : ']'); ) {
            char *key = NULL;
            if (obj) { if (**p != '"') return NULL; key = jstring(p); jskip(p); if (**p != ':') return NULL; (*p)++; }
            J *k = jparse(p, depth + 1);
            if (!k) return NULL;
            k->key = key; *tail = k; tail = &k->next;
            jskip(p);
            if (**p == ',') { (*p)++; jskip(p); }
        }
        if (!**p) return NULL;
        (*p)++;
    } else if (**p == '"') { j->t = JSTR; j->s = jstring(p); }
    else if (!strncmp(*p, "true", 4)) { j->t = JBOOL; j->n = 1; *p += 4; }
    else if (!strncmp(*p, "false", 5)) { j->t = JBOOL; *p += 5; }
    else if (!strncmp(*p, "null", 4)) { j->t = JNULL; *p += 4; }
    else { char *e; j->t = JNUM; j->n = strtod(*p, &e); if (e == *p) return NULL; *p = e; }
    j->rawn = *p - j->raw;
    return j;
}
void jfree(J *j) { while (j) { J *n = j->next; jfree(j->kid); free(j->s); free(j->key); free(j); j = n; } }
J *jget(const J *o, const char *k) { for (J *c = o ? o->kid : NULL; c; c = c->next) if (c->key && !strcmp(c->key, k)) return c; return NULL; }
const char *jstr(const J *o, const char *k) { J *v = jget(o, k); return v && v->t == JSTR ? v->s : NULL; }
double jnum(const J *o, const char *k, double d) { J *v = jget(o, k); return v && (v->t == JNUM || v->t == JBOOL) ? v->n : d; }

void jesc(Buf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = s[i];
        if (c == '"' || c == '\\') { bput(b, "\\", 1); bput(b, (char *)&c, 1); }
        else if (c == '\n') bputs(b, "\\n");
        else if (c == '\r') bputs(b, "\\r");
        else if (c == '\t') bputs(b, "\\t");
        else if (c < 32) bprintf(b, "\\u%04x", c);
        else bput(b, (char *)&c, 1);
    }
}
void jq(Buf *b, const char *s) { bputs(b, "\""); jesc(b, s, strlen(s)); bputs(b, "\""); }


// Bytes that are not valid UTF-8 (a character split across tokens) become U+FFFD, so the string stays valid JSON.
void jesc_text(Buf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        unsigned char c = s[i];
        int k = c < 0x80 ? 1 : (c & 0xe0) == 0xc0 ? 2 : (c & 0xf0) == 0xe0 ? 3 : (c & 0xf8) == 0xf0 ? 4 : 0;
        int ok = k && i + k <= n;
        for (int j = 1; ok && j < k; j++) ok = ((unsigned char)s[i + j] & 0xc0) == 0x80;
        if (ok) { jesc(b, s + i, k); i += k; } else { bputs(b, "\\ufffd"); i++; }
    }
}
