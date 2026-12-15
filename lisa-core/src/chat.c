// lisa-core: the loaded model's turn format as text (include/lisa.h): reasoning, tool calls, the start of a reply.
// It reads only lisa_info(), so a test engine links it as is.
#include "../include/lisa.h"
#include <stdio.h>
#include <string.h>

const char *lisa_visible(const char *t) {
    const lisa_chat *c = lisa_info();
    const char *e = c->think_close ? strstr(t, c->think_close) : NULL;
    return e ? e + strlen(c->think_close) : t;
}

static const char *skip_space(const char *s) {
    while (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++;
    return s;
}

// A value may itself hold tool-call markup (a file that scripts tool calls, a test fixture), so a closing tag ends a
// call or a parameter only where the markup can continue from it.
//   call: "</function>", space, the tool close, then space up to the end of the text or up to the next call.
//   parameter: "</parameter>", space, then the call's "</function>" or a parameter not given yet.
static char *call_end(const lisa_chat *c, char *from, char **func) {
    size_t cl = strlen(c->tool_close), ol = strlen(c->tool_open);
    char *last = NULL, *last_f = NULL;
    for (char *f = from; (f = strstr(f, "</function>")); f++) {
        const char *e = skip_space(f + 11);
        if (strncmp(e, c->tool_close, cl)) continue;
        last = (char *)e; last_f = f;
        const char *after = skip_space(e + cl);
        if (*after && (strncmp(after, c->tool_open, ol) || strncmp(skip_space(after + ol), "<function=", 10))) continue;
        *func = f;
        return (char *)e;
    }
    // text follows the calls: the last close ends this call
    *func = last_f;
    return last;
}

// Whether the tool schemas (JSON text: one object per tool, as given to the prompt) declare parameter key for tool fn.
// No schemas: any key not given yet.
static int declared(const char *schemas, const char *fn, size_t fl, const char *key, size_t kl) {
    if (!schemas) return 1;
    for (const char *n = schemas; (n = strstr(n, "\"name\"")); n++) {
        const char *v = n + 6;
        while (*v == ' ' || *v == ':') v++;
        if (*v != '"' || strncmp(v + 1, fn, fl) || v[1 + fl] != '"') continue;
        const char *pr = strstr(v, "\"properties\"");
        if (!pr) return 0;
        const char *o = strchr(pr, '{');
        if (!o) return 0;
        int depth = 0, str = 0;
        for (const char *q = o; *q; q++) {
            if (str) { if (*q == '\\' && q[1]) q++; else if (*q == '"') str = 0; continue; }
            if (*q == '{' || *q == '[') depth++;
            else if (*q == '}' || *q == ']') { if (--depth == 0) return 0; }
            else if (*q == '"') {
                if (depth == 1 && !strncmp(q + 1, key, kl) && q[1 + kl] == '"') {
                    const char *a = q + 2 + kl;
                    while (*a == ' ') a++;
                    if (*a == ':') return 1;
                }
                str = 1;
            }
        }
        return 0;
    }
    return 0;
}

int lisa_calls(char *t, lisa_call *calls, int max) { return lisa_calls_for(t, calls, max, NULL); }

int lisa_calls_for(char *t, lisa_call *calls, int max, const char *schemas) {
    const lisa_chat *c = lisa_info();
    size_t ol = strlen(c->tool_open), cl = strlen(c->tool_close);
    int n = 0;
    for (char *p = t; n < max; ) {
        char *o = strstr(p, c->tool_open), *f = o ? (char *)skip_space(o + ol) : NULL, *fe = NULL;
        if (!o || strncmp(f, "<function=", 10)) break;
        char *e = call_end(c, f, &fe), *gt = strchr(f, '>');
        if (!e || !gt || gt > fe) break;
        lisa_call *k = &calls[n++];
        *k = (lisa_call){.name = f + 10, .start = (int)(o - t), .end = (int)(e + cl - t)};
        *gt = 0;
        char *q = (char *)skip_space(gt + 1);
        while (k->n < LISA_MAXARGS && q < fe && !strncmp(q, "<parameter=", 11)) {
            char *kgt = strchr(q, '>'), *close = NULL, *next = NULL;
            if (!kgt || kgt > fe) break;
            *kgt = 0;
            for (char *s = kgt + 1; (s = strstr(s, "</parameter>")) && s < fe; s++) {
                char *a = (char *)skip_space(s + 12);
                if (a == fe) { close = s; next = a; break; }
                if (strncmp(a, "<parameter=", 11)) continue;
                const char *key = a + 11, *kend = strchr(key, '>');
                if (!kend || kend > fe) continue;
                int dup = !strncmp(key, q + 11, kend - key) && !q[11 + (kend - key)];
                for (int i = 0; i < k->n && !dup; i++) dup = !strncmp(key, k->key[i], kend - key) && !k->key[i][kend - key];
                if (!dup && declared(schemas, k->name, strlen(k->name), key, kend - key)) { close = s; next = a; break; }
            }
            if (!close) break;
            *close = 0;
            char *v = kgt + 1 + (kgt[1] == '\n');
            size_t vl = strlen(v);
            if (vl && v[vl - 1] == '\n') v[vl - 1] = 0;
            k->key[k->n] = q + 11; k->val[k->n++] = v;
            q = next;
        }
        *fe = 0;
        p = e + cl;
    }
    return n;
}

const char *lisa_reply(int think_off) {
    static char b[2][256];
    const lisa_chat *c = lisa_info();
    snprintf(b[!!think_off], sizeof b[0], "%s%s%s", c->open[LISA_ASSISTANT], c->think_open ? c->think_open : "",
             c->think_open && think_off ? c->think_close : "");
    return b[!!think_off];
}
