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

int lisa_calls(char *t, lisa_call *calls, int max) {
    const lisa_chat *c = lisa_info();
    size_t ol = strlen(c->tool_open), cl = strlen(c->tool_close);
    int n = 0;
    for (char *p = t; n < max; ) {
        char *o = strstr(p, c->tool_open), *e = o ? strstr(o + ol, c->tool_close) : NULL;
        char *f = o ? strstr(o, "<function=") : NULL, *gt = f ? strchr(f, '>') : NULL;
        if (!e || !f || f > e || !gt || gt > e) break;
        lisa_call *k = &calls[n++];
        *k = (lisa_call){.name = f + 10, .start = (int)(o - t), .end = (int)(e + cl - t)};
        *e = 0; *gt = 0;
        for (char *q = gt + 1; k->n < LISA_MAXARGS && (q = strstr(q, "<parameter=")); ) {
            char *kgt = strchr(q, '>'), *close = kgt ? strstr(kgt, "</parameter>") : NULL;
            if (!close) break;
            *kgt = 0; *close = 0;
            char *v = kgt + 1 + (kgt[1] == '\n');
            size_t vl = strlen(v);
            if (vl && v[vl - 1] == '\n') v[vl - 1] = 0;
            k->key[k->n] = q + 11; k->val[k->n++] = v;
            q = close + 12;
        }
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
