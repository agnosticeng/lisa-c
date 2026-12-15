// lisa serve: the generated text as OpenAI replies, whole or streamed.
#include "serve.h"
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int send_all(int fd, const char *p, size_t n) {
    while (n) { ssize_t w = write(fd, p, n); if (w <= 0) { if (w < 0 && errno == EINTR) continue; return -1; } p += w; n -= w; }
    return 0;
}
void respond(int fd, int code, const char *type, const char *body) {
    Buf h = {0};
    bprintf(&h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nAccess-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n%s", code, code == 200 ? "OK" : code == 404 ? "Not Found" : code == 503 ? "Busy" : "Bad Request",
            type, strlen(body), body);
    send_all(fd, h.p, h.n);
    bfree(&h);
    close(fd);
}
void error(int fd, int code, const char *msg) {
    Buf b = {0};
    bputs(&b, "{\"error\":{\"message\":"); jq(&b, msg); bprintf(&b, ",\"type\":\"%s\"}}", code == 503 ? "server_busy" : "invalid_request_error");
    respond(fd, code, "application/json", b.p);
    bfree(&b);
}

// How a tool's parameter is typed by its schema: 's' string, 'n' number, 'b' boolean, 'j' object or array (or a union
// with one), 0 unknown.
static int arg_type(const J *req, const char *fn, const char *key) {
    J *tools = jget(req, "tools");
    for (J *t = tools && tools->t == JARR ? tools->kid : NULL; t; t = t->next) {
        J *f = jget(t, "function");
        const char *name = jstr(f, "name");
        if (!name || strcmp(name, fn)) continue;
        J *pr = jget(jget(jget(f, "parameters"), "properties"), key);
        if (!pr) return 0;
        J *alts = jget(pr, "anyOf");
        if (!alts) alts = jget(pr, "oneOf");
        int kinds = 0; // bits: 1 string, 2 number, 4 boolean, 8 object or array
        for (J *a = alts && alts->t == JARR ? alts->kid : pr; a; a = alts ? a->next : NULL) {
            J *ty = jget(a, "type");
            for (J *k = ty && ty->t == JARR ? ty->kid : ty; k; k = ty->t == JARR ? k->next : NULL) {
                const char *v = k->t == JSTR ? k->s : "";
                kinds |= !strcmp(v, "string") ? 1 : !strcmp(v, "number") || !strcmp(v, "integer") ? 2 : !strcmp(v, "boolean") ? 4
                       : !strcmp(v, "object") || !strcmp(v, "array") ? 8 : 0;
            }
            if (!ty && (jget(a, "properties") || jget(a, "items"))) kinds |= 8;
        }
        return kinds & 8 ? 'j' : kinds == 1 ? 's' : kinds & 2 ? 'n' : kinds & 4 ? 'b' : 0;
    }
    return 0;
}

// One argument value as JSON, typed by the tool's schema: the model writes every value as text.
static void arg_json(Buf *b, const J *req, const char *fn, const char *key, const char *v) {
    int ty = arg_type(req, fn, key);
    const char *p = v;
    J *j = ty == 's' ? NULL : jparse(&p, 0);
    if (j) jskip(&p);
    int whole = j && !*p;
    if (ty == 'b' && (!strcmp(v, "True") || !strcmp(v, "TRUE"))) bputs(b, "true");
    else if (ty == 'b' && (!strcmp(v, "False") || !strcmp(v, "FALSE"))) bputs(b, "false");
    else if (whole && ((ty == 'n' && j->t == JNUM) || (ty == 'b' && j->t == JBOOL) || (ty == 'j' && j->t != JSTR) ||
                       (!ty && j->t != JSTR)))
        bputs(b, v); // numbers, booleans, objects and arrays stay JSON
    else jq(b, v);
    jfree(j);
}

// Split the generated text: reasoning (before think_close), visible content, tool calls as OpenAI JSON.
static void split(const Slot *x, Buf *reason, Buf *body, Buf *calls, int *ncalls) {
    const char *t = bstr((Buf *)&x->text), *v = t;
    if (x->think) {
        const char *e = strstr(t, chat->think_close);
        if (e) { bput(reason, t, e - t); v = e + strlen(chat->think_close); }
        else { bputs(reason, t); v = t + strlen(t); }
    }
    while (*v == '\n') v++;
    char *copy = xstrdup(v);
    lisa_call k[16];
    *ncalls = x->json || x->nocalls ? 0 : lisa_calls(copy, k, 16); // constrained JSON is data, never a call
    if (x->onecall && *ncalls > 1) *ncalls = 1;
    int vend = x->onecall && *ncalls ? k[0].end : (int)strlen(v);
    for (int i = 0, at = 0; i <= *ncalls; i++) { // the text around the calls
        bput(body, v + at, (i < *ncalls ? k[i].start : vend) - at);
        if (i < *ncalls) at = k[i].end;
    }
    for (int i = 0; i < *ncalls; i++) {
        bprintf(calls, "%s{\"index\":%d,\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", i ? "," : "", i,
                x->id + 9, i);
        jq(calls, k[i].name);
        Buf args = {0};
        bputs(&args, "{");
        for (int a = 0; a < k[i].n; a++) {
            bputs(&args, a ? "," : ""); jq(&args, k[i].key[a]); bputs(&args, ":");
            arg_json(&args, x->req, k[i].name, k[i].key[a], k[i].val[a]);
        }
        bputs(&args, "}");
        bputs(calls, ",\"arguments\":"); jq(calls, args.p); bputs(calls, "}}");
        bfree(&args);
    }
    free(copy);
    while (body->n && (body->p[body->n - 1] == '\n' || body->p[body->n - 1] == ' ')) body->p[--body->n] = 0;
}

void usage(Buf *b, const Slot *x) {
    bprintf(b, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%d}}", x->np, x->gen, x->np + x->gen, x->cached);
}
void chunk_head(Buf *b, const Slot *x) {
    bprintf(b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", x->id, (long)x->t0);
    jq(b, model_id);
}

// Where the content starts in the text: after the reasoning's close; -1 while the reasoning goes on.
long content_at(const Slot *x) {
    if (!x->think) return 0;
    const char *t = bstr((Buf *)&x->text), *e = strstr(t, chat->think_close);
    return e ? (long)(e - t + strlen(chat->think_close)) : -1;
}

// The logprob entries of content tokens that end by upto, from entry *from on, as a JSON list's items.
static void lp_items(Buf *b, Slot *x, size_t upto, int *from) {
    long c = content_at(x);
    int first = 1;
    for (; *from < x->nlp && (size_t)x->lpend[*from] <= upto; (*from)++) {
        int i = *from;
        if (c < 0 || x->lpbeg[i] < c) continue;
        int a = i ? x->lpoff[i - 1] : 0;
        bputs(b, first ? "" : ",");
        bput(b, x->lpe.p + a, x->lpoff[i] - a);
        first = 0;
    }
}

// The length of the longest tail of t[from, n) that begins tag (shorter than the tag): text that may yet become it.
static size_t tag_tail(const char *t, size_t from, size_t n, const char *tag) {
    size_t hl = strlen(tag);
    for (size_t k = hl - 1 < n - from ? hl - 1 : n - from; k > 0; k--) if (!memcmp(t + n - k, tag, k)) return k;
    return 0;
}

// Stream what is safe to send: reasoning, then content up to a possible tool-call start or stop string (a tail that may
// begin one of them waits for the next tokens).
int stream_more(Slot *x, int final) {
    const char *t = bstr(&x->text);
    size_t n = x->text.n, end = n;
    Buf out = {0};
    while (x->sent < n) {
        const char *s = t + x->sent;
        int reasoning = x->think && !strstr(t, chat->think_close) ? 1 : x->think && (size_t)(strstr(t, chat->think_close) - t) > x->sent;
        size_t lim = end;
        if (reasoning) {
            const char *e = strstr(t, chat->think_close);
            lim = e ? (size_t)(e - t) : n;
            if (!e && !final) lim = n - tag_tail(t, x->sent, n, chat->think_close);
        } else {
            if (x->think && strstr(t, chat->think_close) && (size_t)(strstr(t, chat->think_close) - t) == x->sent) { x->sent += strlen(chat->think_close); while (x->sent < n && t[x->sent] == '\n') x->sent++; continue; }
            const char *o = x->json || x->nocalls ? NULL : strstr(s, chat->tool_open);
            if (o) { lim = o - t; x->in_call = 1; }
            else if (!final && !x->json && !x->nocalls) lim = n - tag_tail(t, x->sent, n, chat->tool_open);
            for (int k = 0; !final && k < x->nstop; k++) { // a stop string may be starting at the end
                size_t h = tag_tail(t, x->sent, n, x->stop[k]);
                if (lim > n - h) lim = n - h;
            }
        }
        if (lim <= x->sent) break;
        // keep UTF-8 sequences whole: neither cut inside one nor send one whose last bytes are still to come
        while (lim > x->sent && lim < n && (t[lim] & 0xc0) == 0x80) lim--;
        if (lim == n && !final) {
            size_t j = n;
            while (j > x->sent && (t[j - 1] & 0xc0) == 0x80) j--;
            if (j > x->sent) {
                const unsigned char c = (unsigned char)t[j - 1];
                const size_t need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
                if (n - (j - 1) < need) lim = j - 1;
            }
        }
        if (lim <= x->sent) break; // only part of a character so far: wait for the rest (never an empty chunk)
        chunk_head(&out, x);
        bprintf(&out, ",\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"", reasoning ? "reasoning_content" : "content");
        jesc(&out, t + x->sent, lim - x->sent);
        bputs(&out, "\"}");
        if (x->lp && !reasoning) { bputs(&out, ",\"logprobs\":{\"content\":["); lp_items(&out, x, lim, &x->lpsent); bputs(&out, "]}"); }
        bputs(&out, ",\"finish_reason\":null}]}\n\n");
        x->sent = lim;
        if (x->in_call) break;
    }
    int r = out.n ? send_all(x->fd, out.p, out.n) : 0;
    bfree(&out);
    return r;
}

void finish(Slot *x, const char *why) {
    Buf r = {0}, c = {0}, k = {0}, o = {0};
    int nc;
    split(x, &r, &c, &k, &nc);
    const char *fr = nc ? "tool_calls" : why;
    if (x->stream) {
        x->in_call = 0;
        stream_more(x, 1);
        if (nc) { chunk_head(&o, x); bprintf(&o, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[%s]},\"finish_reason\":null}]}\n\n", k.p); }
        chunk_head(&o, x);
        bprintf(&o, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n", fr);
        if (x->usage) { chunk_head(&o, x); bputs(&o, ",\"choices\":[],"); usage(&o, x); bputs(&o, "}\n\n"); }
        bputs(&o, "data: [DONE]\n\n");
        send_all(x->fd, o.p, o.n);
        close(x->fd);
    } else {
        bprintf(&o, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", x->id, (long)x->t0);
        jq(&o, model_id);
        bputs(&o, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (c.n || !nc) jq(&o, bstr(&c)); else bputs(&o, "null");
        if (r.n) { bputs(&o, ",\"reasoning_content\":"); jq(&o, r.p); }
        if (nc) bprintf(&o, ",\"tool_calls\":[%s]", k.p);
        bputs(&o, "}");
        if (x->lp) { int from = 0; bputs(&o, ",\"logprobs\":{\"content\":["); lp_items(&o, x, x->text.n, &from); bputs(&o, "]}"); }
        bprintf(&o, ",\"finish_reason\":\"%s\"}],", fr);
        usage(&o, x);
        bputs(&o, "}");
        respond(x->fd, 200, "application/json", o.p);
    }
    double el = now() - x->t0;
    fprintf(stderr, "lisa serve: %s %d prompt tokens (%d cached), %d generated, %.1f s, %.1f tok/s, %.1f tok/step, %s\n",
            x->id, x->np, x->cached, x->gen, el, el > 0 ? x->gen / el : 0, x->steps ? (double)x->gen / x->steps : 0, fr);
    bfree(&r); bfree(&c); bfree(&k); bfree(&o);
    x->done = 1;
}
