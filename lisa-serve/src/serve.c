// lisa serve: an OpenAI-compatible HTTP server on the lisa-core engine. POST /v1/chat/completions (streamed or not,
// with tools and reasoning), GET /v1/models, GET /health. One thread: each loop prefills one chunk of a waiting prompt,
// then every running completion decodes in the same lisa_decode step. A finished prompt is kept as a cached session, so the next
// turn of a conversation only prefills what is new.
#include <lisa.h>
#include "util.h"
#include "json.h"
#include "constrain.h"
#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

// The text of a message's content: a string, or the text parts of an array. 0, or -1 for a part that is not text
// (an image: the engine reads text only so far, and dropping the part would answer a question nobody asked).
static int content(Buf *b, const J *m) {
    J *c = jget(m, "content");
    if (c && c->t == JSTR) bputs(b, c->s);
    else if (c && c->t == JARR) for (J *p = c->kid; p; p = p->next) {
        const char *ty = jstr(p, "type"), *t = jstr(p, "text");
        if (ty && strcmp(ty, "text")) return -1;
        if (t) bputs(b, t);
    }
    return 0;
}

// JSON with Python json.dumps spacing (", " and ": "), as chat templates write tool schemas.
static void spaced(Buf *b, const char *s, size_t n) {
    for (size_t i = 0, str = 0; i < n; i++) {
        bput(b, s + i, 1);
        if (str && s[i] == '\\' && i + 1 < n) { bput(b, s + ++i, 1); continue; }
        if (s[i] == '"') str = !str;
        else if (!str && (s[i] == ',' || s[i] == ':')) bputs(b, " ");
        else if (!str && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t')) b->n--, b->p[b->n] = 0;
    }
}

// ── engine state ────────────────────────────────────────────────────────────────────────────────

static const lisa_chat *chat;
static const char *model_id = "lisa";
static char eog_text[64];
static int max_sessions;

typedef struct {                // a cached prompt: a session holding exactly these tokens
    int s, *tok, n;
    double used;
} Cache;
static Cache cache[64];
static int ncache;

// The disk tier: every kept prompt of 1024 tokens or more is also a snapshot file (lisa_save) in disk_dir, so it
// outlives its session and the server; the oldest files go past disk_max bytes.
typedef struct { char *path; int *tok, n; double used; long bytes; } Disk;
static Disk *disk;
static int ndisk;
static char disk_dir[1024];
static long disk_max = 32l << 30;
static double wall(void) { return (double)time(NULL); } // file times are wall clock
static void disk_use(int i) { disk[i].used = wall(); utimes(disk[i].path, NULL); } // recency survives a restart
static void disk_drop(int i) { unlink(disk[i].path); free(disk[i].path); free(disk[i].tok); disk[i] = disk[--ndisk]; }
static void disk_add(const char *path, const int *tok, int n, double used) {
    struct stat st;
    if (stat(path, &st)) return;
    disk = realloc(disk, sizeof *disk * (size_t)(ndisk + 1));
    disk[ndisk++] = (Disk){strdup(path), memcpy(malloc(sizeof(int) * (size_t)n), tok, sizeof(int) * (size_t)n), n, used, (long)st.st_size};
    long tot = 0;
    for (int i = 0; i < ndisk; i++) tot += disk[i].bytes;
    while (tot > disk_max && ndisk > 1) {
        int lru = 0;
        for (int i = 1; i < ndisk; i++) if (disk[i].used < disk[lru].used) lru = i;
        tot -= disk[lru].bytes; disk_drop(lru);
    }
}
static void disk_init(void) {
    if (!disk_max) return;
    if (!*disk_dir) {
        const char *h = getenv("HOME");
        snprintf(disk_dir, sizeof disk_dir, "%s/.lisa", h ? h : "."); mkdir(disk_dir, 0755);
        strncat(disk_dir, "/cache", sizeof disk_dir - strlen(disk_dir) - 1);
    }
    mkdir(disk_dir, 0755);
    DIR *d = opendir(disk_dir);
    if (!d) { fprintf(stderr, "lisa serve: no disk cache: cannot open %s\n", disk_dir); disk_max = 0; return; }
    int cap = lisa_ctx(), *tok = malloc(sizeof(int) * (size_t)cap);
    for (struct dirent *e; (e = readdir(d));) {
        size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".lsnp")) continue;
        char p[2048]; snprintf(p, sizeof p, "%s/%s", disk_dir, e->d_name);
        struct stat st; int n = lisa_peek(p, tok, cap);
        if (n > 0 && n <= cap && !stat(p, &st)) disk_add(p, tok, n, (double)st.st_mtime); // another model's are left alone
    }
    closedir(d); free(tok);
    if (ndisk) fprintf(stderr, "lisa serve: %d cached prompts on disk (%s)\n", ndisk, disk_dir);
}
static void disk_keep(int s, const int *tok, int n) {
    if (!disk_max || n < 1024) return;
    for (int i = 0; i < ndisk; i++)
        if (disk[i].n == n && !memcmp(disk[i].tok, tok, sizeof(int) * (size_t)n)) { disk_use(i); return; }
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)tok[i]) * 1099511628211ull;
    char p[2048]; snprintf(p, sizeof p, "%s/%016llx-%d.lsnp", disk_dir, (unsigned long long)h, n);
    if (lisa_save(s, p)) { fprintf(stderr, "lisa serve: disk cache: %s\n", lisa_error()); return; }
    disk_add(p, tok, n, wall());
}

typedef struct {
    int fd, s, stream, usage, *ptok, np, gen, max, cached, think, done, steps; // steps: lisa_decode calls
    int early;                  // the first token, sent before the first step (first_token), which returns it again: -1 none
    int fill;                   // prompt tokens in the session; it decodes once fill == np
    lisa_sampler smp;
    J *req;                     // the request: its tools' schemas type the call arguments
    int exact;                  // the server picks every token (sampling, logprobs, a schema, a forced call)
    Sampling sp;
    Schema *schema;             // response_format: the content after the reasoning is this JSON (json_object: NULL)
    int json, nocalls, onecall; // json: constrained; nocalls: tool_choice none; onecall: parallel_tool_calls false
    char *force;                // written for the model when its reasoning ends: the start of a forced tool call
    char heal[64]; int nheal;
    float pres, freq, rep;      // OpenAI's presence and frequency penalties, and the multiplicative repetition penalty
    int *count;                 // how often each token was generated, when a penalty needs it
    unsigned char *seen;        // tokens of the prompt, for the repetition penalty
    int *bias_tok, nbias; float *bias; // logit_bias
    int min_gen, no_eos;        // min_tokens, ignore_eos: no turn end before   // a prefill's last word fragment, taken off the prompt: the first token must start with it
    int lp, top;                // logprobs, top_logprobs
    Buf lpe, pend;              // logprob entries of the tokens so far, comma-separated; the pending pick's entry
    int *lpbeg, *lpend, *lpoff, nlp; // per entry: its token's bytes in text, the end of the entry in lpe
    int lpsent;                 // entries streamed
    Buf text;                   // generated text (after the prompt's think_open)
    size_t sent;                // bytes of text already streamed
    int in_call;                // streaming: inside a tool call (held back until the end)
    char id[40], **stop;
    int nstop;
    double t0;
} Slot;
static Slot *slots[64];
static int nslots;


static int *tokens(const char *text, int special, int *n) {
    int len = strlen(text), cap = len + 16, *t = malloc(sizeof(int) * cap);
    *n = lisa_tokenize(text, len, special, t, cap);
    if (*n > cap) { t = realloc(t, sizeof(int) * *n); lisa_tokenize(text, len, special, t, *n); }
    return t;
}
static void add(Buf *b, int *n, int **t, const char *text, int special) { // template and data in one token list
    int k, *x = tokens(text, special, &k);
    *t = realloc(*t, sizeof(int) * (*n + k + 1));
    memcpy(*t + *n, x, sizeof(int) * k);
    *n += k;
    free(x);
    (void)b;
}

// ── prompt ──────────────────────────────────────────────────────────────────────────────────────

static void tool_call_xml(Buf *b, const J *call) {
    J *f = jget(call, "function");
    const char *name = jstr(f, "name"), *args = jstr(f, "arguments");
    bprintf(b, "%s\n<function=%s>\n", chat->tool_open, name ? name : "");
    const char *p = args ? args : "{}";
    J *a = jparse(&p, 0);
    for (J *k = a && a->t == JOBJ ? a->kid : NULL; k; k = k->next) {
        bprintf(b, "<parameter=%s>\n", k->key);
        if (k->t == JSTR) bputs(b, k->s); else bput(b, k->raw, k->rawn);
        bputs(b, "\n</parameter>\n");
    }
    jfree(a);
    bprintf(b, "</function>\n%s", chat->tool_close);
}

// The request's conversation as tokens; data (message text) is tokenized without control tokens.
static int *render(const J *req, int notools, int *n, int *think, int *prefill, const char **err) {
    J *msgs = jget(req, "messages"), *tools = jget(req, "tools");
    if (!msgs || msgs->t != JARR || !msgs->kid) { *err = "messages must be a non-empty array"; return NULL; }
    const char *effort = jstr(req, "reasoning_effort");
    J *kw = jget(req, "chat_template_kwargs"), *et = jget(kw, "enable_thinking");
    if (et && et->t == JBOOL && !et->n) effort = "off";
    int known = 0;
    for (const char *const *e = chat->efforts; effort && e && *e; e++) known |= !strcmp(*e, effort);
    if (effort && !known && !strcmp(effort, "none")) effort = "off", known = 1; // the spec's explicit disable
    if (effort && !known && chat->efforts) { // the model's own template refuses other efforts: say which it has
        static char m[256];
        int k = snprintf(m, sizeof m, "reasoning_effort must be one of:");
        for (const char *const *e = chat->efforts; *e && k < (int)sizeof m - 16; e++) k += snprintf(m + k, sizeof m - k, " %s", *e);
        *err = m;
        return NULL;
    }
    if (!effort && chat->efforts) effort = chat->efforts[0];
    if (effort && !chat->efforts) effort = NULL; // a model without efforts: nothing to set
    int off = effort && !strcmp(effort, "off");
    *think = chat->think_open && !off;
    int *t = NULL;
    *n = 0;
    Buf b = {0};
    add(&b, n, &t, chat->start, 1);
    J *m = msgs->kid;
    const char *role = jstr(m, "role");
    int has_sys = role && (!strcmp(role, "system") || !strcmp(role, "developer"));
    int has_tools = !notools && tools && tools->t == JARR && tools->kid;
    J *last = msgs->kid;
    while (last->next) last = last->next;
    const char *lr = jstr(last, "role");
    // a trailing assistant message is a prefill: the reply continues it, after a closed (empty) reasoning
    J *cf = jget(req, "continue_final_message"), *ag = jget(req, "add_generation_prompt");
    if (cf && cf->n && ag && ag->n) { *err = "continue_final_message and add_generation_prompt are exclusive"; return NULL; }
    *prefill = lr && !strcmp(lr, "assistant") && !jget(last, "tool_calls") && !(ag && ag->t == JBOOL && ag->n);
    if (*prefill) *think = 0;
    if (has_sys || has_tools || (chat->effort && effort)) {
        add(&b, n, &t, chat->open[LISA_SYSTEM], 1);
        if (chat->effort && effort) { Buf e = {0}; bprintf(&e, chat->effort, effort); add(&b, n, &t, e.p, 1); bfree(&e); }
        if (has_sys) {
            Buf c = {0};
            if (content(&c, m)) { *err = "image input is not supported: the engine reads text only"; bfree(&c); free(t); return NULL; }
            add(&b, n, &t, bstr(&c), 0); bfree(&c); m = m->next;
        }
        if (has_tools) {
            add(&b, n, &t, chat->tools_intro, 1);
            Buf s = {0};
            for (J *k = tools->kid; k; k = k->next) {
                if (chat->tools_spaced) spaced(&s, k->raw, k->rawn); else bput(&s, k->raw, k->rawn);
                bputs(&s, "\n");
            }
            add(&b, n, &t, s.p, 0);
            bfree(&s);
            add(&b, n, &t, chat->tools_outro, 1);
        }
        add(&b, n, &t, chat->close[LISA_SYSTEM], 1);
    }
    for (; m; m = m->next) {
        role = jstr(m, "role");
        if (!role) { *err = "a message has no role"; free(t); return NULL; }
        Buf c = {0};
        if (content(&c, m)) { *err = "image input is not supported: the engine reads text only"; bfree(&c); free(t); return NULL; }
        if (!strcmp(role, "assistant")) {
            add(&b, n, &t, lisa_reply(1), 1);
            add(&b, n, &t, bstr(&c), 0);
            if (*prefill && m == last) { bfree(&c); break; } // left open: the reply continues it
            J *calls = jget(m, "tool_calls");
            for (J *k = calls && calls->t == JARR ? calls->kid : NULL; k; k = k->next) {
                Buf x = {0}; tool_call_xml(&x, k); add(&b, n, &t, x.p, 1); bfree(&x);
            }
            add(&b, n, &t, eog_text, 1);
            add(&b, n, &t, chat->close[LISA_ASSISTANT], 1);
        } else {
            int r = !strcmp(role, "tool") ? LISA_TOOL : !strcmp(role, "user") ? LISA_USER : LISA_SYSTEM;
            add(&b, n, &t, chat->open[r], 1);
            add(&b, n, &t, bstr(&c), 0);
            add(&b, n, &t, chat->close[r], 1);
        }
        bfree(&c);
    }
    if (!*prefill) add(&b, n, &t, lisa_reply(off), 1);
    return t;
}

// ── sessions and the prompt cache ───────────────────────────────────────────────────────────────

static void cache_drop(int i) { lisa_free(cache[i].s); free(cache[i].tok); cache[i] = cache[--ncache]; }
static int session(void) {
    for (;;) {
        int s = lisa_session();
        if (s >= 0) return s;
        int lru = -1;
        for (int i = 0; i < ncache; i++) if (lru < 0 || cache[i].used < cache[lru].used) lru = i;
        if (lru < 0) return -1;
        cache_drop(lru);
    }
}

// A session for tok[0..n): the longest cached prompt that is a prefix of it, forked (*reused tokens), or a new one.
// The rest is prefilled by fill_some, a chunk at a time between decode steps.
// An exact session needs at least one token appended: its first pick comes from the logits that append leaves.
static int start(const int *tok, int n, int exact, int *reused) {
    int best = -1, bl = 0;
    for (int i = 0; i < ncache; i++) {
        Cache *c = &cache[i];
        if (c->n <= n - exact && c->n > bl && !memcmp(c->tok, tok, sizeof(int) * c->n)) { best = i; bl = c->n; }
    }
    int db = -1; // a longer prefix on disk
    for (int i = 0; i < ndisk; i++)
        if (disk[i].n <= n - exact && disk[i].n > bl && (db < 0 || disk[i].n > disk[db].n) && !memcmp(disk[i].tok, tok, sizeof(int) * disk[i].n)) db = i;
    int s;
    if (db >= 0) {
        if ((s = session()) < 0) return -1;
        if (!lisa_restore(s, disk[db].path)) { disk_use(db); *reused = disk[db].n; return s; }
        fprintf(stderr, "lisa serve: disk cache: %s\n", lisa_error());
        disk_drop(db); lisa_free(s);
    }
    if (best >= 0) { cache[best].used = now(); if ((s = lisa_fork(cache[best].s)) < 0) { cache_drop(best); best = -1; bl = 0; } }
    if (best < 0 && (s = session()) < 0) return -1;
    *reused = bl;
    return s;
}
// Once prefilled, a long prompt is kept (forked) for the next turn of its conversation; so is a checkpoint shortly
// before its end, for prompts that share all but their tail (another question under the same document). The
// recurrent layers' state cannot be cut back to an earlier position, so only a kept position can be resumed.
static int checkpoint(int n) { return n >= 1024 ? (n - 256) / 512 * 512 : 0; }
static void keep_prompt(int s, const int *tok, int n) {
    for (int i = 0; i < ncache; i++)
        if (cache[i].n == n && !memcmp(cache[i].tok, tok, sizeof(int) * n)) { cache[i].used = now(); return; }
    if (n >= 256 && max_sessions > 2) {
        int keep = lisa_fork(s);
        if (keep < 0 && ncache) { int lru = 0; for (int i = 1; i < ncache; i++) if (cache[i].used < cache[lru].used) lru = i; cache_drop(lru); keep = lisa_fork(s); }
        if (keep >= 0) {
            if (ncache == 64) cache_drop(0);
            cache[ncache++] = (Cache){keep, memcpy(malloc(sizeof(int) * n), tok, sizeof(int) * n), n, now()};
        }
    }
    disk_keep(s, tok, n);
}

// ── HTTP ────────────────────────────────────────────────────────────────────────────────────────

static int send_all(int fd, const char *p, size_t n) {
    while (n) { ssize_t w = write(fd, p, n); if (w <= 0) { if (w < 0 && errno == EINTR) continue; return -1; } p += w; n -= w; }
    return 0;
}
static void respond(int fd, int code, const char *type, const char *body) {
    Buf h = {0};
    bprintf(&h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nAccess-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n%s", code, code == 200 ? "OK" : code == 404 ? "Not Found" : code == 503 ? "Busy" : "Bad Request",
            type, strlen(body), body);
    send_all(fd, h.p, h.n);
    bfree(&h);
    close(fd);
}
static void error(int fd, int code, const char *msg) {
    Buf b = {0};
    bputs(&b, "{\"error\":{\"message\":"); jq(&b, msg); bprintf(&b, ",\"type\":\"%s\"}}", code == 503 ? "server_busy" : "invalid_request_error");
    respond(fd, code, "application/json", b.p);
    bfree(&b);
}

// ── replies ─────────────────────────────────────────────────────────────────────────────────────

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

static void usage(Buf *b, const Slot *x) {
    bprintf(b, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%d}}", x->np, x->gen, x->np + x->gen, x->cached);
}
static void chunk_head(Buf *b, const Slot *x) {
    bprintf(b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", x->id, (long)x->t0);
    jq(b, model_id);
}

// Where the content starts in the text: after the reasoning's close; -1 while the reasoning goes on.
static long content_at(const Slot *x) {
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
static int stream_more(Slot *x, int final) {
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

static void finish(Slot *x, const char *why) {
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

// ── requests ────────────────────────────────────────────────────────────────────────────────────

static void models(int fd) {
    Buf b = {0};
    bputs(&b, "{\"object\":\"list\",\"data\":[{\"id\":"); jq(&b, model_id);
    bprintf(&b, ",\"object\":\"model\",\"owned_by\":\"lisa\",\"context_length\":%d,\"description\":", lisa_ctx());
    jq(&b, chat->name); bputs(&b, "}]}");
    respond(fd, 200, "application/json", b.p);
    bfree(&b);
}

static void slot_free(Slot *x) {
    for (int k = 0; k < x->nstop; k++) free(x->stop[k]);
    free(x->stop); free(x->ptok); bfree(&x->text); jfree(x->req); schema_free(x->schema); free(x->force);
    free(x->count); free(x->seen); free(x->bias_tok); free(x->bias);
    bfree(&x->lpe); bfree(&x->pend); free(x->lpbeg); free(x->lpend); free(x->lpoff);
    free(x);
}

// The request's choices that are not the conversation: 0, or -1 with *err for a value the server cannot honour
// (a refusal says so, where ignoring it would not).
static int options(Slot *x, const J *req, const char **err) {
    // parameters that would change the reply and that the engine has no way to honour (metadata such as user or store
    // changes nothing, and passes)
    static const char *const refused[][2] = {
        {"functions", "functions is the legacy form of tools: send tools"},
        {"function_call", "function_call is the legacy form of tool_choice: send tool_choice"},
        {"audio", "audio output is not supported: the engine writes text only"},
        {"prediction", "predicted outputs are not supported"},
        {"web_search_options", "web search is not supported"},
    };
    for (size_t i = 0; i < sizeof refused / sizeof *refused; i++) {
        J *v = jget(req, refused[i][0]);
        if (v && v->t != JNULL) { *err = refused[i][1]; return -1; }
    }
    J *mo = jget(req, "modalities");
    for (J *k = mo && mo->t == JARR ? mo->kid : NULL; k; k = k->next)
        if (k->t != JSTR || strcmp(k->s, "text")) { *err = "modalities: the engine writes text only"; return -1; }
    J *n = jget(req, "n");
    if (n && (n->t != JNUM || n->n != 1)) { *err = "n must be 1: one choice per request"; return -1; }
    x->smp = chat->sampler;
    x->smp.temperature = jnum(req, "temperature", x->smp.temperature);
    x->smp.top_p = jnum(req, "top_p", x->smp.top_p);
    x->smp.top_k = (int)jnum(req, "top_k", x->smp.top_k);
    x->smp.min_p = jnum(req, "min_p", x->smp.min_p);
    J *sd = jget(req, "seed");
    x->smp.seed = sd && sd->t == JNUM ? (uint64_t)sd->n : ((uint64_t)rand() << 32 | (uint64_t)rand()) + 1;
    x->sp = (Sampling){x->smp.temperature, x->smp.top_p, x->smp.min_p, x->smp.top_k,
                       x->smp.seed * 0x9e3779b97f4a7c15ull ? x->smp.seed * 0x9e3779b97f4a7c15ull : 1};
    if (x->sp.temperature < 0 || x->sp.top_p <= 0 || x->sp.top_p > 1) { *err = "temperature must be >= 0 and top_p in (0, 1]"; return -1; }
    x->lp = jnum(req, "logprobs", 0) != 0;
    x->top = (int)jnum(req, "top_logprobs", 0);
    if (x->top < 0 || x->top > 20) { *err = "top_logprobs must be 0 to 20"; return -1; }
    if (x->top && !x->lp) { *err = "top_logprobs needs logprobs: true"; return -1; }
    J *rf = jget(req, "response_format");
    const char *rt = jstr(rf, "type");
    if (rt && !strcmp(rt, "json_object")) x->json = 1;
    else if (rt && !strcmp(rt, "json_schema")) {
        J *js = jget(rf, "json_schema"), *sc = jget(js, "schema");
        if (!sc) { *err = "response_format json_schema needs json_schema.schema"; return -1; }
        if (!(x->schema = schema_compile(sc, err))) return -1;
        x->json = 1;
    } else if (rt && strcmp(rt, "text")) { *err = "response_format type must be text, json_object or json_schema"; return -1; }
    if (x->json && !x->schema && !(x->schema = schema_compile(NULL, err))) return -1;
    J *tc = jget(req, "tool_choice"), *tools = jget(req, "tools");
    int has_tools = tools && tools->t == JARR && tools->kid;
    const char *named = jstr(jget(tc, "function"), "name");
    if (tc && tc->t == JSTR && !strcmp(tc->s, "none")) x->nocalls = 1;
    else if (tc && tc->t == JSTR && !strcmp(tc->s, "required")) {
        if (!has_tools) { *err = "tool_choice required needs tools"; return -1; }
        Buf f = {0}; bprintf(&f, "\n\n%s\n<function=", chat->tool_open); x->force = f.p;
    } else if (named) {
        int found = 0;
        for (J *t = has_tools ? tools->kid : NULL; t; t = t->next) { const char *nm = jstr(jget(t, "function"), "name"); found |= nm && !strcmp(nm, named); }
        if (!found) { *err = "tool_choice names a function that is not in tools"; return -1; }
        Buf f = {0}; bprintf(&f, "\n\n%s\n<function=%s>\n", chat->tool_open, named); x->force = f.p;
    } else if (tc && !(tc->t == JSTR && !strcmp(tc->s, "auto"))) { *err = "tool_choice must be none, auto, required or a function"; return -1; }
    if (x->json && x->force) { *err = "response_format JSON and a forced tool call exclude each other"; return -1; }
    x->pres = jnum(req, "presence_penalty", 0);
    x->freq = jnum(req, "frequency_penalty", 0);
    x->rep = jnum(req, "repetition_penalty", 1);
    if (x->pres < -2 || x->pres > 2 || x->freq < -2 || x->freq > 2) { *err = "presence_penalty and frequency_penalty must be -2 to 2"; return -1; }
    if (x->rep <= 0) { *err = "repetition_penalty must be above 0"; return -1; }
    J *lb = jget(req, "logit_bias");
    if (lb && lb->t != JOBJ && lb->t != JNULL) { *err = "logit_bias must be an object of token ids to biases"; return -1; }
    for (J *k = lb && lb->t == JOBJ ? lb->kid : NULL; k; k = k->next) {
        char *e;
        long id = strtol(k->key ? k->key : "", &e, 10);
        if (!k->key || *e || id < 0 || id >= lisa_vocab() || k->t != JNUM || k->n < -100 || k->n > 100) {
            *err = "logit_bias maps token ids of the vocabulary to biases from -100 to 100"; return -1; }
        x->bias_tok = realloc(x->bias_tok, sizeof(int) * (x->nbias + 1));
        x->bias = realloc(x->bias, sizeof(float) * (x->nbias + 1));
        x->bias_tok[x->nbias] = (int)id; x->bias[x->nbias++] = (float)k->n;
    }
    if (x->pres || x->freq || x->rep != 1) x->count = calloc(lisa_vocab(), sizeof(int));
    x->min_gen = (int)jnum(req, "min_tokens", 0);
    x->no_eos = jnum(req, "ignore_eos", 0) != 0;
    if (x->min_gen < 0) { *err = "min_tokens must be at least 0"; return -1; }
    J *pc = jget(req, "parallel_tool_calls");
    x->onecall = pc && pc->t == JBOOL && !pc->n;
    x->exact = x->lp || x->json || x->force || x->count || x->nbias; // plain sampling runs in the engine, drafts and all
    return 0;
}

static void completion(int fd, const char *body) {
    const char *p = body;
    J *req = jparse(&p, 0);
    if (!req || req->t != JOBJ) { error(fd, 400, "the body is not a JSON object"); jfree(req); return; }
    if (nslots == 64) { error(fd, 503, "too many requests at once"); jfree(req); return; }
    const char *err = NULL;
    Slot *x = calloc(1, sizeof *x);
    x->req = req; x->early = -1;
    if (options(x, req, &err)) { error(fd, 400, err); slot_free(x); return; }
    int np, think, prefill, *tok = render(req, x->nocalls, &np, &think, &prefill, &err);
    if (!tok) { error(fd, 400, err); slot_free(x); return; }
    if (x->rep != 1) {
        x->seen = calloc(lisa_vocab(), 1);
        for (int i = 0; i < np; i++) if (tok[i] >= 0 && tok[i] < lisa_vocab()) x->seen[tok[i]] = 1;
    }
    if (prefill && !x->json && np > 1) { // a prefill that ends inside a word: let the model choose how the word is cut
        int len;
        const char *pc = vocab_piece(tok[np - 1], &len);
        int word = len > 1 && len < (int)sizeof x->heal; // one letter leaves the model little to choose
        for (int i = 0; word && i < len; i++) word = isalnum((unsigned char)pc[i]) || (i == 0 && pc[i] == ' ');
        if (word && isalnum((unsigned char)pc[len - 1])) { memcpy(x->heal, pc, len); x->nheal = len; np--; x->exact = 1; }
    }
    x->fd = fd; x->t0 = now(); x->np = np; x->ptok = tok;
    snprintf(x->id, sizeof x->id, "chatcmpl-%lx%04x", (long)time(NULL), rand() & 0xffff);
    x->stream = jnum(req, "stream", 0) != 0;
    x->usage = jnum(jget(req, "stream_options"), "include_usage", 0) != 0;
    x->max = (int)jnum(req, "max_completion_tokens", jnum(req, "max_tokens", 1 << 30));
    if (x->max < 1) { error(fd, 400, "max_tokens must be at least 1"); x->fd = -1; slot_free(x); return; }
    x->think = think; // the prompt ends inside the reasoning unless the effort is off
    if (x->force && !think) { // no reasoning: the forced call starts the reply
        int k, *ft = tokens(x->force, 1, &k);
        x->ptok = tok = realloc(tok, sizeof(int) * (np + k));
        memcpy(tok + np, ft, sizeof(int) * k); free(ft);
        x->np = np = np + k;
        bputs(&x->text, x->force);
        free(x->force); x->force = NULL;
    }
    J *st = jget(req, "stop");
    if (st && st->t == JSTR) { x->stop = malloc(sizeof(char *)); x->stop[x->nstop++] = xstrdup(st->s); }
    else if (st && st->t == JARR) for (J *k = st->kid; k; k = k->next) if (k->t == JSTR) {
        x->stop = realloc(x->stop, sizeof(char *) * (x->nstop + 1)); x->stop[x->nstop++] = xstrdup(k->s); }
    if (np >= lisa_ctx()) { error(fd, 400, "the conversation is longer than the context"); slot_free(x); return; }
    if ((x->s = start(tok, np, x->exact, &x->cached)) < 0) { error(fd, 503, lisa_error()); slot_free(x); return; }
    lisa_exact(x->s, x->exact);
    if (!x->exact) lisa_sample(x->s, &x->smp);
    if (x->no_eos || x->min_gen) lisa_min_len(x->s, x->no_eos ? INT_MAX : np + x->min_gen);
    lisa_max_len(x->s, x->max < INT_MAX - np ? np + x->max : 0); // where the completion stops at the latest
    x->fill = x->cached;
    if (x->stream) {
        const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        Buf o = {0};
        bputs(&o, h);
        chunk_head(&o, x);
        bputs(&o, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
        if (send_all(fd, o.p, o.n)) x->done = 1;
        bfree(&o);
    }
    slots[nslots++] = x;
}

typedef struct { int fd; Buf in; double t; } Client;

// A complete request in c->in: route it. 1 when handled (the fd now belongs to a reply or a slot).
static int request(Client *c) {
    char *h = c->in.p, *end = h ? strstr(h, "\r\n\r\n") : NULL;
    if (!end) return 0;
    size_t hl = end + 4 - h, cl = 0;
    char *v = strcasestr(h, "\ncontent-length:");
    if (v && v < end) cl = strtoul(v + 16, NULL, 10);
    if (c->in.n < hl + cl) return 0;
    char method[8] = "", path[256] = "";
    sscanf(h, "%7s %255s", method, path);
    char *q = strchr(path, '?');
    if (q) *q = 0;
    if (!strcmp(method, "OPTIONS"))
        respond(c->fd, 200, "text/plain", ""); // CORS preflight
    else if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/")))
        respond(c->fd, 200, "application/json", "{\"status\":\"ok\"}");
    else if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) models(c->fd);
    else if (!strcmp(method, "POST") && (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"))) {
        char *body = strndup(h + hl, cl);
        completion(c->fd, body);
        free(body);
    } else error(c->fd, 404, "unknown endpoint");
    return 1;
}

// ── decoding ────────────────────────────────────────────────────────────────────────────────────

// An exact session's next token, from the logits its last step or append left: sampled, or constrained to the schema
// once the reasoning is over, with its logprob entry. 0, or -1 when the schema allows no token.
static int pick(Slot *x) {
    long c = content_at(x);
    int cons = x->json && c >= 0;
    int heal = x->nheal && !x->gen, early = x->no_eos || x->gen < x->min_gen, adjust = heal || x->count || x->nbias || early;
    if (!cons && !adjust && x->sp.temperature <= 0 && !x->lp) return 0; // the engine's own greedy pick stands
    const float *lg = lisa_logits(x->s);
    if (!lg) return 0;
    int nv = lisa_vocab();
    float *masked = NULL;
    if (adjust) {
        masked = malloc(sizeof(float) * nv);
        memcpy(masked, lg, sizeof(float) * nv);
        for (int t = 0; x->count && t < nv; t++) {
            int c = x->count[t];
            if (x->rep != 1 && (c || x->seen[t])) masked[t] = masked[t] > 0 ? masked[t] / x->rep : masked[t] * x->rep;
            if (c) masked[t] -= x->freq * c + x->pres;
        }
        for (int i = 0; i < x->nbias; i++) masked[x->bias_tok[i]] += x->bias[i];
        for (int t = 0; early && t < nv; t++) if (lisa_eog(t)) masked[t] = -1e30f; // not the end yet
        for (int t = 0; heal && t < nv; t++) { // only the tokens that write the fragment again, and maybe more
            int len;
            const char *pc = vocab_piece(t, &len);
            if (len < x->nheal || memcmp(pc, x->heal, x->nheal)) masked[t] = -1e30f;
        }
        lg = masked;
    }
    int tok = choose(lg, nv, &x->sp, cons ? x->schema : NULL, cons ? x->text.p + c : NULL, cons ? (int)(x->text.n - c) : 0);
    if (tok < 0) { free(masked); return -1; }
    lisa_pick(x->s, tok);
    if (x->lp) { x->pend.n = 0; logprob_entry(&x->pend, lg, nv, tok, x->top); }
    free(masked);
    return 0;
}

// A decoded token into the slot's text, with its logprob entry when one was made.
static void take(Slot *x, int t) {
    size_t beg = x->text.n;
    char pc[256];
    int n = lisa_piece(t, pc, sizeof pc), skip = 0;
    if (n > (int)sizeof pc) n = sizeof pc;
    if (x->nheal && !x->gen) { // the fragment the prompt gave back: the client has it already
        skip = n >= x->nheal && !memcmp(pc, x->heal, x->nheal) ? x->nheal : 0;
        x->nheal = 0;
    }
    bput(&x->text, pc + skip, n - skip);
    x->gen++;
    if (x->count && t >= 0 && t < lisa_vocab()) x->count[t]++;
    if (x->lp && x->pend.n) {
        x->lpbeg = realloc(x->lpbeg, sizeof(int) * (x->nlp + 1));
        x->lpend = realloc(x->lpend, sizeof(int) * (x->nlp + 1));
        x->lpoff = realloc(x->lpoff, sizeof(int) * (x->nlp + 1));
        bput(&x->lpe, x->pend.p, x->pend.n);
        x->lpbeg[x->nlp] = (int)beg; x->lpend[x->nlp] = (int)x->text.n; x->lpoff[x->nlp++] = (int)x->lpe.n;
        x->pend.n = 0;
    }
}

// After a step: 1 when the completion ends here (a stop string, the first call with parallel calls off).
static int ended_by_text(Slot *x) {
    long c = content_at(x);
    if (c < 0) return 0;
    char *t = x->text.p ? x->text.p : "";
    for (int k = 0; k < x->nstop; k++) {
        char *f = strstr(t + c, x->stop[k]);
        if (f) { x->text.n = f - t; t[x->text.n] = 0; return 1; }
    }
    if (x->onecall && !x->json && !x->nocalls) {
        char *f = strstr(t + c, chat->tool_close);
        if (f) { x->text.n = f - t + strlen(chat->tool_close); t[x->text.n] = 0; return 1; }
    }
    return 0;
}

// A JSON answer must fit: once the budget left is only the answer's reserve, the reasoning is closed for the model.
static int json_due(const Slot *x) {
    int reserve = x->max / 2 < 256 ? x->max / 2 : 256;
    return x->json && x->think && content_at(x) < 0 && x->max - x->gen <= reserve;
}
static int close_reasoning(Slot *x) {
    Buf b = {0};
    bprintf(&b, "%s\n\n", chat->think_close);
    int k, *t = tokens(b.p, 1, &k), r = lisa_append(x->s, t, k);
    free(t);
    if (!r) { bputs(&x->text, b.p); x->gen += k; }
    bfree(&b);
    return r;
}

// The reasoning just ended and a tool call is forced: write its start for the model. 0, or -1 if the context is full.
static int force_call(Slot *x) {
    int k, *ft = tokens(x->force, 1, &k), r = lisa_append(x->s, ft, k);
    free(ft);
    if (r) return -1;
    bputs(&x->text, x->force);
    x->gen += k;
    free(x->force); x->force = NULL;
    return 0;
}

// A stream's first token as soon as its prompt is in, as Splash sends it: the pending pick, before the first step drafts
// past it (that step returns it again, and the decode loop skips it). A turn end is left to the step.
static void first_token(Slot *x) {
    int t = lisa_next(x->s);
    if (t < 0 || lisa_eog(t)) return;
    take(x, t); x->early = t;
    if (ended_by_text(x)) finish(x, "stop");
    else if (x->gen >= x->max) finish(x, "length");
    else if (stream_more(x, 0)) { fprintf(stderr, "lisa serve: %s: the client left\n", x->id); close(x->fd); x->done = 1; }
}

// ── main loop ───────────────────────────────────────────────────────────────────────────────────

#ifndef MAIN
#define MAIN main
#endif

int MAIN(int argc, char **argv) {
    lisa_config cfg = {0};
    const char *host = "127.0.0.1";
    int port = 8080;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-m") && v) cfg.model = argv[++i];
        else if (!strcmp(a, "--host") && v) host = argv[++i];
        else if (!strcmp(a, "--port") && v) port = atoi(argv[++i]);
        else if (!strcmp(a, "--ctx") && v) cfg.ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--sessions") && v) cfg.sessions = atoi(argv[++i]);
        else if (!strcmp(a, "--kv") && v) { const char *f = argv[++i]; cfg.kv = !strcmp(f, "f16") ? 16 : !strcmp(f, "q8") ? 8 : !strcmp(f, "q4") ? 4 : -1; }
        else if (!strcmp(a, "--name") && v) model_id = argv[++i];
        else if (!strcmp(a, "--draft") && v) cfg.draft = argv[++i];
        else if (!strcmp(a, "--disk-cache") && v) disk_max = (long)(atof(argv[++i]) * (1 << 30));
        else if (!strcmp(a, "--disk-cache-dir") && v) snprintf(disk_dir, sizeof disk_dir, "%s", argv[++i]);
        else {
            fputs("usage: lisa serve [-m model] [--host addr] [--port n] [--ctx tokens] [--sessions n] [--kv f16|q8|q4] [--name id]\n"
                  "                  [--draft dflash2] [--disk-cache GiB] [--disk-cache-dir dir]\n"
                  "  OpenAI-compatible: POST /v1/chat/completions, GET /v1/models, GET /health\n"
                  "  --sessions        engine sessions shared by running requests and cached prompts (default 8)\n"
                  "  --draft           a DFlash2 draft in place of MTP (a Hugging Face id such as\n"
                  "                    incoai/Qwen4-35B-A3B-DFlash2, or a directory): a lone request decodes faster\n"
                  "  --disk-cache      GiB of prompt snapshots kept on disk (default 32; 0: none)\n"
                  "  --disk-cache-dir  where they are (default ~/.lisa/cache)\n", stderr);
            return 2;
        }
    }
    if (!cfg.sessions) cfg.sessions = 8;
    max_sessions = cfg.sessions;
    signal(SIGPIPE, SIG_IGN);
    if (lisa_load(&cfg)) die("cannot load the model: %s", lisa_error());
    chat = lisa_info();
    vocab_init();
    disk_init();
    { // the text of the turn-ending token: the first token of the user message's close
        int t[8], n = lisa_tokenize(chat->close[LISA_USER], strlen(chat->close[LISA_USER]), 1, t, 8);
        if (n > 0 && lisa_eog(t[0])) eog_text[lisa_piece(t[0], eog_text, sizeof eog_text - 1)] = 0;
    }
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons(port)};
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) die("--host must be an IPv4 address");
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 64)) die("cannot listen on %s:%d: %s", host, port, strerror(errno));
    fprintf(stderr, "lisa serve: %s on http://%s:%d/v1 (model id \"%s\", %d tokens per session, %d sessions)\n", chat->name,
            host, port, model_id, lisa_ctx(), cfg.sessions);
    Client cl[64];
    int ncl = 0;
    srand((unsigned)time(NULL));
    for (;;) {
        struct pollfd pf[65];
        pf[0] = (struct pollfd){ls, POLLIN, 0};
        for (int i = 0; i < ncl; i++) pf[i + 1] = (struct pollfd){cl[i].fd, POLLIN, 0};
        int busy = 0;
        for (int i = 0; i < nslots; i++) busy |= !slots[i]->done; // decoding or prefilling
        poll(pf, ncl + 1, busy ? 0 : 1000);
        if (pf[0].revents & POLLIN) {
            int fd = accept(ls, NULL, NULL);
            if (fd >= 0 && ncl < 64) cl[ncl++] = (Client){fd, {0}, now()};
            else if (fd >= 0) close(fd);
        }
        for (int i = 0; i < ncl; i++) {
            int gone = 0;
            if (pf[i + 1].revents & (POLLIN | POLLHUP)) {
                char tmp[65536];
                ssize_t r = read(cl[i].fd, tmp, sizeof tmp);
                if (r <= 0) { close(cl[i].fd); gone = 1; }
                else { bput(&cl[i].in, tmp, r); if (request(&cl[i])) gone = 1; }
            } else if (now() - cl[i].t > 60) { close(cl[i].fd); gone = 1; }
            if (gone) { bfree(&cl[i].in); cl[i--] = cl[--ncl]; }
        }
        // one prompt chunk, of the waiting prompt with the least left: a long prompt stalls neither the running
        // completions nor the short prompts that arrive while it prefills
        int pi = -1;
        for (int i = 0; i < nslots; i++) {
            Slot *x = slots[i];
            if (!x->done && x->fill < x->np && (pi < 0 || x->np - x->fill < slots[pi]->np - slots[pi]->fill)) pi = i;
        }
        if (pi >= 0) {
            Slot *x = slots[pi];
            // a prompt alone takes the engine's largest forward (its experts' weights are read once per chunk); beside
            // running completions it takes 512 rows, so their streams keep flowing
            int busy = 0;
            for (int i = 0; i < nslots; i++) busy |= !slots[i]->done && slots[i]->fill == slots[i]->np;
            int most = busy ? 512 : LISA_PROMPT_ROWS;
            int k = x->np - x->fill < most ? x->np - x->fill : most, cp = checkpoint(x->np);
            if (cp > x->fill && x->fill + k > cp) k = cp - x->fill; // a chunk ends at the checkpoint
            if (lisa_append(x->s, x->ptok + x->fill, k)) { // a stream has sent its headers: it can only end
                if (x->stream) close(x->fd); else error(x->fd, 503, lisa_error());
                x->done = 1;
            } else if ((x->fill += k) == cp && cp < x->np) keep_prompt(x->s, x->ptok, cp);
            else if (x->fill == x->np) {
                if (x->exact && pick(x)) { finish(x, "stop"); } // the first pick, before anything else runs the model
                else if (!x->exact && x->stream) first_token(x);
                keep_prompt(x->s, x->ptok, x->np);
            }
        }
        // a client that hung up (a timeout, a cancel) ends its completion: nothing else would stop it before the
        // context fills. A stream notices on its next write; a plain request only by peeking at its socket.
        for (int i = 0; i < nslots; i++) {
            Slot *x = slots[i];
            char c;
            if (!x->done && !x->stream && recv(x->fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0) {
                fprintf(stderr, "lisa serve: %s: the client left\n", x->id);
                close(x->fd);
                x->done = 1;
            }
        }
        // one decode step for every running completion: the speculative ones together, the exact ones (whose tokens the
        // server picks) in groups of at most 8, each group's picks made before anything else runs the model
        int idx[64], n = 0, out[64 * LISA_STEP], nout[64];
        for (int pass = 0; pass < 2; pass++) {
            n = 0;
            for (int i = 0; i < nslots; i++)
                if (!slots[i]->done && slots[i]->fill == slots[i]->np && slots[i]->exact == pass) idx[n++] = i;
            for (int a = 0; a < n; a += pass ? 8 : 64) {
                int m = n - a < (pass ? 8 : 64) ? n - a : (pass ? 8 : 64), grp[64];
                for (int j = 0; j < m; j++) grp[j] = slots[idx[a + j]]->s;
                int fail = lisa_decode(m, grp, NULL, out, nout);
                int forced[8], nf = 0;
                for (int j = 0; j < m; j++) {
                    Slot *x = slots[idx[a + j]];
                    if (fail) { finish(x, "length"); continue; }
                    x->steps++;
                    int ended = 0, k0 = 0;
                    if (x->early >= 0 && nout[j] > 0) { // first_token sent this step's first token
                        if (out[j * LISA_STEP] != x->early) fprintf(stderr, "lisa serve: %s: the first step's token differs from the one sent\n", x->id);
                        x->early = -1; k0 = 1;
                    }
                    for (int k = k0; k < nout[j] && !ended && x->gen < x->max; k++) { // accepted drafts past the cap are dropped
                        int t = out[j * LISA_STEP + k];
                        if (lisa_eog(t)) { ended = 1; break; }
                        take(x, t);
                    }
                    ended |= ended_by_text(x); // also when the step ended the turn: it may hold a stop string
                    if (ended) finish(x, "stop");
                    else if (x->gen >= x->max || lisa_len(x->s) >= lisa_ctx() - LISA_STEP) finish(x, "length");
                    else if (x->stream && stream_more(x, 0)) { fprintf(stderr, "lisa serve: %s: the client left\n", x->id); close(x->fd); x->done = 1; }
                    else if ((x->force && content_at(x) >= 0) || json_due(x)) forced[nf++] = j; // after the others' picks: it appends
                    else if (pass && pick(x)) finish(x, "stop");
                }
                for (int f = 0; f < nf; f++) {
                    Slot *x = slots[idx[a + forced[f]]];
                    if (x->force ? force_call(x) : close_reasoning(x)) finish(x, "length");
                    else if (pick(x)) finish(x, "stop");
                }
            }
        }
        for (int i = 0; i < nslots; i++) {
            Slot *x = slots[i];
            if (!x->done) continue;
            lisa_free(x->s);
            slot_free(x);
            slots[i--] = slots[--nslots];
        }
    }
}
