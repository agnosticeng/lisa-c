// lisa serve: HTTP requests: their routes, and a completion's options and start.
#include "serve.h"
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void models(int fd) {
    Buf b = {0};
    bputs(&b, "{\"object\":\"list\",\"data\":[{\"id\":"); jq(&b, model_id);
    bprintf(&b, ",\"object\":\"model\",\"owned_by\":\"lisa\",\"context_length\":%d,\"description\":", lisa_ctx());
    jq(&b, chat->name); bputs(&b, "}]}");
    respond(fd, 200, "application/json", b.p);
    bfree(&b);
}

void slot_free(Slot *x) {
    for (int k = 0; k < x->nstop; k++) free(x->stop[k]);
    for (int k = 0; k < x->nimages; k++) { lisa_image_free(x->images[k]); free(x->images[k]); }
    free(x->images); free(x->stop); free(x->ptok); bfree(&x->text); jfree(x->req); schema_free(x->schema); free(x->force);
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
    int np, think, prefill, head, gen, *tok = render_prompt(x, &np, &think, &prefill, &head, &gen, &err);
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
    x->fd = fd; x->t0 = now(); x->created = (long)time(NULL); x->np = np; x->ptok = tok;
    snprintf(x->id, sizeof x->id, "chatcmpl-%lx%04x", x->created, rand() & 0xffff);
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
    if (x->exact) lisa_choose(x->s, choose_next, x);
    if (!x->exact) lisa_sample(x->s, &x->smp);
    if (x->no_eos || x->min_gen) lisa_min_len(x->s, x->no_eos ? INT_MAX : np + x->min_gen);
    lisa_max_len(x->s, x->max < INT_MAX - np ? np + x->max : 0); // where the completion stops at the latest
    x->fill = x->cached;
    static long uids;
    x->uid = ++uids;
    x->head = head / 32 * 32; // Splash's points lie on whole 32-token pages
    x->replay = (gen < np ? gen : np) / 32 * 32;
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

// A complete request in c->in: route it. 1 when handled (the fd now belongs to a reply or a slot).
int request(Client *c) {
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
