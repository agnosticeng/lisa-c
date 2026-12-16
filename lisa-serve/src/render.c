// lisa serve: a request's messages, their images and its tools as the prompt's tokens, by the model's chat template.
#include "serve.h"
#include <stdlib.h>
#include <string.h>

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

const lisa_chat *chat;
const char *model_id = "lisa";
char eog_text[64];


// The tokens of the last 16 long message texts, as Splash's PromptTokenizer keeps the tokens of its last 16 prompts
// whole messages: a request that repeats a document or a conversation's earlier messages does not tokenize them again.
enum { TC_N = 16, TC_MIN = 256 };
static struct { char *text; int special, n, *tok; double used; } tcache[TC_N];
int *tokens(const char *text, int special, int *n) {
    int len = strlen(text), cap = len + 16, *t;
    if (len >= TC_MIN)
        for (int i = 0; i < TC_N; i++)
            if (tcache[i].text && tcache[i].special == special && !strcmp(tcache[i].text, text)) {
                tcache[i].used = now(); *n = tcache[i].n;
                t = malloc(sizeof(int) * (*n + 1)); memcpy(t, tcache[i].tok, sizeof(int) * *n);
                return t;
            }
    t = malloc(sizeof(int) * cap);
    *n = lisa_tokenize(text, len, special, t, cap);
    if (*n > cap) { t = realloc(t, sizeof(int) * *n); lisa_tokenize(text, len, special, t, *n); }
    if (len >= TC_MIN) {
        int v = 0;
        for (int i = 1; i < TC_N; i++) if (!tcache[i].text || (tcache[v].text && tcache[i].used < tcache[v].used)) v = i;
        free(tcache[v].text); free(tcache[v].tok);
        tcache[v].text = strdup(text); tcache[v].special = special; tcache[v].n = *n; tcache[v].used = now();
        tcache[v].tok = malloc(sizeof(int) * (*n + 1)); memcpy(tcache[v].tok, t, sizeof(int) * *n);
    }
    return t;
}
static void add(int *n, int **t, const char *text, int special) { // template and data in one token list
    int k, *x = tokens(text, special, &k);
    *t = realloc(*t, sizeof(int) * (*n + k + 1));
    memcpy(*t + *n, x, sizeof(int) * k);
    *n += k;
    free(x);
}

// A data: URL's bytes, its base64 as lenient as Splash's: wrapped or not, standard or URL-safe, padded or not. NULL
// with *err set otherwise.
enum { IMAGE_MAX = 32 << 20 };
static unsigned char *data_url(const char *url, size_t *n, const char **err) {
    static const char *const digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const char *p = url && !strncmp(url, "data:", 5) ? strchr(url, ',') : NULL, *b64 = url ? strstr(url, ";base64") : NULL;
    if (!url || strncmp(url, "data:", 5)) { *err = "only data: image URLs are supported"; return NULL; }
    if (!p || !b64 || b64 > p) { *err = "image data URLs must be base64-encoded"; return NULL; }
    signed char value[256];
    memset(value, -1, sizeof value);
    for (int i = 0; i < 64; i++) value[(unsigned char)digits[i]] = (signed char)i;
    value['-'] = 62; value['_'] = 63;
    unsigned char *out = malloc(strlen(p) / 4 * 3 + 4);
    unsigned bits = 0; int digit = 0, pad = 0;
    *n = 0;
    for (p++; *p; p++) {
        if (strchr(" \n\r\t\f\v", *p)) continue;
        if (*p == '=') { pad++; continue; }
        const int v = value[(unsigned char)*p];
        if (v < 0 || pad) { pad = 9; break; }
        bits = bits << 6 | (unsigned)v;
        if (digit++ % 4) out[(*n)++] = (unsigned char)(bits >> (6 - 2 * ((digit - 1) % 4)));
    }
    if (pad > 2 || digit % 4 == 1 || (pad && (digit + pad) % 4)) *err = "image data URL is not valid base64";
    else if (*n > IMAGE_MAX) *err = "image exceeds the size limit";
    else return out;
    free(out);
    return NULL;
}
// An image part ({"image_url": {"url": ...}} or {"image_url": ...}) as the prompt's tokens; the request holds it.
static int image(Slot *x, int *n, int **t, const J *part, const char **err) {
    const char *url = jstr(jget(part, "image_url"), "url");
    size_t bytes;
    if (!chat->image_open) { *err = "image input is not supported: the model reads text only"; return -1; }
    unsigned char *data = data_url(url ? url : jstr(part, "image_url"), &bytes, err);
    if (!data) return -1;
    int *tok = malloc(sizeof(int) * LISA_IMAGE_ROWS), k = lisa_image(data, bytes, tok);
    free(data);
    if (k < 0) { *err = lisa_error(); free(tok); return -1; }
    x->images = realloc(x->images, sizeof *x->images * (size_t)(x->nimages + 1));
    x->images[x->nimages++] = tok;
    add(n, t, chat->image_open, 1);
    *t = realloc(*t, sizeof(int) * (size_t)(*n + k + 1));
    memcpy(*t + *n, tok, sizeof(int) * (size_t)k);
    *n += k;
    add(n, t, chat->image_close, 1);
    return 0;
}
// A message's content, a string or an array of text and image parts in their order; -1 for a part of another type
// (dropping it would answer a question nobody asked).
static int content(Slot *x, int *n, int **t, const J *m, const char **err) {
    J *c = jget(m, "content");
    Buf b = {0};
    int bad = 0;
    if (c && c->t == JSTR) bputs(&b, c->s);
    else if (c && c->t == JARR) for (J *p = c->kid; p && !bad; p = p->next) {
        const char *ty = jstr(p, "type"), *s = jstr(p, "text");
        if (ty && !strcmp(ty, "image_url")) {
            if (b.n) add(n, t, b.p, 0);
            bfree(&b); b = (Buf){0};
            bad = image(x, n, t, p, err);
        } else if (ty && strcmp(ty, "text")) bad = -1, *err = "a content part is neither text nor image_url";
        else if (s) bputs(&b, s);
    }
    if (!bad && b.n) add(n, t, b.p, 0);
    bfree(&b);
    return bad;
}

static void tool_call_xml(Buf *b, const J *call, int first) {
    J *f = jget(call, "function");
    const char *name = jstr(f, "name"), *args = jstr(f, "arguments");
    bprintf(b, "%s%s\n<function=%s>\n", first || !chat->tool_between ? "" : chat->tool_between, chat->tool_open, name ? name : "");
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

// The conversation of x's request as tokens, its images held by x; data (message text) is tokenized without control tokens.
// *head: tokens up to the end of the system prompt and tools (0: none); *gen: tokens before the generation prompt.
int *render_prompt(Slot *x, int *n, int *think, int *prefill, int *head, int *gen, const char **err) {
    const J *req = x->req;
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
    *n = 0; *head = 0;
    add(n, &t, chat->start, 1);
    J *m = msgs->kid;
    const char *role = jstr(m, "role");
    int has_sys = role && (!strcmp(role, "system") || !strcmp(role, "developer"));
    int has_tools = !x->nocalls && tools && tools->t == JARR && tools->kid;
    J *last = msgs->kid;
    while (last->next) last = last->next;
    const char *lr = jstr(last, "role");
    // a trailing assistant message is a prefill: the reply continues it, after a closed (empty) reasoning
    J *cf = jget(req, "continue_final_message"), *ag = jget(req, "add_generation_prompt");
    if (cf && cf->n && ag && ag->n) { *err = "continue_final_message and add_generation_prompt are exclusive"; return NULL; }
    *prefill = lr && !strcmp(lr, "assistant") && !jget(last, "tool_calls") && !(ag && ag->t == JBOOL && ag->n);
    if (*prefill) *think = 0;
    if (has_sys || has_tools || (chat->effort && effort)) {
        add(n, &t, chat->open[LISA_SYSTEM], 1);
        const int opened = *n;
        if (chat->effort && effort) { Buf e = {0}; bprintf(&e, chat->effort, effort); add(n, &t, e.p, 1); bfree(&e); }
        if (has_sys) {
            if (content(x, n, &t, m, err)) { free(t); return NULL; }
            m = m->next;
        }
        if (has_tools) {
            add(n, &t, chat->tools_intro + (*n == opened ? strspn(chat->tools_intro, "\n") : 0), 1);
            Buf s = {0};
            for (J *k = tools->kid; k; k = k->next) {
                const J *f = chat->tools_bare ? jget(k, "function") : NULL;
                if (!f) f = k;
                if (chat->tools_spaced) spaced(&s, f->raw, f->rawn); else bput(&s, f->raw, f->rawn);
                bputs(&s, "\n");
            }
            add(n, &t, s.p, 0);
            bfree(&s);
            add(n, &t, chat->tools_outro, 1);
        }
        add(n, &t, chat->close[LISA_SYSTEM], 1);
        *head = *n;
    }
    for (; m; m = m->next) {
        role = jstr(m, "role");
        if (!role) { *err = "a message has no role"; free(t); return NULL; }
        if (!strcmp(role, "assistant")) {
            add(n, &t, lisa_reply(1), 1);
            if (content(x, n, &t, m, err)) { free(t); return NULL; }
            if (*prefill && m == last) break; // left open: the reply continues it
            J *calls = jget(m, "tool_calls");
            for (J *k = calls && calls->t == JARR ? calls->kid : NULL; k; k = k->next) {
                Buf x = {0}; tool_call_xml(&x, k, k == calls->kid); add(n, &t, x.p, 1); bfree(&x);
            }
            add(n, &t, eog_text, 1);
            add(n, &t, chat->close[LISA_ASSISTANT], 1);
        } else {
            int r = !strcmp(role, "tool") ? LISA_TOOL : !strcmp(role, "user") ? LISA_USER : LISA_SYSTEM;
            add(n, &t, chat->open[r], 1);
            if (content(x, n, &t, m, err)) { free(t); return NULL; }
            add(n, &t, chat->close[r], 1);
        }
    }
    *gen = *n;
    if (!*prefill) add(n, &t, lisa_reply(off), 1);
    return t;
}
