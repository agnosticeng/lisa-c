// lisa serve: a request's messages and tools as the prompt's tokens, by the model's chat template.
#include "serve.h"
#include <stdlib.h>
#include <string.h>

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
static void add(Buf *b, int *n, int **t, const char *text, int special) { // template and data in one token list
    int k, *x = tokens(text, special, &k);
    *t = realloc(*t, sizeof(int) * (*n + k + 1));
    memcpy(*t + *n, x, sizeof(int) * k);
    *n += k;
    free(x);
    (void)b;
}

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
// *head: tokens up to the end of the system prompt and tools (0: none); *gen: tokens before the generation prompt.
int *render_prompt(const J *req, int notools, int *n, int *think, int *prefill, int *head, int *gen, const char **err) {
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
        *head = *n;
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
    *gen = *n;
    if (!*prefill) add(&b, n, &t, lisa_reply(off), 1);
    return t;
}
