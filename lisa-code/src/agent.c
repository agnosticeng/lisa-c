#include "agent.h"
#include "tools.h"
#include "ui.h"
#include <signal.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAXCALLS = AGENT_MAX_TASKS };
enum { DONE, DECODE, TOOLS };

struct Agent {
    int s;                 // lisa session
    int id, flags;         // stable id (the tools' "who"); AGENT_* role flags
    char label[48];        // name in the terminal
    char *first;           // the first user message, kept for AGENT_KEEP
    int sub;               // sub-agent number; 0 is the main agent, which streams its turns to the terminal
    int state;             // DONE, DECODE (generating) or TOOLS (running the calls of the last turn)
    int steps;             // model turns since the last user message
    int view;              // display: 0 reasoning, 1 text, 2 inside a tool call
    size_t shown;          // display: bytes of text already printed
    Buf text;              // the current assistant turn as generated
    Buf answer;            // the final text of the last turn
    char *calls_text;      // the parsed copy of text that calls[] points into
    Call calls[MAXCALLS];
    char *task_answer[MAXCALLS];
    int ncalls, ci, running;
    Job job;               // the running bash command of calls[ci]
};

static const lisa_chat *chat;
static int base = -1, max_steps, no_think, compact_limit, next_id;
static int (*extra_tools)(const Call *, Buf *, Buf *);
void agent_extra_tools(int (*fn)(const Call *, Buf *, Buf *)) { extra_tools = fn; }
AgentStats agent_stats;
static lisa_sampler smp;

#define DIM "\033[2m"
#define BOLD "\033[1m"
#define RESET "\033[0m"
#define RED_ "\033[31m"

// Tokenize text and prefill it into session s. special: 1 for template text, 0 for data (tool output, user text).
static int feed(int s, const char *text, int special) {
    int len = strlen(text), cap = len + 16;
    int *t = malloc(sizeof(int) * cap);
    int n = lisa_tokenize(text, len, special, t, cap);
    if (n > cap) { t = realloc(t, sizeof(int) * n); lisa_tokenize(text, len, special, t, n); }
    if (n >= 64) ui_prefill(n, 0); // a long prefill blocks: say so first
    double t0 = now();
    int r = lisa_append(s, t, n);
    if (n >= 64 && !r) ui_prefill(n, now() - t0);
    free(t);
    if (!r) { agent_stats.prefilled += n; if (lisa_len(s) > agent_stats.longest) agent_stats.longest = lisa_len(s); }
    return r;
}

// Tool schemas, optionally with Python json.dumps spacing (", " and ": " outside strings).
static void schemas(Buf *b, const char *s, int spaced) {
    for (int str = 0; *s; s++) {
        bput(b, s, 1);
        if (str && *s == '\\' && s[1]) { bput(b, ++s, 1); continue; }
        if (*s == '"') str = !str;
        else if (spaced && !str && (*s == ',' || *s == ':')) bputs(b, " ");
    }
}

void agent_init(const char *effort, const char *about, const char *schema, int steps, const lisa_sampler *sampler) {
    chat = lisa_info();
    if (chat->tool_style != LISA_TOOLS_XML) die("the model's tool-call syntax (%d) is not supported", chat->tool_style);
    max_steps = steps;
    smp = *sampler;
    if (chat->efforts && !effort) effort = chat->efforts[0];
    no_think = chat->think_open && effort && !strcmp(effort, "off");
    Buf p = {0};
    bputs(&p, chat->start);
    bputs(&p, chat->open[LISA_SYSTEM]);
    if (chat->effort && effort) bprintf(&p, chat->effort, effort);
    bputs(&p, chat->tools_intro);
    schemas(&p, schema, chat->tools_spaced);
    bputs(&p, chat->tools_outro);
    bputs(&p, chat->close[LISA_SYSTEM]);
    bputs(&p, chat->open[LISA_SYSTEM]);
    bputs(&p, about);
    bputs(&p, chat->close[LISA_SYSTEM]);
    if ((base = lisa_session()) < 0 || feed(base, p.p, 1)) die("system prompt: %s", lisa_error());
    bfree(&p);
}

Agent *agent_new(int sub, int flags, const char *label) {
    int s = lisa_fork(base);
    if (s < 0) return NULL;
    lisa_sample(s, &smp); // before its first prompt, so that the GPU samples that prompt's first pick
    Agent *a = calloc(1, sizeof *a);
    a->s = s;
    a->sub = sub;
    a->id = ++next_id;
    a->flags = flags;
    if (label) snprintf(a->label, sizeof a->label, "%s", label);
    else snprintf(a->label, sizeof a->label, "task %d", sub);
    agent_stats.agents++;
    return a;
}

const char *agent_answer(const Agent *a) { return a->answer.p ? a->answer.p : ""; }
void agent_compact(int limit) { compact_limit = limit; }
int agent_id(const Agent *a) { return a->id; }

// Decode session s alone until the turn ends or max tokens; the text without the reasoning goes to out.
static int generate(int s, Buf *out, int max) {
    int tok[LISA_STEP], n, got = 0;
    char piece[256];
    Buf t = {0};
    while (got < max) {
        if (lisa_decode(1, &s, &smp, tok, &n)) { bfree(&t); return -1; }
        agent_stats.decoded += n;
        int end = 0;
        for (int k = 0; k < n && !end; k++) { if (lisa_eog(tok[k])) end = 1; else bput(&t, piece, lisa_piece(tok[k], piece, sizeof piece)); }
        got += n;
        if (end) break;
    }
    bputs(out, lisa_visible(bstr(&t)));
    bfree(&t);
    return 0;
}

// Summarize the agent's session and move it to a fresh fork of the shared prompt that holds the summary.
static int compact(Agent *a) {
    static const char *ask = "Your context is nearly full, so this conversation will be cleared. Write the summary you "
        "will continue from: every request of the user with its exact rules and constraints (when the user changed "
        "their mind, keep only the latest decision and say it replaces the earlier one), what is done (files, functions, "
        "how it was tested), the current state, and what is left of the current task. Be precise; at most 900 words.";
    Buf h = {0}, sum = {0};
    bputs(&h, chat->open[LISA_USER]); bputs(&h, ask); bputs(&h, chat->close[LISA_USER]);
    bputs(&h, lisa_reply(1));
    int r = feed(a->s, h.p, 1) || generate(a->s, &sum, 2000);
    bfree(&h);
    if (r) { bfree(&sum); return -1; }
    int s2 = lisa_fork(base);
    if (s2 < 0) { bfree(&sum); return -1; }
    lisa_sample(s2, &smp);
    Buf m = {0};
    if (a->first) bprintf(&m, "%s\n\n", a->first);
    bprintf(&m, "The earlier conversation was cleared to free context. Your summary of it:\n\n%s\n\nContinue the work "
            "from there.", bstr(&sum));
    r = feed(s2, chat->open[LISA_USER], 1) || feed(s2, m.p, 0) || feed(s2, chat->close[LISA_USER], 1);
    bfree(&m); bfree(&sum);
    if (r) { lisa_free(s2); return -1; }
    lisa_free(a->s);
    a->s = s2;
    agent_stats.compactions++;
    if (!a->sub) ui_printf(DIM "  [context compacted: %d tokens kept]" RESET, lisa_len(s2));
    return 0;
}
static int full(const Agent *a) { return compact_limit && lisa_len(a->s) > compact_limit; }

void agent_free(Agent *a) { lisa_free(a->s); bfree(&a->text); bfree(&a->answer); free(a->calls_text); free(a->first); free(a); }

static void fail(Agent *a, const char *why) {
    a->state = DONE;
    a->answer.n = 0;
    bprintf(&a->answer, "[stopped: %s]", why);
    if (!a->sub) ui_printf(RESET "%s", a->answer.p);
}

static void open_turn(Agent *a) {
    if (full(a) && compact(a)) { fail(a, lisa_error()); return; }
    a->text.n = 0; a->shown = 0; a->state = DECODE; a->view = !chat->think_open || no_think;
    Buf h = {0};
    bputs(&h, lisa_reply(no_think));
    if (feed(a->s, h.p, 1)) fail(a, lisa_error());
    else ui_turn(a->sub ? a->label : NULL);
    bfree(&h);
}

void agent_user(Agent *a, const char *msg) {
    a->steps = 0;
    if ((a->flags & AGENT_KEEP) && !a->first) a->first = xstrdup(msg);
    if (full(a) && compact(a)) { fail(a, lisa_error()); return; }
    if (feed(a->s, chat->open[LISA_USER], 1) || feed(a->s, msg, 0) || feed(a->s, chat->close[LISA_USER], 1)) fail(a, lisa_error());
    else open_turn(a);
}

// Stream the new part of the main agent's turn: reasoning dimmed, tool-call markup hidden (each call prints a summary
// when it runs). A possible tag at the end is held back until it is complete.
static void show(Agent *a, int final) {
    const char *tags[] = {chat->think_close ? chat->think_close : "\x01", chat->tool_open, chat->tool_close};
    const char *t = bstr(&a->text);
    size_t i = a->shown, n = a->text.n;
    while (i < n) {
        int tag = -1, partial = 0;
        for (int k = 0; k < 3; k++) {
            size_t l = strlen(tags[k]);
            if (t[i] != tags[k][0]) continue;
            if (n - i >= l ? !memcmp(t + i, tags[k], l) : !memcmp(t + i, tags[k], n - i)) {
                if (n - i >= l) tag = k; else partial = 1;
                break;
            }
        }
        if (partial && !final) break;
        if (tag == 0 && a->view == 0) { a->view = 1; i += strlen(tags[0]); continue; }
        if (tag == 1) { a->view = 2; i += strlen(tags[1]); continue; }
        if (tag == 2) { a->view = 1; i += strlen(tags[2]); continue; }
        if (a->view == 0) ui_think(t + i, 1);
        else if (a->view == 1) ui_text(t + i, 1);
        i++;
    }
    a->shown = i;
}

static void note(const Agent *a, const char *s, const Call *c, const char *out) {
    ui_tool(a->sub ? a->label : NULL, c);
    ui_result(a->sub ? a->label : NULL, s, out ? out : "");
}

static void tool_message(Agent *a, const char *result) {
    if (feed(a->s, chat->open[LISA_TOOL], 1) || feed(a->s, result, 0) || feed(a->s, chat->close[LISA_TOOL], 1))
        fail(a, lisa_error());
}

static void call_done(Agent *a, Buf *out, Buf *note_) {
    if (note_->n) note(a, note_->p, &a->calls[a->ci], bstr(out));
    tool_message(a, bstr(out));
    bfree(out); bfree(note_);
    a->ci++;
}

// Run the turn's calls in order until one starts a command (the agent then waits for it) or all are done.
static void advance(Agent *a) {
    while (a->state == TOOLS && a->ci < a->ncalls) {
        Call *c = &a->calls[a->ci];
        Buf out = {0}, nt = {0};
        if (!strcmp(c->name, "task")) {
            if (a->task_answer[a->ci]) { bputs(&out, a->task_answer[a->ci]); free(a->task_answer[a->ci]); a->task_answer[a->ci] = NULL; }
            else bputs(&out, a->sub || (a->flags & AGENT_NOTASK) ? "error: you cannot start tasks" : "error: task needs the parameter prompt");
        } else if (extra_tools && extra_tools(c, &out, &nt)) {
        } else if (tool_start(c, &out, &nt, &a->job, a->id, a->flags & AGENT_RO)) {
            ui_tool(a->sub ? a->label : NULL, c); // a running command shows in the live rows
            a->running = 1;
            return;
        }
        call_done(a, &out, &nt);
    }
    if (a->state == TOOLS) { free(a->calls_text); a->calls_text = NULL; open_turn(a); }
}

// The model ended its turn: run its tool calls, or finish when there are none.
static void end_turn(Agent *a) {
    if (feed(a->s, chat->close[LISA_ASSISTANT], 1)) { fail(a, lisa_error()); return; }
    if (!a->sub) ui_turn_end();
    a->calls_text = xstrdup(bstr(&a->text));
    a->ncalls = lisa_calls((char *)lisa_visible(a->calls_text), a->calls, MAXCALLS);
    if (!a->ncalls) {
        agent_stats.turns++;
        const char *ans = lisa_visible(bstr(&a->text));
        while (*ans == '\n' || *ans == ' ') ans++;
        a->answer.n = 0; bputs(&a->answer, ans);
        a->state = DONE;
        free(a->calls_text); a->calls_text = NULL;
        return;
    }
    agent_stats.turns++; agent_stats.calls += a->ncalls;
    if (++a->steps > max_steps) { fail(a, "step limit reached"); return; }
    a->state = TOOLS;
    a->ci = 0;

    // the main agent's tasks run first, all together
    Agent *kids[MAXCALLS];
    int kc[MAXCALLS], nk = 0;
    for (int i = 0; i < a->ncalls; i++) {
        const char *p = arg(&a->calls[i], "prompt");
        if (strcmp(a->calls[i].name, "task") || a->sub || (a->flags & AGENT_NOTASK) || !p) continue;
        Agent *k = agent_new(nk + 1, AGENT_NOTASK, NULL);
        if (!k) { // no free session: this call fails, the others go on
            Buf e = {0};
            bprintf(&e, "error: no free session for a sub-agent (%s); run fewer tasks at once", lisa_error());
            a->task_answer[i] = e.p;
            note(a, "task refused: no free session", NULL, NULL);
            continue;
        }
        kc[nk] = i; kids[nk++] = k;
        Buf m = {0}, s = {0};
        bprintf(&m, "You are sub-agent %d of a coding agent. Do this task, then answer with a short report of what you "
                "found or changed (the report is all the caller sees). You cannot start tasks.\n\nTask: %s", k->sub, p);
        agent_user(k, m.p);
        const char *nl = strchr(p, '\n');
        bprintf(&s, "task %d: %.*s", k->sub, nl ? (int)(nl - p) : 100, p);
        note(a, s.p, NULL, NULL);
        bfree(&m); bfree(&s);
    }
    if (nk) agent_run(kids, nk);
    for (int i = 0; i < nk; i++) {
        Buf r = {0};
        bprintf(&r, "%s", bstr(&kids[i]->answer));
        a->task_answer[kc[i]] = r.p ? r.p : xstrdup("");
        Buf d = {0};
        bprintf(&d, "task %d done", kids[i]->sub);
        note(a, d.p, NULL, NULL);
        bfree(&d);
        agent_free(kids[i]);
    }
    advance(a);
}

// Esc: stop the agents: kill their commands and close their open turns.
static void interrupt(Agent **v, int n) {
    for (int i = 0; i < n; i++) {
        Agent *a = v[i];
        if (a->state == TOOLS && a->running) {
            killpg(a->job.pid, SIGKILL);
            while (!job_read(&a->job)) {}
            Buf o = {0}, nt = {0};
            job_done(&a->job, &a->calls[a->ci], &o, &nt);
            a->running = 0;
            bfree(&o); bfree(&nt);
        }
        if (a->state == DECODE) { if (!a->sub) ui_turn_end(); feed(a->s, chat->close[LISA_ASSISTANT], 1); }
        if (a->state != DONE) {
            free(a->calls_text); a->calls_text = NULL;
            a->state = DONE;
            a->answer.n = 0; bputs(&a->answer, "[interrupted by the user]");
        }
    }
    ui_printf(RED_ "  ⎿  Interrupted · what should lisa do instead?" RESET);
}

void agent_run(Agent **v, int n) {
    int *sess = malloc(sizeof(int) * n), *idx = malloc(sizeof(int) * n), *nout = malloc(sizeof(int) * n);
    int *out = malloc(sizeof(int) * n * LISA_STEP), *jidx = malloc(sizeof(int) * n);
    struct pollfd *pf = malloc(sizeof *pf * n);
    char piece[256];
    for (;;) {
        int m = 0, nj = 0;
        for (int i = 0; i < n; i++) {
            if (v[i]->state == DECODE) { idx[m] = i; sess[m++] = v[i]->s; }
            else if (v[i]->state == TOOLS && v[i]->running) { pf[nj] = (struct pollfd){v[i]->job.fd, POLLIN, 0}; jidx[nj++] = i; }
        }
        if (!m && !nj) break;
        if (ui_interrupted()) { interrupt(v, n); break; }
        ui_tick(agent_stats.decoded, lisa_len(v[0]->s), lisa_ctx(), m + nj);

        // commands: wait for them only when no agent is decoding
        if (nj) {
            poll(pf, nj, m ? 0 : 100); // ticks keep the spinner moving
            for (int j = 0; j < nj; j++) {
                Agent *a = v[jidx[j]];
                if (!job_read(&a->job)) continue;
                Buf o = {0}, nt = {0};
                job_done(&a->job, &a->calls[a->ci], &o, &nt);
                a->running = 0;
                call_done(a, &o, &nt);
                advance(a);
            }
        }
        if (!m) continue;

        double t0 = now();
        if (lisa_decode(m, sess, &smp, out, nout)) {
            for (int j = 0; j < m; j++) fail(v[idx[j]], lisa_error());
            continue;
        }
        int got = 0;
        for (int j = 0; j < m; j++) got += nout[j];
        ui_decode(got, now() - t0);
        for (int j = 0; j < m; j++) {
            Agent *a = v[idx[j]];
            int ended = 0;
            for (int k = 0; k < nout[j]; k++) {
                int tok = out[j * LISA_STEP + k];
                agent_stats.decoded++;
                if (lisa_eog(tok)) { ended = 1; break; }
                bput(&a->text, piece, lisa_piece(tok, piece, sizeof piece));
            }
            if (!a->sub) show(a, ended);
            if (ended) end_turn(a);
        }
    }
    ui_done();
    free(sess); free(idx); free(nout); free(out); free(jidx); free(pf);
}
