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
enum { THINK_MAX = 12000 }; // reasoning tokens in one turn before it is closed and the model must act
// Context kept free: by default a session is compacted once less than RESERVE is left, room for a turn that reasons at
// length; ROOM always stays, for the request of the summary and the summary.
enum { RESERVE = 16384, SUMMARY_MAX = 3000, ROOM = 4096 };

typedef struct { char *text; int at; } Request; // a user message; where it starts in the session, -1 once compacted

struct Agent {
    int s;                 // lisa session
    int id;                // stable id (the tools' "who")
    char label[48];        // name in the terminal
    int limit;             // session length that starts a compaction (0: compact_limit)
    int turn;              // tokens decoded in this turn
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
    unsigned long long call_sig, result_sig; // the last call (name and arguments) and its result
    int repeats;           // how many times in a row that call returned that same result
    int nudges;            // empty turns answered with a nudge since the last user message
    int refusals;          // repeated calls refused in a row
    int wrapping;          // the step limit was reached: this turn is the final report, its calls do not run
    Buf last;              // the last tool call's summary and the end of its result, carried over a compaction
    long vis;              // byte offset in text where the reasoning ends: after its special close token (-1: not yet)
    Request *req;          // the user's messages, word for word
    int nreq;
    int *steps_at, nsteps_at; // where the session can be cut: each user message's and each turn's first token
    int cuts;              // turns cut in a row because the context was full
    int *marks, nmarks, capmarks; // byte offsets in text of the special tool-call open and close tokens
};

static const lisa_chat *chat;
static int base = -1, max_steps, no_think, compact_limit, next_id;
AgentStats agent_stats;
static lisa_sampler smp;
// The markup tokens of the format: the model writes the same characters as plain text when it quotes them (a test
// fixture, a draft in its reasoning), so only these token ids end the reasoning or open and close a call.
static int think_close_id = -1, tool_open_id = -1, tool_close_id = -1;
static FILE *trace;          // --trace: every turn, message and tool result as raw text
static char *tool_schemas; // the tools' JSON schemas, as given to the prompt: they tell values from parameters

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
static void schemas(Buf *b, const char *s, int spaced, int bare) {
    static const char wrap[] = "{\"type\":\"function\",\"function\":";
    for (int str = 0, start = 1, cut = 0; *s; s++) {
        if (start && (cut = bare && !strncmp(s, wrap, sizeof wrap - 1))) s += sizeof wrap - 1;
        start = *s == '\n';
        if (cut && *s == '}' && (s[1] == '\n' || !s[1])) continue; // the wrapper's end
        bput(b, s, 1);
        if (str && *s == '\\' && s[1]) { bput(b, ++s, 1); continue; }
        if (*s == '"') str = !str;
        else if (spaced && !str && (*s == ',' || *s == ':')) bputs(b, " ");
    }
}

// The id of text when it is a single special token, else -1.
static int one_token(const char *text) {
    int t[4];
    return lisa_tokenize(text, strlen(text), 1, t, 4) == 1 ? t[0] : -1;
}

void agent_init(const char *effort, const char *about, const char *schema, int steps, const lisa_sampler *sampler) {
    chat = lisa_info();
    if (chat->tool_style != LISA_TOOLS_XML) die("the model's tool-call syntax (%d) is not supported", chat->tool_style);
    max_steps = steps;
    smp = *sampler;
    tool_schemas = xstrdup(schema);
    think_close_id = chat->think_close ? one_token(chat->think_close) : -1;
    tool_open_id = one_token(chat->tool_open);
    tool_close_id = one_token(chat->tool_close);
    if (chat->efforts && !effort) effort = chat->efforts[0];
    no_think = chat->think_open && effort && !strcmp(effort, "off");
    Buf p = {0};
    bputs(&p, chat->start);
    bputs(&p, chat->open[LISA_SYSTEM]);
    const int one = !chat->effort; // no effort line starts the prompt: the instructions do, then the tools, in one message
    if (one && ((base = lisa_session()) < 0 || feed(base, p.p, 1) || feed(base, about, 0))) die("system prompt: %s", lisa_error());
    if (one) bfree(&p), p = (Buf){0};
    if (chat->effort && effort) bprintf(&p, chat->effort, effort);
    bputs(&p, chat->tools_intro);
    schemas(&p, schema, chat->tools_spaced, chat->tools_bare);
    bputs(&p, chat->tools_outro);
    bputs(&p, chat->close[LISA_SYSTEM]);
    if (!one) bputs(&p, chat->open[LISA_SYSTEM]);
    // the instructions are data: markup they name stays text
    if (one ? feed(base, p.p, 1) : (base = lisa_session()) < 0 || feed(base, p.p, 1) || feed(base, about, 0) || feed(base, chat->close[LISA_SYSTEM], 1))
        die("system prompt: %s", lisa_error());
    bfree(&p);
}

Agent *agent_new(int sub) {
    int s = lisa_fork(base);
    if (s < 0) return NULL;
    lisa_sample(s, &smp); // before its first prompt, so that the GPU samples that prompt's first pick
    Agent *a = calloc(1, sizeof *a);
    a->s = s;
    a->sub = sub;
    a->id = ++next_id;
    snprintf(a->label, sizeof a->label, "task %d", sub);
    agent_stats.agents++;
    return a;
}

const char *agent_answer(const Agent *a) { return a->answer.p ? a->answer.p : ""; }
void agent_compact(int limit) {
    int ctx = lisa_ctx(), late = ctx - (RESERVE < ctx / 4 ? RESERVE : ctx / 4);
    compact_limit = limit < 0 || limit > late ? late : limit;
}
int agent_trace(const char *path) { return (trace = fopen(path, "a")) ? 0 : -1; }
static void traced(const Agent *a, const char *what, const char *text) {
    if (!trace) return;
    fprintf(trace, "=== %s %s (%d tokens)\n%s\n", a->sub ? a->label : "main", what, lisa_len(a->s), text);
    fflush(trace);
}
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

// ── compaction ──────────────────────────────────────────────────────────────────────────────────
// A session that is nearly full goes on in a fresh one that holds the user's requests word for word, a summary of the
// work, and the last turns as they were, token for token: the model is still in the middle of what it was doing.

static const char *const summary_ask =
    "The context is nearly full: this conversation goes on in a fresh one. It will hold all the user's requests word for "
    "word, your last few turns, and the summary you write now; everything else is lost, the files you read included. Write "
    "what you need to go on without doing anything twice, in these sections:\n"
    "## Task: what you are doing now, and for which request\n"
    "## Done: for each earlier request, the files and functions changed and how it was tested\n"
    "## Decisions: choices and readings of the requests that later work must keep to, with the reason\n"
    "## Facts: what you learned about the project that the next steps need (signatures, formats, exact values, where things are)\n"
    "## Commands: the exact ones that build, run and test\n"
    "## Failed: what you tried that did not work, and why\n"
    "## Next: the steps that are left, in order\n"
    "Be precise: exact names, paths and values. Do not repeat the requests. Leave a section out when it has nothing. At "
    "most 1000 words. If the conversation starts with such a summary, carry over what still matters.";

static void mark_step(Agent *a) {
    if (a->nsteps_at % 64 == 0) a->steps_at = realloc(a->steps_at, sizeof(int) * (size_t)(a->nsteps_at + 64));
    a->steps_at[a->nsteps_at++] = lisa_len(a->s);
}

// The head and the tail of s when it is longer than max bytes, cut between characters.
static void shorten(Buf *b, const char *s, size_t max) {
    size_t n = strlen(s), h = max / 2, t = n - max / 2;
    if (n <= max) { bputs(b, s); return; }
    while (h && (s[h] & 0xC0) == 0x80) h--;
    while (t < n && (s[t] & 0xC0) == 0x80) t++;
    bput(b, s, h);
    bprintf(b, "\n[... %zu bytes left out ...]\n", t - h);
    bputs(b, s + t);
}

// The requests that are not in the turns kept, oldest first. The latest ones are whole; once max bytes are used, the
// older ones are shortened.
static void put_requests(const Agent *a, Buf *b, int from, size_t max) {
    enum { SHORT = 400 };
    size_t *part = calloc((size_t)a->nreq + 1, sizeof *part), used = 0;
    int n = 0;
    for (int i = a->nreq - 1; i >= 0; i--) {
        if (a->req[i].at >= from) continue;
        size_t l = strlen(a->req[i].text), left = used < max ? max - used : 0;
        part[i] = l <= left ? l : !n++ && left > SHORT ? left : SHORT; // the first that does not fit takes what is left
        used += l < part[i] ? l : part[i];
    }
    for (int i = 0; i < a->nreq; i++) {
        if (a->req[i].at >= from) continue;
        bprintf(b, "<request %d>\n", i + 1);
        shorten(b, a->req[i].text, part[i]);
        bputs(b, "\n</request>\n");
    }
    free(part);
}

// Where the turns kept start: the earliest step within keep tokens of the end, or the last step alone when it is larger
// but still fits in most.
static int tail_start(const Agent *a, int len, int keep, int most) {
    int from = len;
    for (int i = a->nsteps_at - 1; i >= 0 && len - a->steps_at[i] <= keep; i--) from = a->steps_at[i];
    if (from == len && a->nsteps_at && len - a->steps_at[a->nsteps_at - 1] <= most) from = a->steps_at[a->nsteps_at - 1];
    return from;
}

// end: the session's length before a turn that was cut, which is not kept (0: keep to the end). working: the model is in
// the middle of a request.
static int compact(Agent *a, int end, int working) {
    int was = lisa_len(a->s), len = 0;
    if (!a->sub) ui_printf(DIM "  [context nearly full (%d tokens): compacting]" RESET, was);
    const int *tok = lisa_tokens(a->s, &len);
    if (end) len = end;
    while (a->nsteps_at && a->steps_at[a->nsteps_at - 1] >= len) a->nsteps_at--;
    int from = tail_start(a, len, compact_limit / 5, compact_limit / 3), n = len - from;
    int *tail = malloc(sizeof(int) * (size_t)(n + 1));
    memcpy(tail, tok + from, sizeof(int) * (size_t)n); // the summary's tokens may move the session's

    Buf h = {0}, sum = {0}, m = {0}, files = {0};
    bputs(&h, chat->open[LISA_USER]); bputs(&h, summary_ask); bputs(&h, chat->close[LISA_USER]);
    bputs(&h, lisa_reply(1));
    if (feed(a->s, h.p, 1) || generate(a->s, &sum, SUMMARY_MAX)) sum.n = 0; // the requests and the last turns still go on
    traced(a, "summary", bstr(&sum));

    bputs(&m, "The earlier part of this conversation was cleared to free context. This is what it held.\n");
    if (a->req[0].at < from)
        bputs(&m, "\nThe user's requests, word for word, oldest first; a later one wins over an earlier one:\n");
    put_requests(a, &m, from, (size_t)compact_limit / 5 * 3);
    if (sum.n) bprintf(&m, "\nYour summary of the work so far:\n%s\n", bstr(&sum));
    tools_touched(a->id, &files);
    if (files.n) bprintf(&m, "\nFiles you changed: %s\n", files.p);
    if (!n && working && a->last.n) bprintf(&m, "\nYour last tool call and the end of its result:\n%s\n", a->last.p);
    bputs(&m, working ? "\nYou are in the middle of the last request. " : "\nAll these requests have been answered. ");
    bputs(&m, n ? "Your last turns follow as they were. " : "");
    bputs(&m, working ? "Go on from there with the next step, without starting over. " : "The user's next message follows. ");
    bputs(&m, "The content of files you read earlier is gone: read what you need again before you rely on it or change it.");

    lisa_free(a->s); // first: every other session may be in use
    if ((a->s = lisa_fork(base)) < 0) die("no session to go on in: %s", lisa_error());
    lisa_sample(a->s, &smp);
    int r = feed(a->s, chat->open[LISA_USER], 1) || feed(a->s, m.p, 0) || feed(a->s, chat->close[LISA_USER], 1);
    int moved = lisa_len(a->s) - from;
    if (!r && n) { r = lisa_append(a->s, tail, n); agent_stats.prefilled += n; }
    int k = 0;
    for (int i = 0; i < a->nsteps_at; i++) if (a->steps_at[i] >= from) a->steps_at[k++] = a->steps_at[i] + moved;
    a->nsteps_at = k;
    for (int i = 0; i < a->nreq; i++) a->req[i].at = a->req[i].at >= from ? a->req[i].at + moved : -1;
    if (trace) {
        char piece[256];
        traced(a, "compacted", m.p);
        Buf t = {0};
        for (int i = 0; i < n; i++) bput(&t, piece, lisa_piece(tail[i], piece, sizeof piece));
        traced(a, "turns kept", bstr(&t));
        bfree(&t);
    }
    free(tail); bfree(&h); bfree(&sum); bfree(&m); bfree(&files);
    if (r) return -1;
    // what the fresh context holds is needed to go on: leave room to work, or the next turns would compact again
    int now_ = lisa_len(a->s), room = now_ + compact_limit / 4, most = lisa_ctx() - 2 * ROOM;
    if (room > most) room = most;
    a->limit = room > compact_limit ? room : compact_limit;
    agent_stats.compactions++;
    if (!a->sub) ui_printf(DIM "  [context compacted: %d tokens to %d, the last %d as they were]" RESET, was, now_, n);
    return 0;
}
static int full(const Agent *a, int more) {
    int l = a->limit ? a->limit : compact_limit;
    return compact_limit && (lisa_len(a->s) > l || lisa_len(a->s) + more > lisa_ctx() - ROOM);
}

void agent_free(Agent *a) {
    for (int i = 0; i < a->nreq; i++) free(a->req[i].text);
    free(a->req); free(a->steps_at);
    lisa_free(a->s); free(a->marks); bfree(&a->last); bfree(&a->text); bfree(&a->answer); free(a->calls_text); free(a);
}

static void fail(Agent *a, const char *why) {
    a->state = DONE;
    a->answer.n = 0;
    bprintf(&a->answer, "[stopped: %s]", why);
    if (!a->sub) ui_printf(RESET "%s", a->answer.p);
}

static void open_turn(Agent *a) {
    if (full(a, 0) && compact(a, 0, 1)) { fail(a, lisa_error()); return; }
    mark_step(a);
    a->text.n = 0; a->shown = 0; a->state = DECODE; a->turn = 0; a->view = !chat->think_open || no_think;
    a->vis = no_think || !chat->think_open ? 0 : -1; a->nmarks = 0;
    Buf h = {0};
    bputs(&h, lisa_reply(no_think));
    if (feed(a->s, h.p, 1)) fail(a, lisa_error());
    else ui_turn(a->sub ? a->label : NULL);
    bfree(&h);
}

void agent_user(Agent *a, const char *msg) {
    a->steps = 0; a->nudges = 0; a->wrapping = 0; a->cuts = 0;
    if (a->nreq && full(a, (int)strlen(msg) / 3) && compact(a, 0, 0)) { fail(a, lisa_error()); return; }
    a->req = realloc(a->req, sizeof *a->req * (size_t)(a->nreq + 1));
    a->req[a->nreq++] = (Request){xstrdup(msg), lisa_len(a->s)};
    mark_step(a);
    traced(a, "user", msg);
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

// A result goes into the session even when it is nearly full: the turn's other calls wait behind it, and the compaction
// comes after the last one.
static void tool_message(Agent *a, const char *result) {
    Buf b = {0};
    int len = (int)strlen(result), room = lisa_ctx() - lisa_len(a->s) - ROOM - 64 * (a->ncalls - a->ci);
    if (compact_limit && len > room) { // a token is at least a byte: most results need no count
        int n = lisa_tokenize(result, len, 0, NULL, 0);
        if (n > room) {
            if (room > 256) shorten(&b, result, (size_t)((double)len * (room - 64) / n * 0.8));
            bputs(&b, "\n[cut: the context is nearly full. It is compacted after these calls; run this one again then if you need the rest]");
            result = b.p;
        }
    }
    traced(a, "tool result", result);
    if (feed(a->s, chat->open[LISA_TOOL], 1) || feed(a->s, result, 0) || feed(a->s, chat->close[LISA_TOOL], 1))
        fail(a, lisa_error());
    bfree(&b);
}

// FNV-1a over a call's name and arguments, or over a result.
static unsigned long long fnv(unsigned long long h, const char *s) {
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
    return (h ^ 0xff) * 1099511628211ULL;
}
static unsigned long long call_sig(const Call *c) {
    unsigned long long h = fnv(14695981039346656037ULL, c->name);
    for (int i = 0; i < c->n; i++) h = fnv(fnv(h, c->key[i]), c->val[i]);
    return h;
}
enum { REPEAT_WARN = 2, REPEAT_REFUSE = 4 }; // identical call and result, counted after the first
enum { REFUSALS_MAX = 3 };                  // refused repeats in a row before the agent must report

// The same call with the same result again: a model in a loop. Say so, and past REPEAT_REFUSE stop running the call.
static int repeated(const Agent *a, const Call *c) { return a->repeats >= REPEAT_REFUSE && call_sig(c) == a->call_sig; }

static void call_done(Agent *a, Buf *out, Buf *note_) {
    unsigned long long cs = call_sig(&a->calls[a->ci]), rs = fnv(14695981039346656037ULL, bstr(out));
    if (cs == a->call_sig && rs == a->result_sig) a->repeats++;
    else if (cs != a->call_sig) a->repeats = 0;
    a->call_sig = cs; a->result_sig = rs;
    if (a->repeats >= REPEAT_WARN && a->repeats < REPEAT_REFUSE)
        bprintf(out, "\n\n[note: you made this exact call %d times in a row and got the same result each time. Running it "
                "again will not change it: change your approach, or stop and report what you found.]", a->repeats + 1);
    if (note_->n) note(a, note_->p, &a->calls[a->ci], bstr(out));
    a->last.n = 0;
    bprintf(&a->last, "%s\n", note_->n ? note_->p : a->calls[a->ci].name);
    bputs(&a->last, out->n > 3000 ? bstr(out) + out->n - 3000 : bstr(out));
    tool_message(a, bstr(out));
    bfree(out); bfree(note_);
    a->ci++;
}

// Run the turn's calls in order until one starts a command (the agent then waits for it) or all are done.
static void advance(Agent *a) {
    while (a->state == TOOLS && a->ci < a->ncalls) {
        Call *c = &a->calls[a->ci];
        Buf out = {0}, nt = {0};
        int rep = repeated(a, c);
        if (!rep) a->refusals = 0;
        if (rep) {
            bprintf(&out, "error: not run: you made this exact call %d times in a row and it returned the same result "
                    "each time. Do something different, or stop and report what you found and what is blocking you.",
                    a->repeats + 1);
            bputs(&nt, "call refused: repeated");
            agent_stats.repeats++;
            a->refusals++;
        } else if (!strcmp(c->name, "task")) {
            if (a->task_answer[a->ci]) { bputs(&out, a->task_answer[a->ci]); free(a->task_answer[a->ci]); a->task_answer[a->ci] = NULL; }
            else bputs(&out, a->sub ? "error: you cannot start tasks" : "error: task needs the parameter prompt");
        } else if (tool_start(c, &out, &nt, &a->job, a->id)) {
            ui_tool(a->sub ? a->label : NULL, c); // a running command shows in the live rows
            a->running = 1;
            return;
        }
        call_done(a, &out, &nt);
    }
    if (a->state == TOOLS) { free(a->calls_text); a->calls_text = NULL; open_turn(a); }
}

// The text after the reasoning: from the special close token when the ids are known, else from the first close text.
static const char *visible(const Agent *a, const char *t) {
    if (think_close_id < 0 || !chat->think_open) return lisa_visible(t);
    return a->vis >= 0 ? t + a->vis : t + strlen(t); // never closed: all reasoning, no calls
}

// In a copy of the turn, hide the tool-call open and close tags the model wrote as plain text, so they stay inside
// the values; restore() puts them back once the calls are parsed.
static void defuse(const Agent *a, char *t) {
    if (tool_open_id < 0 || tool_close_id < 0) return;
    const char *tags[2] = {chat->tool_open, chat->tool_close};
    for (int k = 0; k < 2; k++)
        for (char *q = t; (q = strstr(q, tags[k])); q++) {
            int real = 0;
            for (int i = 0; i < a->nmarks && !real; i++) real = a->marks[i] == (int)(q - t);
            if (!real) *q = '\x01';
        }
}
static void restore(char *t, size_t n) { for (size_t i = 0; i < n; i++) if (t[i] == '\x01') t[i] = '<'; }

// A message from lisa-code itself (not the user), then a new turn.
static void nudge(Agent *a, const char *shown, const char *msg) {
    traced(a, "lisa-code", msg);
    if (!a->sub) ui_printf(DIM "  [%s]" RESET, shown);
    mark_step(a);
    if (feed(a->s, chat->open[LISA_USER], 1) || feed(a->s, msg, 0) || feed(a->s, chat->close[LISA_USER], 1)) fail(a, lisa_error());
    else open_turn(a);
}

// The model ended its turn: run its tool calls, or finish when there are none.
static void end_turn(Agent *a) {
    traced(a, "assistant", bstr(&a->text));
    if (feed(a->s, chat->close[LISA_ASSISTANT], 1)) { fail(a, lisa_error()); return; }
    if (!a->sub) ui_turn_end();
    a->calls_text = xstrdup(bstr(&a->text));
    defuse(a, a->calls_text);
    a->ncalls = lisa_calls_for((char *)visible(a, a->calls_text), a->calls, MAXCALLS, tool_schemas);
    restore(a->calls_text, a->text.n);
    if (a->wrapping) a->ncalls = 0; // the final report: whatever it calls does not run
    if (!a->ncalls) {
        agent_stats.turns++;
        const char *ans = visible(a, bstr(&a->text));
        while (*ans == '\n' || *ans == ' ' || *ans == '\t') ans++;
        free(a->calls_text); a->calls_text = NULL;
        // A turn that closes its reasoning and stops, with no reply and no call: the model meant to go on.
        if (!*ans && !a->wrapping && a->nudges < 2) {
            a->nudges++;
            nudge(a, "no reply: asked the model to go on or report", "You ended your turn without a tool call or a reply. If the work is not finished, continue it now "
                     "with a tool call. If it is finished, write your final report: what you changed, how you checked it, "
                     "and what is left.");
            return;
        }
        a->answer.n = 0; bputs(&a->answer, *ans ? ans : "[the model ended without a reply]");
        a->state = DONE;
        return;
    }
    agent_stats.turns++; agent_stats.calls += a->ncalls;
    int stuck = a->refusals >= REFUSALS_MAX;
    if (++a->steps > max_steps || stuck) {
        // No more tool calls: one last turn for the report, so the user learns what was done and what is left.
        a->wrapping = 1;
        free(a->calls_text); a->calls_text = NULL;
        if (stuck)
            nudge(a, "stuck repeating a call: asked for the final report", "You kept repeating a call that was refused "
                  "because it returns the same result every time, so your tool calls now stop. Write your final report "
                  "now, without tool calls: what you changed (files), what you checked and how, what is not done, and "
                  "what blocks it.");
        else
            nudge(a, "step limit reached: asked for the final report", "Step limit reached: your tool calls in that turn "
                  "were not run, and no more will run. Write your final report now, without tool calls: what you changed "
                  "(files), what you checked and how, what is not done, and what blocks it.");
        return;
    }
    a->state = TOOLS;
    a->ci = 0;

    // the main agent's tasks run first, all together
    Agent *kids[MAXCALLS];
    int kc[MAXCALLS], nk = 0;
    for (int i = 0; i < a->ncalls; i++) {
        const char *p = arg(&a->calls[i], "prompt");
        if (strcmp(a->calls[i].name, "task") || a->sub || !p) continue;
        Agent *k = agent_new(nk + 1);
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

// A turn that reasons without end never acts: close its reasoning, as the model would, and let it go on from there.
static void close_thinking(Agent *a) {
    static const char *say = "\n\nI have reasoned enough. I act on what I know now.\n";
    if (feed(a->s, say, 0) || feed(a->s, chat->think_close, 1) || feed(a->s, "\n\n", 0)) { fail(a, lisa_error()); return; }
    bputs(&a->text, say); bputs(&a->text, chat->think_close);
    a->vis = (long)a->text.n;
    bputs(&a->text, "\n\n");
}

// The context is full in the middle of a turn: the turn is dropped, and the model goes on in a fresh context.
static void cut_turn(Agent *a) {
    traced(a, "assistant (cut)", bstr(&a->text));
    if (!a->sub) ui_turn_end();
    int start = a->steps_at[a->nsteps_at - 1];
    if (++a->cuts > 2) { fail(a, "the context was full three times in a row"); return; }
    if (feed(a->s, chat->close[LISA_ASSISTANT], 1) || compact(a, start, 1)) { fail(a, lisa_error()); return; }
    nudge(a, "turn cut: the context was full", "Your last turn was cut because the context was full, and none of its calls "
          "ran. Go on with the work in smaller steps: write a long file in several parts, and read only what you need.");
}

// Esc: stop the agents: kill their commands and close their open turns.
static void stop(Agent **v, int n) {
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
        if (ui_interrupted()) {
            stop(v, n);
            ui_printf(RED_ "  ⎿  Interrupted · what should lisa do instead?" RESET);
            break;
        }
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
                if (tok == tool_open_id || tok == tool_close_id) {
                    if (a->nmarks == a->capmarks) a->marks = realloc(a->marks, sizeof(int) * (a->capmarks = a->capmarks ? 2 * a->capmarks : 16));
                    a->marks[a->nmarks++] = (int)a->text.n;
                }
                bput(&a->text, piece, lisa_piece(tok, piece, sizeof piece));
                if (tok == think_close_id && a->vis < 0) a->vis = (long)a->text.n;
            }
            a->turn += nout[j];
            if (!ended && a->vis < 0 && a->turn > THINK_MAX && think_close_id >= 0) close_thinking(a);
            if (!a->sub) show(a, ended);
            if (ended) { a->cuts = 0; end_turn(a); }
            else if (compact_limit && lisa_len(a->s) > lisa_ctx() - ROOM) cut_turn(a);
        }
    }
    ui_done();
    free(sess); free(idx); free(nout); free(out); free(jidx); free(pf);
}
