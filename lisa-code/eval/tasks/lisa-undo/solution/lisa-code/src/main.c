// lisa-code: a coding agent in the terminal, on a local model run in-process by the lisa-core engine.
// It works in place, in the current directory; commands run sandboxed to the project.
#include "agent.h"
#include "flow.h"
#include "store.h"
#include "ui.h"
#include "tools.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *usage =
    "usage: lisa code [-p prompt] [-m model] [--effort level] [--temp t] [--ctx tokens] [--sessions n]\n"
    "                 [--steps n] [--context classic|smart] [--verify] [--retries n] [--compact pct] [--loop-tokens n]\n"
    "                 [--stats file] [--trace file] [--allow dir]... [--no-sandbox]\n"
    "  -p        run one task and exit (default: interactive)\n"
    "  -m        model: GGUF path or org/name:QUANT (stub build: a script of scripted replies)\n"
    "  --effort  reasoning effort, one the model offers (Qwen 4: off, low, high, xhigh; default: the model's)\n"
    "  --temp    sampling temperature (default: the model's recommended sampling)\n"
    "  --ctx     tokens per session (default 65536; every session reserves its whole context in memory)\n"
    "  --sessions engine sessions (default 18: system prompt, agent, 16 sub-agents)\n"
    "  --context classic: one growing session (default); smart: compiled contexts per loop, a memory store, verified tasks\n"
    "  --verify  classic: a verifier loop checks each request's change; its rejection goes back to the agent\n"
    "  --retries verifier rejections a task or request may get before its work is kept unverified (default 2)\n"
    "  --loop-tokens smart: a loop past this many tokens is summarized and goes on in a fresh one (default 16000)\n"
    "  --compact summarize a session past this %% of its context and go on in a fresh one (default 75, 0: off)\n"
    "  --stats   append the run's counters to this file as one JSON line\n"
    "  --trace   append every turn, message and tool result to this file as raw text\n"
    "  --allow   extra directory commands may write to (caches, for example)\n";

#ifndef MAIN
#define MAIN main
#endif
static const char *help =
    "/help     this help\n"
    "/clear    start a new conversation (classic mode)\n"
    "/undo     put the files of the last request back to their state before it (classic mode)\n"
    "/stats    tokens, turns and time so far\n"
    "/exit     quit (Ctrl-D, or Ctrl-C twice)\n"
    "Esc interrupts the agent. End a line with \\ (or press Alt-Enter) to write several lines; pastes keep their lines.";

static const char *const commands[] = {
    "/help\tShow the commands and keyboard shortcuts", "/clear\tStart a new conversation (classic mode)",
    "/undo\tPut the last request's files back to their state before it (classic mode)",
    "/stats\tTokens, turns and time so far", "/exit\tQuit (ctrl+d, or ctrl+c twice)", NULL};

static void print_stats(int requests, double wall) {
    AgentStats *s = &agent_stats;
    fprintf(stderr, "lisa-code: %d request%s, %.0f s, %ld turns, %ld tool calls, %ld tokens prefilled, %ld decoded, "
            "longest session %d tokens, %ld compaction%s, %ld repeated call%s refused\n", requests, requests == 1 ? "" : "s",
            wall, s->turns, s->calls, s->prefilled, s->decoded, s->longest, s->compactions, s->compactions == 1 ? "" : "s",
            s->repeats, s->repeats == 1 ? "" : "s");
}

int MAIN(int argc, char **argv) {
    const char *prompt = NULL, *effort = NULL, *allow[32] = {0}, *stats = NULL, *trace = NULL;
    lisa_config cfg = {0};
    int sandbox = 1, steps = 200, na = 0, compact = 75, requests = 0, smart = 0, verify = 0, retries = 2, loop_tokens = 16000;
    float temp = -1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-p") && v) prompt = argv[++i];
        else if (!strcmp(a, "-m") && v) cfg.model = argv[++i];
        else if (!strcmp(a, "--effort") && v) effort = argv[++i];
        else if (!strcmp(a, "--temp") && v) temp = atof(argv[++i]);
        else if (!strcmp(a, "--ctx") && v) cfg.ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--sessions") && v) cfg.sessions = atoi(argv[++i]);
        else if (!strcmp(a, "--steps") && v) steps = atoi(argv[++i]);
        else if (!strcmp(a, "--allow") && v && na < 31) allow[na++] = argv[++i];
        else if (!strcmp(a, "--compact") && v) compact = atoi(argv[++i]);
        else if (!strcmp(a, "--context") && v && (!strcmp(v, "smart") || !strcmp(v, "classic"))) smart = !strcmp(argv[++i], "smart");
        else if (!strcmp(a, "--verify")) verify = 1;
        else if (!strcmp(a, "--retries") && v) retries = atoi(argv[++i]);
        else if (!strcmp(a, "--loop-tokens") && v) loop_tokens = atoi(argv[++i]);
        else if (!strcmp(a, "--stats") && v) stats = argv[++i];
        else if (!strcmp(a, "--trace") && v) trace = argv[++i];
        else if (!strcmp(a, "--no-sandbox")) sandbox = 0;
        else { fputs(usage, stderr); return 2; }
    }

    setvbuf(stdout, NULL, _IOLBF, 0); // keep the terminal and stderr messages in order when piped
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!cfg.sessions) cfg.sessions = 2 + AGENT_MAX_TASKS; // system prompt, main agent, sub-agents
    if (!cfg.ctx) cfg.ctx = 65536;
    ui_init();
    if (ui_tty()) printf("\033[2m  loading the model…\033[0m\r"), fflush(stdout);
    if (lisa_load(&cfg)) die("cannot load the model: %s", lisa_error());
    const lisa_chat *chat = lisa_info();
    if (effort) {
        int ok = 0;
        for (const char *const *e = chat->efforts; e && *e; e++) ok |= !strcmp(*e, effort);
        if (!ok) die("%s takes no reasoning effort %s", chat->name, effort);
    }
    lisa_sampler smp = chat->sampler;
    if (temp >= 0) smp.temperature = temp;

    // Workspace: the current directory; the sandbox lets commands write inside the repository (or this directory).
    char cwd[PATH_MAX], root[PATH_MAX], wd[PATH_MAX];
    if (!getcwd(cwd, sizeof cwd)) die("getcwd failed");
    char *top = git_in(cwd, "rev-parse --show-toplevel");
    char *common = git_in(cwd, "rev-parse --path-format=absolute --git-common-dir");
    snprintf(root, sizeof root, "%s", top ? top : cwd);
    snprintf(wd, sizeof wd, "%s", cwd);
    tools_init(root, wd, top ? common : NULL, allow, sandbox);

    Buf about = {0};
    bprintf(&about, "You are lisa-code, a coding agent running in a terminal on the user's machine. You work in the "
            "directory %s. Work autonomously: nobody approves your actions, so investigate with the tools, make the "
            "changes, run the build and tests, and fix what fails. You can only write inside the project. Prefer "
            "small, focused edits. When the work is done, answer with a short summary of what you changed and "
            "anything left to do.\n\nNever type the markup of this chat format as literal text, in your reasoning or in "
            "a tool argument: %s%s%s, %s, %s, <function=...> and <parameter=...>. Typing one ends your reasoning or your "
            "call right there. To write a file that holds such markup (a scripted reply, a test fixture), copy it from a "
            "file that has it with a command (sed, cat), or produce it with printf and octal escapes (\\074 for <, \\076 "
            "for >).", wd, chat->think_open ? chat->think_open : "", chat->think_open ? ", " : "",
            chat->think_close ? chat->think_close : "", chat->tool_open, chat->tool_close);
    Buf schema = {0};
    bputs(&schema, tools_schema);
    if (smart) {
        if (!top) die("smart mode needs a git repository");
        if (store_open(common, root)) die("cannot open the memory store in %s/lisa", common);
        tools_on_clip(store_scratch);
        agent_extra_tools(store_tool);
        bputs(&schema, store_schema);
        bprintf(&about, "\n\nYou run as one of several loops (intent, planner, builder, verifier); each message gives you "
                "your role, what the project memory knows, and the task. Commits are made for you after verification.\n\n%s",
                flow_practices);
        char *pr = NULL, path[PATH_MAX * 2];
        snprintf(path, sizeof path, "%s/.lisa/practices.md", top);
        if ((pr = slurp(path, NULL))) { bprintf(&about, "\nThis repository's practices:\n%s", pr); free(pr); }
        flow_init(root, retries, !prompt);
    }
    agent_init(effort, about.p, schema.p, steps, &smp);
    if (trace && agent_trace(trace)) die("cannot open %s", trace);
    int limit = compact * lisa_ctx() / 100;
    agent_compact(smart && loop_tokens && (loop_tokens < limit || !limit) ? loop_tokens : limit);
    bfree(&about); bfree(&schema);

    {
        char r1[256], r2[PATH_MAX + 64], r3[160];
        const char *home = getenv("HOME");
        size_t hl = home ? strlen(home) : 0;
        snprintf(r1, sizeof r1, "%s · %s context · %dk tokens per session", chat->name, smart ? "smart" : "classic",
                 lisa_ctx() / 1000);
        snprintf(r2, sizeof r2, "%s%s", hl && !strncmp(wd, home, hl) ? "~" : "", wd + (hl && !strncmp(wd, home, hl) ? hl : 0));
        { char *b = top ? git_in(top, "rev-parse --abbrev-ref HEAD") : NULL;
          snprintf(r3, sizeof r3, "%s%s%s", b ? "branch " : "no git repository", b ? b : "",
                   !sandbox ? "" : tools_nested() ? " · inside an outer sandbox" : " · sandboxed");
          free(b); }
        const char *rows[] = {r1, r2, r3, NULL};
        ui_setup(&(UiSetup){.model = chat->name, .mode = smart ? "smart" : "classic", .cwd = r2, .where = r3, .wd = wd,
                            .ctx = lisa_ctx(), .commands = commands});
        ui_banner("lisa code", rows);
    }
    Agent *a = agent_new(0, 0, NULL);
    if (!a) die("no session for the agent: %s", lisa_error());
    Buf first = {0};
    char *line = NULL;
    for (;;) {
        const char *msg = prompt;
        if (!prompt) {
            free(line);
            if (!(line = ui_read()) || !strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
            if (!*line) continue;
            if (!strcmp(line, "/help")) { if (ui_tty()) ui_help(); else ui_printf("%s", help); continue; }
            if (!strcmp(line, "/stats")) {
                struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
                double wall = (double)(t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
                AgentStats *st = &agent_stats;
                if (!ui_tty()) print_stats(requests, wall);
                else ui_printf("  \033[38;5;241m⎿\033[0m  %d request%s · %.0f s · %ld turns · %ld tool calls\n"
                               "     \033[38;5;246m%.1fk tokens prefilled · %.1fk decoded · longest session %.1fk · %ld "
                               "compaction%s\033[0m", requests, requests == 1 ? "" : "s", wall, st->turns, st->calls,
                               st->prefilled / 1000.0, st->decoded / 1000.0, st->longest / 1000.0, st->compactions,
                               st->compactions == 1 ? "" : "s");
                continue;
            }
            if (!strcmp(line, "/undo")) {
                if (smart) { ui_printf("  \033[38;5;241m⎿\033[0m  \033[38;5;246m/undo is classic mode only\033[0m"); continue; }
                Buf files = {0};
                if (!tools_undoable(&files)) { bfree(&files); ui_printf("  \033[38;5;241m⎿\033[0m  \033[38;5;246mnothing to undo\033[0m"); continue; }
                int n = tools_undo();
                if (n < 0) { bfree(&files); ui_printf("  \033[38;5;241m⎿\033[0m  \033[31mundo failed: a file could not be written\033[0m"); continue; }
                ui_printf(ui_tty() ? "  \033[38;5;241m⎿\033[0m  \033[38;5;246mundid the last request: %s restored\033[0m"
                                   : "\033[2m  (undid the last request: %s restored)\033[0m", files.p);
                bfree(&files);
                continue;
            }
            if (!strcmp(line, "/clear")) {
                agent_free(a);
                if (!(a = agent_new(0, 0, NULL))) die("%s", lisa_error());
                ui_printf(ui_tty() ? "  \033[38;5;241m⎿\033[0m  \033[38;5;246mnew conversation · context cleared\033[0m"
                                   : "\033[2m  (new conversation)\033[0m");
                continue;
            }
            if (line[0] == '/') { ui_printf("unknown command %s; /help lists them", line); continue; }
            msg = line;
        }
        if (!first.n) { const char *nl = strchr(msg, '\n'); bput(&first, msg, nl ? (size_t)(nl - msg) : strlen(msg)); }
        requests++;
        if (smart) { flow_request(msg); if (prompt) break; continue; }
        tools_record(1); // /undo: keep the files' content before this request's changes
        agent_user(a, msg);
        agent_run(&a, 1);
        for (int r = 0; verify && r <= retries; r++) {
            Buf why = {0};
            if (flow_check(msg, agent_answer(a), &why)) { bfree(&why); break; }
            if (r == retries) { bfree(&why); break; }
            Buf m = {0};
            bprintf(&m, "A reviewer checked your change and rejected it: %s\nFix it.", why.p);
            agent_user(a, m.p);
            agent_run(&a, 1);
            bfree(&m); bfree(&why);
        }
        tools_record(0);
        if (prompt) break;
    }

    ui_end(); // back to the shell's screen: what follows stays there
    agent_free(a);
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double wall = (double)(t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    AgentStats *s = &agent_stats;
    print_stats(requests, wall);
    FILE *f = stats ? fopen(stats, "a") : NULL;
    if (f) {
        fprintf(f, "{\"requests\":%d,\"wall_s\":%.1f,\"turns\":%ld,\"calls\":%ld,\"agents\":%ld,\"prefilled\":%ld,"
                "\"decoded\":%ld,\"longest\":%d,\"compactions\":%ld,\"repeats\":%ld,\"ctx\":%d}\n", requests, wall, s->turns,
                s->calls, s->agents, s->prefilled, s->decoded, s->longest, s->compactions, s->repeats, lisa_ctx());
        fclose(f);
    }
    return 0;
}
