// The smart mode's flow: intent loop, validation, planner loop, then waves of builder and verifier loops. Loops share
// state only through the store and git; every loop starts from the forked prefix plus a compiled body.
#include "flow.h"
#include "agent.h"
#include "store.h"
#include "ui.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DIM "\033[2m"
#define BOLD "\033[1m"
#define GREEN "\033[32m"
#define RED "\033[31m"
#define RESET "\033[0m"
#define ACCENT "\033[38;5;173m"

const char *flow_practices =
    "Practices, in order of what breaking them costs:\n"
    "1. Never expose, log or commit secrets, and never weaken a security check.\n"
    "2. Never delete data or files you did not create, unless the task says so.\n"
    "3. The user's rules and decisions (the facts in force) hold for every change until the user changes them.\n"
    "4. Change only what the task needs; follow the project's existing conventions.\n"
    "5. Prove each change: run the build and the tests, and add tests for new behavior.\n"
    "6. Say what you could not verify; never claim a check you did not run.\n";

static char root[PATH_MAX];
static int retries = 2, interactive;
// Per request: what the intent loop learned about the project (later loops do not look again), and the one task it
// proposed for a small change (the planner is then skipped).
static Buf found;
static char *one_task, *one_files;

void flow_init(const char *r, int n, int inter) { snprintf(root, sizeof root, "%s", r); retries = n; interactive = inter; }

// ── loops ───────────────────────────────────────────────────────────────────────────────────────

// Run n loops together; each answer (the visible text of its final turn) is malloc'd into ans.
// seen: per loop, the files whose content its body holds (they count as read), or NULL.
static void loops(int n, const char **label, const int *flags, const char **body, char **ans, int *who, char **seen) {
    Agent *a[16];
    for (int i = 0; i < n; i++) {
        a[i] = agent_new(i + 1, flags[i] | AGENT_NOTASK | AGENT_KEEP, label[i]);
        if (!a[i]) { ans[i] = xstrdup("[stopped: no free session]"); continue; }
        if (who) { who[i] = agent_id(a[i]); tools_touched(who[i], NULL, 1); }
        if (seen && seen[i]) tools_seen(agent_id(a[i]), seen[i]);
        agent_user(a[i], body[i]);
    }
    Agent *run[16];
    int k = 0;
    for (int i = 0; i < n; i++) if (a[i]) run[k++] = a[i];
    if (k) agent_run(run, k);
    for (int i = 0; i < n; i++) if (a[i]) { ans[i] = xstrdup(agent_answer(a[i])); agent_free(a[i]); }
}
static char *loop1(const char *label, int flags, const char *body, int *who) {
    char *ans;
    loops(1, &label, &flags, &body, &ans, who, NULL);
    return ans;
}

// The value of each "KEY: value" line, in order: fn(value, ctx). Keys match case-insensitively at the line start.
static int lines(const char *text, const char *key, void (*fn)(const char *v, void *ctx), void *ctx) {
    size_t kl = strlen(key);
    int n = 0;
    for (const char *l = text; l && *l; ) {
        const char *e = strchr(l, '\n'), *p = l;
        size_t len = e ? (size_t)(e - l) : strlen(l);
        while (*p == ' ' || *p == '-' || *p == '*') p++;
        if (!strncasecmp(p, key, kl) && p[kl] == ':') {
            const char *v = p + kl + 1;
            while (*v == ' ') v++;
            char *s = strndup(v, len - (v - l));
            while (*s && (s[strlen(s) - 1] == ' ' || s[strlen(s) - 1] == '\r' || s[strlen(s) - 1] == '*')) s[strlen(s) - 1] = 0;
            if (fn) fn(s, ctx);
            free(s);
            n++;
        }
        l = e ? e + 1 : NULL;
    }
    return n;
}
static void take_first(const char *v, void *ctx) { char **o = ctx; if (!*o) *o = xstrdup(v); }
static char *field(const char *text, const char *key) { char *o = NULL; lines(text, key, take_first, &o); return o; }

static void git_run(const char *args) { free(git_in(root, args)); }

// ── context pieces ──────────────────────────────────────────────────────────────────────────────

static void ctx_memory(Buf *b) {
    Buf f = {0};
    store_facts(&f, -1, NULL);
    bprintf(b, "Facts in force (the user's rules and decisions, and conventions):\n%s\n", f.n ? f.p : "(none)\n");
    bfree(&f);
    sqlite3_stmt *st = sq("select id, name, summary from feature_now where status = 'active' order by id", NULL);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(b, "%s#%s %s: %s\n", n++ ? "" : "Features:\n", col(st, 0), col(st, 1), col(st, 2));
    sqlite3_finalize(st);
    st = sq("select id, title, status from intent_now order by id desc limit 8", NULL);
    n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(b, "%s#%s %s (%s)\n", n++ ? "" : "Recent intents:\n", col(st, 0), col(st, 1), col(st, 2));
    sqlite3_finalize(st);
}

static void ctx_found(Buf *b) {
    if (found.n) bprintf(b, "\nWhat was already found in the project (do not check it again):\n%s", found.p);
}

static void ctx_intent(Buf *b, long id) {
    sqlite3_stmt *st = sq("select title, goal, constraints from intent_now where id = ?", "i", id);
    if (sqlite3_step(st) == SQLITE_ROW) {
        bprintf(b, "Intent #%ld: %s\nGoal: %s\n", id, col(st, 0), col(st, 1));
        if (*col(st, 2)) bprintf(b, "Constraints:\n%s", col(st, 2));
    }
    sqlite3_finalize(st);
    st = sq("select n, text, check_cmd from criterion_now where intent = ? order by n", "i", id);
    bputs(b, "Acceptance criteria:\n");
    while (sqlite3_step(st) == SQLITE_ROW)
        bprintf(b, "  %s. %s%s%s\n", col(st, 0), col(st, 1), *col(st, 2) ? "  (check: " : "", *col(st, 2) ? col(st, 2) : "");
    sqlite3_finalize(st);
}

// The current content of the files (numbered), within a byte budget; the rest as symbol outlines.
static void ctx_files(Buf *b, const char *files, size_t budget) {
    char *list = xstrdup(files ? files : "");
    for (char *sv, *f = strtok_r(list, ", ", &sv); f; f = strtok_r(NULL, ", ", &sv)) {
        char full[PATH_MAX * 2];
        snprintf(full, sizeof full, "%s/%s", root, f);
        size_t n;
        char *s = slurp(full, &n);
        if (!s) { bprintf(b, "--- %s (does not exist yet)\n", f); continue; }
        if (n <= budget) {
            bprintf(b, "--- %s\n", f);
            int line = 1;
            for (char *p = s; *p; line++) {
                char *e = strchr(p, '\n');
                size_t l = e ? (size_t)(e - p) : strlen(p);
                bprintf(b, "%6d\t%.*s\n", line, (int)l, p);
                p = e ? e + 1 : p + l;
            }
            budget -= n;
        } else {
            bprintf(b, "--- %s (%zu bytes; read the parts you need) outline:\n", f, n);
            sqlite3_stmt *st = sq("select s.kind, s.name, s.start, s.end from symbol s join tree t on t.blob = s.blob"
                                  " and t.worktree = ? and t.path = ? order by s.start limit 60", "tt", root, f);
            while (sqlite3_step(st) == SQLITE_ROW) bprintf(b, "  %s %s (%s-%s)\n", col(st, 0), col(st, 1), col(st, 2), col(st, 3));
            sqlite3_finalize(st);
        }
        free(s);
    }
    free(list);
}

// ── intent ──────────────────────────────────────────────────────────────────────────────────────

static const char *intent_format =
    "Answer with these lines only:\n"
    "TITLE: <a short title>\n"
    "GOAL: <one or two sentences>\n"
    "CONSTRAINT: <a rule this change must respect> (one line each)\n"
    "CRITERION: <one checkable acceptance criterion> (one line each, 2 to 8; add \" CHECK: <shell command>\" when a "
    "single-line command run from the project root proves it with its exit status, using only tools the project already "
    "uses; look at the project first, e.g. python3 rather than python)\n"
    "FEATURE: <#id of a listed feature, or a new name> | adds, changes or removes | <one-line summary>\n"
    "FACT: decision, convention or environment | <a rule or decision of the user that must keep holding after this change>\n"
    "REPLACES: <#id of a fact in force that the user has now changed> (then give the new rule as a FACT)\n"
    "REVISES: <#id of the intent this message corrects, if it corrects one>\n"
    "QUESTION: <only if the work cannot start without an answer>\n"
    "PROJECT: <one thing you found that the agents doing the work need: layout, language, the tools and versions "
    "available, how to build and test> (one line each; they will not look again)\n"
    "TASK: <only when the change is small and fits one builder: the whole task, precisely>\n"
    "FILES: <with TASK: the paths it will change or create, comma-separated>\n"
    "Put every rule the user states as a FACT, even when it is said in passing: later work only sees the facts. "
    "Keep the user's words for rules and numbers.";

typedef struct { long gate, intent, rev; } Ctx;

static void put_constraint(const char *v, void *c) { bprintf((Buf *)c, "- %s\n", v); }
static void put_criterion(const char *v, void *p) {
    Ctx *c = p;
    const char *chk = strstr(v, "CHECK:");
    char *text = strndup(v, chk ? (size_t)(chk - v) : strlen(v));
    while (*text && strchr(" (", text[strlen(text) - 1])) text[strlen(text) - 1] = 0;
    long n = si("select count(*) from criterion where intent = ? and rev = ?", "ii", c->intent, c->rev) + 1;
    char *cmd = chk ? xstrdup(chk + 6 + strspn(chk + 6, " ")) : NULL;
    if (cmd && *cmd && cmd[strlen(cmd) - 1] == ')') cmd[strlen(cmd) - 1] = 0;
    sx("insert into criterion values (?, ?, ?, ?, ?, 'open', ?)", "iiitti", c->intent, n, c->rev, text, cmd, c->gate);
    free(text); free(cmd);
}
static void put_feature(const char *v, void *p) {
    Ctx *c = p;
    char *sv;
    char *s = xstrdup(v), *name = strtok_r(s, "|", &sv), *effect = strtok_r(NULL, "|", &sv), *sum = strtok_r(NULL, "|", &sv);
    if (!name) { free(s); return; }
    while (*name == ' ') name++;
    for (char *e = name + strlen(name); e > name && e[-1] == ' '; ) *--e = 0;
    const char *eff = effect && strstr(effect, "remove") ? "removes" : effect && strstr(effect, "change") ? "changes" : "adds";
    long id = name[0] == '#' ? atol(name + 1) : si("select id from feature_now where lower(name) = lower(?)", "t", name);
    if (id > 0 && si("select 1 from feature_now where id = ?", "i", id) != 1) id = -1;
    if (id < 0) {
        id = si("select coalesce(max(id), 0) + 1 from feature", NULL);
        sx("insert into feature values (?, 1, ?, ?, ?, 'active', ?)", "iitti", id, (long)time(NULL), name,
           sum ? sum + strspn(sum, " ") : "", c->gate);
    } else if (sum || !strcmp(eff, "removes")) {
        long rev = si("select max(rev) from feature where id = ?", "i", id) + 1;
        sx("insert into feature select id, ?, ?, name, coalesce(?, summary), ?, ? from feature_now where id = ?", "iittii",
           rev, (long)time(NULL), sum ? sum + strspn(sum, " ") : NULL, strcmp(eff, "removes") ? "active" : "removed", c->gate, id);
    }
    sx("insert into intent_feature values (?, ?, ?, ?)", "iiti", c->intent, id, eff, c->gate);
    char *fn = ss("select name || ' ' || summary from feature_now where id = ?", "i", id);
    char ref[32];
    snprintf(ref, sizeof ref, "%ld", id);
    sx("delete from search where kind = 'feature' and ref = ?", "t", ref);
    sx("insert into search values ('feature', ?, ?, ?)", "ttt", ref, fn, fn);
    free(fn); free(s);
}
static void put_fact(const char *v, void *p) {
    Ctx *c = p;
    const char *bar = strchr(v, '|');
    char kind[16] = "decision";
    const char *text = v;
    if (bar) {
        const char *k = v + strspn(v, " ");
        snprintf(kind, sizeof kind, "%s", !strncasecmp(k, "convention", 10) ? "convention" : !strncasecmp(k, "environment", 11)
                 ? "environment" : "decision");
        text = bar + 1 + strspn(bar + 1, " ");
    }
    long id = sx("insert into fact (ts, kind, text, intent, gate) values (?, ?, ?, ?, ?)", "ittii", (long)time(NULL), kind,
                 text, c->intent, c->gate);
    char ref[32];
    snprintf(ref, sizeof ref, "%ld", id);
    sx("insert into search values ('fact', ?, ?, ?)", "ttt", ref, kind, text);
}
static void put_replaces(const char *v, void *p) {
    Ctx *c = p;
    sx("update fact set invalid_by = ? where id = ? and invalid_by is null", "ii", c->gate, atol(v + (*v == '#')));
}
static void show_line(const char *v, void *ctx) { ui_printf("     " DIM "%s" RESET " %s", (const char *)ctx, v); }
static void show_criterion(const char *v, void *ctx) { // one line, without its check command
    (void)ctx;
    const char *c = strstr(v, " CHECK:");
    Buf t = {0}, s = {0};
    bput(&t, v, c ? (size_t)(c - v) : strlen(v));
    ui_shorten(&s, bstr(&t), -8);
    ui_printf("     " DIM "·" RESET " %s", bstr(&s));
    bfree(&t); bfree(&s);
}
typedef struct { Buf *b; const char *key; } Detail;
static void add_detail(const char *v, void *ctx) { Detail *d = ctx; bprintf(d->b, "%s %s\n", d->key, v); }
static void count_line(const char *v, void *ctx) { (void)v; (void)ctx; }

// The intent, compact: title, goal, counts. Its criteria are listed in full when the user is asked to accept them;
// everything is kept for ctrl+r.
static void show_intent(const char *ans, int asking) {
    char *title = field(ans, "TITLE"), *goal = field(ans, "GOAL");
    ui_printf("\n" ACCENT "⏺" RESET BOLD " Intent · %s" RESET, title ? title : "(untitled)");
    Buf g = {0}, det = {0};
    ui_shorten(&g, goal ? goal : "", -8);
    ui_printf("  " DIM "⎿" RESET "  %s", bstr(&g));
    int nc = lines(ans, "CRITERION", count_line, NULL), ns = lines(ans, "CONSTRAINT", count_line, NULL);
    int nf = lines(ans, "FACT", count_line, NULL) + lines(ans, "REPLACES", count_line, NULL);
    ui_printf("     " DIM "%d criteri%s · %d constraint%s · %d fact%s%s" RESET, nc, nc == 1 ? "on" : "a", ns, ns == 1 ? "" : "s",
              nf, nf == 1 ? "" : "s", asking || !ui_tty() ? "" : " · ctrl+r to expand");
    const char *keys[][2] = {{"GOAL", "goal:"}, {"CONSTRAINT", "constraint:"}, {"CRITERION", "criterion:"}, {"FACT", "fact:"},
                             {"REPLACES", "replaces fact"}};
    for (int i = 0; i < 5; i++) lines(ans, keys[i][0], add_detail, &(Detail){&det, keys[i][1]});
    Buf t = {0};
    bprintf(&t, "Intent · %s", title ? title : "(untitled)");
    ui_fold(t.p, bstr(&det));
    if (asking) lines(ans, "CRITERION", show_criterion, NULL);
    bfree(&g); bfree(&det); bfree(&t); free(title); free(goal);
}

// Run the intent loop (with the user's corrections) and record the validated intent; its id.
static long make_intent(const char *message) {
    Buf extra = {0};
    char *ans = NULL;
    for (int round = 0;; round++) {
        Buf b = {0};
        bputs(&b, "Your role: intent. Turn the user's message into a precise intent for the coding agents that will do "
                  "the work. Do not change anything; you can read files, query the project memory and run read-only commands "
                  "(for example to check which tools the CHECK commands can use).\n\n");
        ctx_memory(&b);
        bprintf(&b, "\nThe user's message:\n<<<\n%s\n>>>\n%s\n%s", message, bstr(&extra), intent_format);
        free(ans);
        ans = loop1("intent", AGENT_RO, b.p, NULL);
        bfree(&b);
        int asking = interactive && round < 3;
        show_intent(ans, asking);
        int q = lines(ans, "QUESTION", show_line, "question:");
        if (!asking) break;
        ui_hint(q ? "Answer the questions, or press Enter to go on" : "Enter to accept this intent, or type a correction");
        char *line = ui_read();
        if (!line || !*line) { free(line); break; }
        bprintf(&extra, "\nThe user answered your previous proposal:\n<<<\n%s\n>>>\nYour previous proposal was:\n%s\n", line, ans);
        free(line);
    }
    long gate = store_gate("intent", "pass", interactive ? "human" : "auto", ans);
    char *rv = field(ans, "REVISES"), *title = field(ans, "TITLE"), *goal = field(ans, "GOAL");
    long id = rv ? atol(rv + (*rv == '#')) : -1, rev = 1;
    if (id > 0 && si("select 1 from intent where id = ?", "i", id) == 1) rev = si("select max(rev) from intent where id = ?", "i", id) + 1;
    else id = si("select coalesce(max(id), 0) + 1 from intent", NULL);
    Buf cons = {0};
    lines(ans, "CONSTRAINT", put_constraint, &cons);
    const char *nl = strchr(message, '\n');
    char *t = title ? title : strndup(message, nl ? (size_t)(nl - message) : 80);
    sx("insert into intent values (?, ?, ?, ?, ?, ?, 'validated', 'user', 1, ?, ?)", "iiitttti", id, rev, (long)time(NULL), t,
       goal ? goal : message, cons.n ? cons.p : "", message, gate);
    char ref[32];
    snprintf(ref, sizeof ref, "%ld", id);
    sx("insert into search values ('intent', ?, ?, ?)", "ttt", ref, t, message);
    Ctx c = {gate, id, rev};
    // criteria are versioned one by one (their status too): a revision's come after every earlier version, and the
    // earlier criteria it does not restate are removed (it states the whole set)
    Ctx cc = {gate, id, si("select coalesce(max(rev), 0) + 1 from criterion where intent = ?", "i", id)};
    if (!lines(ans, "CRITERION", put_criterion, &cc)) put_criterion("The request is done as asked", &cc);
    sx("insert into criterion select intent, n, ?, text, check_cmd, 'removed', gate from criterion_now"
       " where intent = ? and rev < ?", "iii", cc.rev, id, cc.rev);
    lines(ans, "REPLACES", put_replaces, &c);
    lines(ans, "FACT", put_fact, &c);
    lines(ans, "FEATURE", put_feature, &c);
    found.n = 0;
    lines(ans, "PROJECT", put_constraint, &found);
    free(one_task); free(one_files);
    one_task = field(ans, "TASK");
    one_files = one_task ? field(ans, "FILES") : NULL;
    free(rv); free(t); free(goal); bfree(&cons); bfree(&extra); free(ans);
    if (t != title) free(title);
    return id;
}

// ── plan ────────────────────────────────────────────────────────────────────────────────────────

enum { MAXT = 8 };
typedef struct { long id; char *text, *files, *crit; int dep[MAXT], nd, state, tries, who; char *report, *reason; } Task;
enum { TODO, BUILT, PASSED, FAILED };

static int plan(long intent, Task *t) {
    if (one_task) { // the intent loop proposed one small task: no planner
        t[0] = (Task){0};
        t[0].text = one_task; t[0].files = one_files;
        one_task = one_files = NULL;
        t[0].id = sx("insert into task (intent, intent_rev, ts, text, files, criteria, status) values (?, (select max(rev)"
                     " from intent where id = ?), ?, ?, ?, null, 'planned')", "iiits", intent, intent, (long)time(NULL),
                     t[0].text, t[0].files);
        const char *tx[1] = {t[0].text}, *tf[1] = {t[0].files};
        ui_plan(1, tx, tf);
        return 1;
    }
    Buf b = {0};
    bputs(&b, "Your role: planner. Split the intent into atomic tasks for builder agents. Each builder sees only its task, "
              "the intent, the facts and its files, so make each task self-contained. Do not change anything.\n\n");
    ctx_intent(&b, intent);
    Buf f = {0};
    store_facts(&f, intent, NULL);
    bprintf(&b, "\nFacts in force:\n%s", f.n ? f.p : "(none)\n");
    bfree(&f);
    ctx_found(&b);
    bputs(&b, "\n");
    sqlite3_stmt *st = sq("select fe.id, fe.name from intent_feature x join feature_now fe on fe.id = x.feature where x.intent = ?",
                          "i", intent);
    while (sqlite3_step(st) == SQLITE_ROW) {
        bprintf(&b, "Feature #%s %s, code now:\n", col(st, 0), col(st, 1));
        store_feature_code(&b, sqlite3_column_int64(st, 0));
    }
    sqlite3_finalize(st);
    char *files = git_in(root, "ls-files");
    bprintf(&b, "\nProject files:\n%.6000s\n\n", files ? files : "(none)");
    free(files);
    bputs(&b, "Answer with one block per task, 1 to 6 tasks, in the order they must be done:\n"
              "TASK: <what to do, precisely, with the rules that apply>\n"
              "FILES: <the paths it will change or create, comma-separated>\n"
              "CRITERIA: <the numbers of the criteria it serves>\n"
              "AFTER: <the numbers of the tasks it needs first, or none>\n"
              "Tasks that change the same file must be one task. Prefer one task when the change is small. Tests "
              "belong in the task whose code they test.");
    char *ans = loop1("planner", AGENT_RO, b.p, NULL);
    bfree(&b);
    int n = 0;
    for (const char *p = ans; p && n < MAXT; ) {
        const char *tk = strcasestr(p, "TASK:");
        if (!tk) break;
        const char *next = strcasestr(tk + 5, "TASK:");
        char *blk = strndup(tk, next ? (size_t)(next - tk) : strlen(tk));
        Task *x = &t[n];
        *x = (Task){0};
        x->text = field(blk, "TASK");
        x->files = field(blk, "FILES");
        x->crit = field(blk, "CRITERIA");
        char *after = field(blk, "AFTER");
        for (char *q = after; q && *q; ) {
            long d = strtol(q, &q, 10);
            if (d >= 1 && d <= n && x->nd < MAXT) x->dep[x->nd++] = (int)d - 1;
            while (*q && (*q < '0' || *q > '9')) q++;
        }
        free(after); free(blk);
        if (x->text) n++;
        p = next;
    }
    if (!n) { t[0] = (Task){0}; t[0].text = ss("select goal from intent_now where id = ?", "i", intent); n = 1; }
    for (int i = 0; i < n; i++)
        t[i].id = sx("insert into task (intent, intent_rev, ts, text, files, criteria, status) values (?, (select max(rev) from"
                     " intent where id = ?), ?, ?, ?, ?, 'planned')", "iiitss", intent, intent, (long)time(NULL), t[i].text,
                     t[i].files, t[i].crit);
    const char *texts[MAXT], *tfiles[MAXT];
    for (int i = 0; i < n; i++) { texts[i] = t[i].text; tfiles[i] = t[i].files; }
    ui_plan(n, texts, tfiles);
    free(ans);
    return n;
}

// ── build and verify ────────────────────────────────────────────────────────────────────────────

static char *builder_body(long intent, Task *x) {
    Buf b = {0};
    bputs(&b, "Your role: builder. Do the task below in the project with the tools, run the tests, then answer with a "
              "short report: the files you changed, what you did, and how you tested it. A separate verifier will check "
              "your change against the criteria.\n\n");
    ctx_intent(&b, intent);
    Buf f = {0};
    store_facts(&f, intent, x->files);
    bprintf(&b, "\nFacts in force (they apply to this task):\n%s", f.n ? f.p : "(none)\n");
    bfree(&f);
    ctx_found(&b);
    Buf h = {0};
    store_history(&h, x->files);
    if (h.n) bprintf(&b, "\n%s", h.p);
    bfree(&h);
    sqlite3_stmt *st = sq("select text from fact where kind = 'rejection' and intent = ? and invalid_by is null order by id", "i", intent);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(&b, "%s- %s\n", n++ ? "" : "\nRejected attempts (do not repeat them):\n", col(st, 0));
    sqlite3_finalize(st);
    bprintf(&b, "\nYour task: %s\nFiles: %s\n", x->text, x->files ? x->files : "(choose)");
    if (x->crit) bprintf(&b, "Criteria it serves: %s\n", x->crit);
    bputs(&b, "\nCurrent content of the files:\n");
    ctx_files(&b, x->files, 14000);
    return b.p;
}

// The paths that differ from HEAD (changed, new, deleted), as ",a,b,": what a wave's commands changed besides
// write and edit is what appears in it after the wave and was not there before.
static int build_output(const char *f) { // build products and caches, never the task's work
    static const char *const dirs[] = {"target/", "build/", "dist/", "out/", ".build/", "node_modules/", ".pytest_cache/",
                                       ".zig-cache/", "zig-cache/", ".gradle/", ".venv/", "venv/", NULL};
    for (int i = 0; dirs[i]; i++) if (!strncmp(f, dirs[i], strlen(dirs[i]))) return 1;
    size_t n = strlen(f);
    return strstr(f, "__pycache__/") || (n > 4 && (!strcmp(f + n - 4, ".pyc") || !strcmp(f + n - 2, ".o"))) ||
           !strcmp(f, ".DS_Store");
}
static char *dirty_paths(void) {
    char *st = git_in(root, "status --porcelain --untracked-files=all");
    Buf b = {0};
    bputs(&b, ",");
    for (char *l = st, *e; l && *l; l = e ? e + 1 : l + strlen(l)) {
        e = strchr(l, '\n');
        if (e) *e = 0;
        const char *p = strlen(l) > 3 ? strstr(l + 3, " -> ") : NULL, *f = p ? p + 4 : l + 3;
        if (strlen(l) <= 3 || build_output(f)) continue;
        bprintf(&b, "%s,", f);
    }
    free(st);
    return b.p;
}

// Diff of the task's files (new files included) against HEAD; only those: the checkout is the user's.
static char *task_diff(const char *files, int all) {
    Buf c = {0}, d = {0};
    if (!all && files && *files) {
        bputs(&c, "add -N --");
        char *l = xstrdup(files);
        for (char *sv, *f = strtok_r(l, ",", &sv); f; f = strtok_r(NULL, ",", &sv)) { bputs(&c, " "); shquote(&c, f); }
        free(l);
        git_run(c.p);
    }
    char *s = NULL;
    if (all) { // the whole checkout, without touching the index: tracked changes, then the new files' names
        s = git_in(root, "diff HEAD --no-color");
        char *u = git_in(root, "ls-files --others --exclude-standard");
        if (u && *u) { Buf t = {0}; bprintf(&t, "%s\nNew files (read them):\n%s\n", s ? s : "", u); free(s); s = t.p; }
        free(u);
    } else {
        c.n = 0;
        bputs(&c, "diff HEAD --no-color --");
        char *l = xstrdup(files ? files : "");
        for (char *sv, *f = strtok_r(l, ",", &sv); f; f = strtok_r(NULL, ",", &sv)) { bputs(&c, " "); shquote(&c, f); }
        free(l);
        s = git_in(root, c.p);
    }
    bfree(&c);
    if (s && strlen(s) > 24000) { bprintf(&d, "%.24000s\n[diff cut at 24000 bytes; read the files for the rest]", s); free(s); return d.p; }
    return s ? s : xstrdup("");
}

static const char *verdict_format =
    "Check the change yourself: read the files and run the tests and commands that prove each criterion (your commands "
    "cannot write to the project). Do not trust the builder's report. Then end your answer with these lines:\n"
    "CRITERION <n>: met or failed - <why>\n"
    "FACT: convention or environment | <something future work must know, only if you learned one>\n"
    "VERDICT: pass or fail - <one line; for fail, exactly what to change>";

static char *verifier_body(long intent, Task *x, const char *diff, const char *checks) {
    Buf b = {0};
    bputs(&b, "Your role: verifier. You did not write this change. Decide whether it does the task and meets its criteria "
              "and the facts in force.\n\n");
    ctx_intent(&b, intent);
    Buf f = {0};
    store_facts(&f, intent, x->files);
    bprintf(&b, "\nFacts in force:\n%s", f.n ? f.p : "(none)\n");
    bfree(&f);
    ctx_found(&b);
    bprintf(&b, "\nThe task: %s\nCriteria it serves: %s\n\nThe builder's report:\n%.3000s\n", x->text, x->crit ? x->crit : "all",
            x->report);
    if (checks && *checks) bprintf(&b, "\nObjective checks (the criteria's commands):\n%s\n", checks);
    bprintf(&b, "\nThe change:\n%s\n\n%s", *diff ? diff : "(no change)", verdict_format);
    return b.p;
}

// Run the CHECK commands of the task's criteria; 0 when one fails (its output goes to out), 2 when every criterion
// has a command and all of them pass (no verifier loop is needed), 1 otherwise.
static int objective(long intent, const char *crit, Buf *out) {
    sqlite3_stmt *st = sq("select n, coalesce(check_cmd, '') from criterion_now where intent = ?"
                          " and (? is null or instr(',' || replace(?, ' ', '') || ',', ',' || n || ','))", "itt", intent, crit, crit);
    int ok = 1, all = 1, any = 0;
    Buf good = {0}; // failed criteria first: the rejection's reason starts with them
    while (sqlite3_step(st) == SQLITE_ROW) {
        any = 1;
        if (!*col(st, 1)) { all = 0; continue; }
        Buf o = {0};
        int rc = tools_run(col(st, 1), 1, 300, &o);
        // a command that cannot run (not found, shell syntax) says nothing about the change
        const char *so = bstr(&o);
        int broken = rc == 126 || rc == 127 || strstr(so, "syntax error") || strstr(so, "command not found") ||
                     strstr(so, "No module named") || strstr(so, "Cannot find module");
        bprintf(rc && !broken ? out : &good, "criterion %s: $ %s -> exit %d%s\n%.2000s\n", col(st, 0), col(st, 1), rc,
                broken ? " (the check command itself is broken: judge this criterion yourself)" : "", bstr(&o));
        if (rc && !broken) ok = 0;
        if (broken) all = 0;
        bfree(&o);
    }
    sqlite3_finalize(st);
    bput(out, good.p, good.n);
    bfree(&good);
    return !ok ? 0 : all && any ? 2 : 1;
}

static void crit_status(long intent, const char *ans, long gate) {
    for (const char *l = ans; l && (l = strcasestr(l, "CRITERION ")); l++) {
        long n = atol(l + 10);
        const char *colon = strchr(l, ':');
        if (n <= 0 || !colon) continue;
        const char *st = strncasecmp(colon + 1 + strspn(colon + 1, " "), "met", 3) ? "failed" : "met";
        sx("insert or replace into criterion select intent, n, rev + 1, text, check_cmd, ?, ? from criterion_now where"
           " intent = ? and n = ?", "tiii", st, gate, intent, n);
    }
}
static void put_vfact(const char *v, void *p) { put_fact(v, p); }

static void revert(const char *files) {
    char *l = xstrdup(files ? files : "");
    for (char *sv, *f = strtok_r(l, ",", &sv); f; f = strtok_r(NULL, ",", &sv)) {
        Buf c = {0};
        bputs(&c, "cat-file -e HEAD:"); bputs(&c, f);
        char *in_head = git_in(root, c.p);
        c.n = 0;
        if (in_head) { bputs(&c, "checkout HEAD -- "); shquote(&c, f); git_run(c.p); }
        else { bputs(&c, "rm -q --cached -f -- "); shquote(&c, f); git_run(c.p); char full[PATH_MAX * 2]; snprintf(full, sizeof full, "%s/%s", root, f); remove(full); }
        free(in_head); bfree(&c);
    }
    free(l);
}

static char *commit(long intent, Task *x, const char *files, int all, const char *prefix) {
    Buf c = {0}, m = {0};
    (void)all; // only the task's files: lisa works in the user's checkout, whose other changes are not its own
    bputs(&c, "add -A --");
    char *l = xstrdup(files ? files : "");
    int nf = 0;
    for (char *sv, *f = strtok_r(l, ",", &sv); f; f = strtok_r(NULL, ",", &sv)) { bputs(&c, " "); shquote(&c, f); nf++; }
    free(l);
    if (!nf) { bfree(&c); return NULL; }
    git_run(c.p);
    c.n = 0;
    bputs(&c, "commit -q --only");
    l = xstrdup(files);
    for (char *sv, *f = strtok_r(l, ",", &sv); f; f = strtok_r(NULL, ",", &sv)) { bputs(&c, " "); shquote(&c, f); }
    free(l);
    const char *dot = x->text; // the first sentence: a '.' that ends it, not one inside a file name
    while ((dot = strpbrk(dot, ".\n")) && *dot == '.' && dot[1] && dot[1] != ' ' && dot[1] != '\n') dot++;
    int len = dot ? (int)(dot - x->text) : (int)strlen(x->text);
    bprintf(&m, "%s%.*s%s", prefix, len > 72 ? 69 : len, x->text, len > 72 ? "..." : "");
    bputs(&c, " -m "); shquote(&c, m.p);
    m.n = 0;
    bprintf(&m, "Lisa-Intent: %ld\nLisa-Task: %ld", intent, x->id);
    bputs(&c, " -m "); shquote(&c, m.p);
    char *r = git_in(root, c.p);
    char *id = r ? git_in(root, "rev-parse HEAD") : NULL;
    free(r); bfree(&c); bfree(&m);
    return id;
}

static void finish_pass(long intent, Task *x, const char *ans, const char *files, int all, const char *checks) {
    long gate = store_gate("action", "pass", "verifier", ans);
    char *id = commit(intent, x, files, all, "");
    char *v = field(ans, "VERDICT");
    Buf ck = {0};
    bprintf(&ck, "%s%s", checks && *checks ? "criteria commands passed; " : "", v ? v : "");
    sx("insert into action (ts, task, intent, input, output, commit_id, check_kind, check_detail, gate) values"
       " (?, ?, ?, ?, ?, ?, 'review', ?, ?)", "iiitttti", (long)time(NULL), x->id, intent, x->text, x->report, id, ck.p, gate);
    sx("update task set status = 'done' where id = ?", "i", x->id);
    crit_status(intent, ans, gate);
    Ctx c = {gate, intent, 0};
    lines(ans, "FACT", put_vfact, &c);
    Buf s = {0};
    ui_shorten(&s, x->text, -40);
    ui_printf(GREEN "✓ task verified" RESET "%s %s " DIM "(commit %.8s)" RESET "\n",
              strstr(ans, "check command passed") ? DIM " by its checks" RESET : "", bstr(&s), id ? id : "none");
    bfree(&s);
    free(id); free(v); bfree(&ck);
    x->state = PASSED;
}

// A request is one transaction: its intent, criteria, facts and actions are kept only when every task is verified.
// A refused, failed, partial or interrupted request leaves the memory as it was (the code index is rebuilt).
void flow_request(const char *message) {
    sx("savepoint request", NULL);
    store_sync();
    long intent = make_intent(message);
    Task t[MAXT];
    int n = plan(intent, t);
    for (;;) {
        // a wave: ready tasks (their AFTER tasks passed or failed for good) with disjoint files
        int w[MAXT], nw = 0;
        Buf used = {0};
        for (int i = 0; i < n; i++) {
            if (t[i].state != TODO) continue;
            int ready = 1;
            for (int d = 0; d < t[i].nd; d++) ready &= t[t[i].dep[d]].state >= PASSED;
            if (!ready) continue;
            int clash = 0;
            char *l = xstrdup(t[i].files ? t[i].files : "");
            for (char *sv, *f = strtok_r(l, ", ", &sv); f; f = strtok_r(NULL, ", ", &sv)) {
                Buf k = {0}; bprintf(&k, ",%s,", f);
                clash |= used.n && strstr(used.p, k.p) != NULL;
                bfree(&k);
            }
            free(l);
            if (clash || (nw && !t[i].files)) continue;
            bprintf(&used, ",%s,", t[i].files ? t[i].files : "");
            w[nw++] = i;
        }
        bfree(&used);
        if (!nw) break;
        // builders
        const char *lab[MAXT], *body[MAXT];
        int fl[MAXT], who[MAXT];
        char *ans[MAXT], labs[MAXT][32];
        for (int j = 0; j < nw; j++) {
            Task *x = &t[w[j]];
            snprintf(labs[j], 32, "build %d%s", w[j] + 1, x->tries ? "'" : "");
            lab[j] = labs[j]; fl[j] = 0; body[j] = builder_body(intent, x);
            Buf s = {0};
            ui_shorten(&s, x->text, -24);
            ui_printf(ACCENT "⏺" RESET BOLD " Task %d/%d%s" RESET " · %s", w[j] + 1, n, x->tries ? " (retry)" : "", bstr(&s));
            bfree(&s);
            ui_task(w[j], UI_RUN);
        }
        char *seen[MAXT];
        for (int j = 0; j < nw; j++) seen[j] = t[w[j]].files;
        char *before = dirty_paths();
        loops(nw, lab, fl, body, ans, who, seen);
        char *after = dirty_paths();
        for (int j = 0; j < nw; j++) { free((char *)body[j]); free(t[w[j]].report); t[w[j]].report = ans[j]; t[w[j]].who = who[j]; }
        // objective checks, then verifiers
        char *diff[MAXT], *chk[MAXT], *touched[MAXT];
        int vj[MAXT], nv = 0;
        for (int j = 0; j < nw; j++) {
            Task *x = &t[w[j]];
            Buf tf = {0};
            tools_touched(who[j], &tf, 1);
            if (x->files) bprintf(&tf, "%s%s", tf.n ? "," : "", x->files);
            // files the wave's commands changed (touch, sed -i, a generator): the task's when it ran alone, else the
            // task's if it planned them
            for (char *p = after + 1, *e; *p; p = e + 1) {
                e = strchr(p, ',');
                Buf k = {0};
                bprintf(&k, ",%.*s,", (int)(e - p), p);
                Buf mine = {0};
                bprintf(&mine, ",%s,", x->files ? x->files : "");
                for (char *q = mine.p; *q; q++) if (*q == ' ') *q = ',';
                if (!strstr(before, k.p) && (nw == 1 || strstr(mine.p, k.p))) bprintf(&tf, "%s%.*s", tf.n ? "," : "", (int)(e - p), p);
                bfree(&k); bfree(&mine);
            }
            touched[j] = tf.p ? tf.p : xstrdup("");
            for (char *p = touched[j]; *p; p++) if (*p == ' ') *p = ',';
            diff[j] = task_diff(touched[j], 0);
            Buf o = {0};
            int ok = objective(intent, x->crit, &o);
            chk[j] = o.p ? o.p : xstrdup("");
            if (!ok) { free(x->reason); x->reason = xstrdup(chk[j]); x->state = FAILED; ui_printf(RED "✗ criteria commands failed" RESET " " DIM "· ctrl+r to expand" RESET); ui_fold("criteria commands", chk[j]); continue; }
            if (ok == 2 && *diff[j]) { // every criterion proven by its command: no verifier loop
                free(x->reason);
                x->reason = xstrdup("VERDICT: pass - every criterion's check command passed");
                x->state = BUILT;
                ui_fold("criteria commands", chk[j]);
                continue;
            }
            snprintf(labs[nv], 32, "verify %d", w[j] + 1);
            lab[nv] = labs[nv]; fl[nv] = AGENT_RO; body[nv] = verifier_body(intent, x, diff[j], chk[j]);
            vj[nv++] = j;
        }
        free(before); free(after);
        if (nv) {
            loops(nv, lab, fl, body, ans, NULL, NULL);
        }
        int last_pass = -1;
        for (int k = 0; k < nv; k++) {
            Task *x = &t[w[vj[k]]];
            free((char *)body[k]);
            char *v = field(ans[k], "VERDICT");
            int pass = v && !strncasecmp(v, "pass", 4);
            if (pass) { x->state = BUILT; free(x->reason); x->reason = ans[k]; last_pass = vj[k]; }
            else { free(x->reason); x->reason = v ? xstrdup(v) : xstrdup("the verifier gave no verdict"); x->state = FAILED; free(ans[k]); }
            free(v);
        }
        for (int j = 0; j < nw; j++) {
            Task *x = &t[w[j]];
            if (x->state == BUILT) {
                char *a = x->reason;
                x->reason = NULL;
                finish_pass(intent, x, a, touched[j], j == last_pass, chk[j]);
                ui_task(w[j], UI_DONE);
                free(a);
            } else if (x->state == FAILED) {
                x->tries++;
                long gate = store_gate("action", "fail", "verifier", x->reason);
                Buf r = {0};
                bprintf(&r, "Task \"%.200s\" attempt %d rejected: %.600s", x->text, x->tries, x->reason);
                sx("insert into fact (ts, kind, text, intent, gate) values (?, 'rejection', ?, ?, ?)", "itii", (long)time(NULL),
                   r.p, intent, gate);
                Buf s = {0};
                ui_shorten(&s, x->reason, -14);
                ui_printf(RED "✗ rejected" RESET " %s", bstr(&s));
                ui_fold("rejection", x->reason);
                bfree(&s);
                bfree(&r);
                if (x->tries <= retries) { revert(touched[j]); x->state = TODO; ui_task(w[j], UI_TODO); }
                else {
                    char *id = commit(intent, x, touched[j], nw == 1, "unverified: ");
                    sx("update task set status = 'failed' where id = ?", "i", x->id);
                    ui_task(w[j], UI_FAIL);
                    ui_printf(RED "✗ task %d kept unverified after %d attempts" RESET " " DIM "(commit %.8s)" RESET "\n", w[j] + 1,
                           x->tries, id ? id : "none");
                    free(id);
                }
            }
            free(diff[j]); free(chk[j]); free(touched[j]);
        }
        store_sync();
    }
    int done = 0;
    for (int i = 0; i < n; i++) done += t[i].state == PASSED;
    sx("insert into intent select id, rev + 1, ?, title, goal, constraints, ?, origin, confidence, source, gate from intent_now"
       " where id = ?", "iti", (long)time(NULL), done == n ? "done" : "partial", intent);
    if (done == n) sx("release request", NULL);
    else { sx("rollback to request", NULL); sx("release request", NULL); }
    ui_plan_end();
    ui_printf(BOLD "\n● intent #%ld %s: %d of %d task%s verified%s" RESET "\n", intent, done == n ? "done" : "partial", done, n,
           n > 1 ? "s" : "", done == n ? "" : " (not kept in memory)");
    for (int i = 0; i < n; i++) { free(t[i].text); free(t[i].files); free(t[i].crit); free(t[i].report); free(t[i].reason); }
}

int flow_check(const char *request, const char *report, Buf *reason) {
    char *diff = task_diff(NULL, 1);
    Buf b = {0};
    bprintf(&b, "Your role: verifier. You did not write this change. Decide whether it does what the user asked, without "
                "breaking what was there.\n\nThe user's request:\n<<<\n%s\n>>>\n\nThe agent's report:\n%.3000s\n\n"
                "The change:\n%s\n\n%s", request, report, *diff ? diff : "(no change)", verdict_format);
    char *ans = loop1("verify", AGENT_RO, b.p, NULL);
    char *v = field(ans, "VERDICT");
    int pass = v && !strncasecmp(v, "pass", 4);
    ui_printf("%s" RESET " %s\n", pass ? GREEN "✓ verified" : RED "✗ rejected", v ? v : "(no verdict)");
    if (!pass) bputs(reason, v ? v : "the verifier gave no verdict");
    free(v); free(ans); free(diff); bfree(&b);
    return pass;
}
