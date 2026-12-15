// Tool calls: a status dot and headline per call, result previews, edits as numbered diffs, sub-agent lines.
#include "internal.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

static const Call *last_call;

// A call's parameter value, NULL when absent.
static const char *carg(const Call *c, const char *key) {
    for (int i = 0; i < c->n; i++) if (!strcmp(c->key[i], key)) return c->val[i];
    return NULL;
}

static const char *tool_name(const char *n) {
    static const struct { const char *in, *out; } N[] = {{"read", "Read"}, {"write", "Write"}, {"edit", "Update"},
        {"bash", "Bash"}, {"task", "Task"}, {"find", "Find"}, {"feature", "Feature"}, {"why", "Why"}, {"intent", "Intent"},
        {"related", "Related"}, {"symbols", "Symbols"}, {"scratch", "Scratch"}};
    for (size_t i = 0; i < sizeof N / sizeof *N; i++) if (!strcmp(n, N[i].in)) return N[i].out;
    return n;
}

// "Name(argument)" for a call: its path, command or first value, on one line.
static void headline(Buf *o, const Call *c, int max) {
    const char *name = tool_name(c->name), *a = carg(c, "path");
    if (!a) a = carg(c, "command");
    if (!a) a = carg(c, "prompt");
    if (!a) a = c->n ? c->val[0] : "";
    const char *nl = strchr(a, '\n');
    Buf x = {0};
    clean(&x, a, nl ? (size_t)(nl - a) : strlen(a));
    if (nl) bputs(&x, " …");
    bprintf(o, BOLD "%s" RESET GREY "(", name);
    fit(o, bstr(&x), x.n, max - strw(name) - 2 > 8 ? max - strw(name) - 2 : 8);
    bputs(o, ")" RESET);
    bfree(&x);
}

void ui_tool(const char *who, const Call *c) {
    last_call = c;
    if (tty && c) { // the command in progress, a loop's or sub-agent's too, shows in the live rows with its time
        if (run_call != c) t_tool = now();
        run_call = c;
        run_head.n = 0;
        if (who) bprintf(&run_head, GREY "%s · " RESET, who);
        headline(&run_head, c, cols() - 12 - (who ? strw(who) + 3 : 0));
        dirty = 1;
    }
}

// One result row: "⎿" on the first.
static void res(Buf *o, int *first, const char *color, const char *s, size_t n) {
    Buf x = {0};
    clean(&x, s, n);
    bputs(o, *first ? "  " FAINT "⎿" RESET "  " : "     ");
    *first = 0;
    bputs(o, color);
    fit(o, bstr(&x), x.n, cols() - 6);
    bputs(o, RESET "\n");
    bfree(&x);
}
static void more(Buf *o, int hidden) { if (hidden > 0) bprintf(o, FAINT "     … +%d line%s (ctrl+r to expand)" RESET "\n", hidden, hidden > 1 ? "s" : ""); }

static int count_lines(const char *s) {
    int k = 0;
    for (; s && *s; k++) { const char *e = strchr(s, '\n'); s = e && e[1] ? e + 1 : NULL; }
    return k;
}
static const char *nth_line(const char *s, int i, int *len) {
    for (; i > 0 && s; i--) { s = strchr(s, '\n'); if (s) s++; }
    if (!s) { *len = 0; return ""; }
    const char *e = strchr(s, '\n');
    *len = e ? (int)(e - s) : (int)strlen(s);
    return s;
}

static void numbered(Buf *o, int num, char sign, const char *s, int n) {
    const char *bg = sign == '+' ? ADDBG : sign == '-' ? DELBG : GREY;
    int room = cols() - 1 - 13;
    Buf x = {0};
    clean(&x, s, n);
    bprintf(o, "     " FAINT "%5d" RESET " %s%c ", num, bg, sign);
    int w = fit(o, bstr(&x), x.n, room);
    if (sign != ' ') pad(o, room - w);
    bputs(o, RESET "\n");
    bfree(&x);
}

// The edit as a diff with line numbers: shared leading and trailing lines are context (at most three each).
static void diff(Buf *o, const char *path, const char *old, const char *nw, int *add, int *del) {
    int no = count_lines(old), nn = count_lines(nw), p = 0, q = 0, l1, l2, start = 1;
    while (p < no && p < nn) { const char *a = nth_line(old, p, &l1), *b = nth_line(nw, p, &l2); if (l1 != l2 || memcmp(a, b, l1)) break; p++; }
    while (q < no - p && q < nn - p) {
        const char *a = nth_line(old, no - 1 - q, &l1), *b = nth_line(nw, nn - 1 - q, &l2);
        if (l1 != l2 || memcmp(a, b, l1)) break;
        q++;
    }
    *del = no - p - q; *add = nn - p - q;
    char full[2048];
    snprintf(full, sizeof full, path[0] == '/' || !session_info.wd ? "%s%s" : "%s/%s", path[0] == '/' || !session_info.wd ? "" : session_info.wd, path);
    char *f = *nw ? slurp(full, NULL) : NULL, *at = f ? strstr(f, nw) : NULL;
    for (char *k = f; at && k < at; k++) start += *k == '\n';
    free(f);
    int shown = 0, total = 0, limit = 24;
    Buf all = {0};
    #define ROW(num, sign, src, i) do { int len_; const char *s_ = nth_line(src, i, &len_); total++; \
        bprintf(&all, "%c %.*s\n", sign, len_, s_); if (shown < limit) { numbered(o, num, sign, s_, len_); shown++; } } while (0)
    for (int i = p > 3 ? p - 3 : 0; i < p; i++) ROW(start + i, ' ', nw, i);
    for (int i = p; i < no - q; i++) ROW(start + i, '-', old, i);
    for (int i = p; i < nn - q; i++) ROW(start + i, '+', nw, i);
    for (int i = nn - q; i < nn && i < nn - q + 3; i++) ROW(start + i, ' ', nw, i);
    #undef ROW
    more(o, total - shown);
    if (total > shown) fold_add(path, all.p, all.n);
    bfree(&all);
}

void ui_result(const char *who, const char *note, const char *out) {
    if (!tty) {
        if (who) printf(DIM "  [%s] %s" RESET "\n", who, note);
        else printf(BOLD "● %s" RESET "\n", note);
        fflush(stdout);
        return;
    }
    const Call *c = last_call;
    run_call = NULL;
    int W = cols() - 1, first = 1;
    Buf o = {0};
    if (who) { // a loop's or sub-agent's call: consecutive calls of one loop share its header, one line each
        static char group[64];
        static long group_at = -1;
        int bad = strstr(note, "refused") || strstr(note, "failed") || !strncmp(out, "error", 5);
        if (strcmp(group, who) || group_at != commits) {
            block();
            bprintf(&o, ACCENT "⏺" RESET " " BOLD "%s" RESET "\n  " FAINT "⎿" RESET "  ", who);
            snprintf(group, sizeof group, "%s", who);
        } else bputs(&o, "     ");
        bputs(&o, bad ? BAD : GREY);
        fit(&o, note, strlen(note), W - 6);
        bputs(&o, RESET "\n");
        commit(o.p);
        group_at = commits;
        flush();
        bfree(&o);
        return;
    } else if (!c) { // the main agent's tasks: started, done or refused
        int done = strstr(note, " done") != NULL, bad = strstr(note, "refused") != NULL, k;
        const char *colon = strstr(note, ": ");
        if (!done) block();
        bprintf(&o, "%s⏺" RESET " ", bad ? BAD : done ? OK : ACCENT);
        if (sscanf(note, "task %d", &k) == 1 && colon && !done) {
            bprintf(&o, BOLD "Task %d" RESET GREY "(", k);
            fit(&o, colon + 2, strlen(colon + 2), W - 14);
            bputs(&o, ")" RESET "\n");
        } else { fit(&o, note, strlen(note), W - 2); bputs(&o, RESET "\n"); }
    } else {
        int fail = !strncmp(out, "error", 5) || strstr(note, "(failed)") || strstr(note, "refused") || strstr(note, " failed");
        block();
        bprintf(&o, "%s⏺" RESET " ", fail ? BAD : OK);
        headline(&o, c, W - 2);
        bputs(&o, "\n");
        const char *path = carg(c, "path");
        if (fail) {
            int len;
            const char *l = nth_line(out, 0, &len);
            res(&o, &first, BAD, l, len);
            if (!strcmp(c->name, "bash")) { int n = count_lines(out); if (n > 1) { res(&o, &first, GREY, nth_line(out, 1, &len), len); more(&o, n - 2); } }
            if (count_lines(out) > 1) fold_add(note, out, strlen(out));
        } else if (!strcmp(c->name, "edit") && path) {
            Buf d = {0}, s = {0};
            int add = 0, del = 0;
            const char *old = carg(c, "old_string"), *nw = carg(c, "new_string");
            diff(&d, path, old ? old : "", nw ? nw : "", &add, &del);
            bprintf(&s, "Updated " BOLD "%s" RESET GREY " with %d addition%s and %d removal%s", path, add, add == 1 ? "" : "s", del, del == 1 ? "" : "s");
            bputs(&o, "  " FAINT "⎿" RESET "  " GREY);
            fit(&o, s.p, s.n, W - 6);
            bputs(&o, RESET "\n");
            bput(&o, d.p, d.n);
            bfree(&d); bfree(&s);
        } else if (!strcmp(c->name, "write") && path) {
            const char *ct = carg(c, "content");
            int n = count_lines(ct), len;
            Buf s = {0};
            bprintf(&s, "Wrote %d line%s to " BOLD "%s", n, n == 1 ? "" : "s", path);
            bputs(&o, "  " FAINT "⎿" RESET "  " GREY);
            fit(&o, s.p, s.n, W - 6);
            bputs(&o, RESET "\n");
            for (int i = 0; i < n && i < 6; i++) { const char *l = nth_line(ct, i, &len); numbered(&o, i + 1, ' ', l, len); }
            more(&o, n - 6);
            if (n > 6) fold_add(path, ct, strlen(ct));
            bfree(&s);
        } else if (!strcmp(c->name, "read")) {
            const char *p = strrchr(note, '(');
            int n = p ? atoi(p + 1) : 0;
            char s[64];
            snprintf(s, sizeof s, "Read %d line%s", n, n == 1 ? "" : "s");
            res(&o, &first, GREY, s, strlen(s));
        } else if (!strcmp(c->name, "bash")) {
            int n = count_lines(out), len;
            if (!strcmp(out, "[no output]")) res(&o, &first, FAINT, "(no output)", 11);
            else {
                for (int i = 0; i < n && i < 4; i++) { const char *l = nth_line(out, i, &len); res(&o, &first, GREY, l, len); }
                more(&o, n - 4);
                if (n > 4) fold_add(note, out, strlen(out));
            }
        } else res(&o, &first, GREY, note, strlen(note));
    }
    commit(o.p);
    flush();
    bfree(&o);
}
