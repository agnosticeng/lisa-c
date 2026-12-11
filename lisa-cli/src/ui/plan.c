// A request's plan as a checklist: printed once when it is made, kept live above the spinner while the tasks run
// (☐ pending, ◼ in progress, ✔ done, ✘ failed), printed again with the final states when the request ends.
#include "internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAXTASKS = 32 };
static char *title[MAXTASKS], *files[MAXTASKS];
static int state[MAXTASKS], ntasks;

void ui_shorten(Buf *o, const char *s, int max) {
    if (!s) s = "";
    if (max < 0) max += tty ? cols() : 120; // relative to the width
    if (tty && max > cols() - 8) max = cols() - 8;
    size_t n = strcspn(s, "\n");
    for (const char *p = s; p + 1 < s + n; p++) // the first sentence
        if ((*p == '.' || *p == ';' || *p == ':') && p[1] == ' ' && p > s + 12 && p[2] >= 'A' && p[2] <= 'Z' && p[-2] != '.') { n = p - s; break; }
    Buf x = {0};
    clean(&x, s, n);
    fit(o, bstr(&x), x.n, max > 8 ? max : 8);
    bfree(&x);
}

void ui_fold(const char *t, const char *text) { if (tty && text) fold_add(t, text, strlen(text)); }

static const char *mark(int st) {
    return st == UI_RUN ? ACCENT "◼" : st == UI_DONE ? OK "✔" : st == UI_FAIL ? BAD "✘" : FAINT "☐";
}

// One checklist row: its mark, the short title (struck through when done) and its files, dimmed.
static void row(Buf *r, int i, int W) {
    bprintf(r, "  %s" RESET " %s", mark(state[i]), state[i] == UI_DONE ? FAINT : state[i] == UI_RUN ? BOLD : "");
    int room = W - 6, w0 = (int)r->n;
    ui_shorten(r, title[i], room > 70 ? 70 : room);
    int used = strw(r->p + w0);
    if (files[i] && *files[i] && room - used > 12) {
        bputs(r, RESET FAINT "  ");
        fit(r, files[i], strlen(files[i]), room - used - 2);
    }
    bputs(r, RESET);
}

static void print_list(const char *head) {
    if (!tty) {
        printf("%s\n", head);
        for (int i = 0; i < ntasks; i++) {
            Buf r = {0};
            ui_shorten(&r, title[i], 70);
            printf("  %d. %s%s%s\n", i + 1, r.p, files[i] && *files[i] ? "  " : "", files[i] ? files[i] : "");
            bfree(&r);
        }
        fflush(stdout);
        return;
    }
    Buf o = {0};
    int W = cols() - 1;
    block();
    bprintf(&o, ACCENT "⏺" RESET " " BOLD "%s" RESET "\n", head);
    for (int i = 0; i < ntasks; i++) { row(&o, i, W); bputs(&o, "\n"); }
    commit(o.p);
    flush();
    bfree(&o);
}

void ui_plan(int n, const char *const *tasks, const char *const *fl) {
    for (int i = 0; i < ntasks; i++) { free(title[i]); free(files[i]); }
    ntasks = n < MAXTASKS ? n : MAXTASKS;
    for (int i = 0; i < ntasks; i++) {
        title[i] = xstrdup(tasks[i] ? tasks[i] : "");
        files[i] = fl && fl[i] ? xstrdup(fl[i]) : NULL;
        state[i] = UI_TODO;
    }
    char head[64];
    snprintf(head, sizeof head, "Plan · %d task%s", ntasks, ntasks == 1 ? "" : "s");
    print_list(head);
}

void ui_task(int i, int st) { if (i >= 0 && i < ntasks) { state[i] = st; dirty = 1; } }

void ui_plan_end(void) {
    if (!ntasks) return;
    int done = 0;
    for (int i = 0; i < ntasks; i++) done += state[i] == UI_DONE;
    if (tty) { // the plain output already has one line per result
        char head[64];
        snprintf(head, sizeof head, "Tasks · %d of %d done", done, ntasks);
        print_list(head);
    }
    for (int i = 0; i < ntasks; i++) { free(title[i]); free(files[i]); }
    ntasks = 0;
}

void plan_rows(void) { // the live checklist, above the spinner
    if (!ntasks) return;
    int W = cols() - 1, show = ntasks <= 8 ? ntasks : 8, from = 0;
    for (int i = 0; i < ntasks; i++) if (state[i] == UI_RUN) { from = i - 2 > 0 ? i - 2 : 0; break; }
    if (from + show > ntasks) from = ntasks - show;
    Buf r = {0};
    for (int i = from; i < from + show; i++) { r.n = 0; row(&r, i, W); lrow(r.p); }
    if (show < ntasks) { r.n = 0; bprintf(&r, FAINT "    … %d more" RESET, ntasks - show); lrow(r.p); }
    lrow("");
    bfree(&r);
}
