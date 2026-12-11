// The terminal interface of the lisa commands (lisa-code's agent, the launcher). On a terminal: a welcome box, a bordered input box with completion popups and a
// status line, streamed answers rendered as markdown, collapsed reasoning, tool calls with status dots, output
// previews and coloured diffs. Only the bottom rows (the input box, or the partial line and spinner of a running
// turn) are redrawn in place; everything above them is printed once, so the scrollback is never rewritten.
// On a pipe it prints plain lines (no cursor movement), which the tests read.
#pragma once
#include "util.h"
#include <lisa.h>

typedef struct {
    const char *model, *mode;    // the model's name; the context mode (classic or smart)
    const char *cwd, *where;     // the directory as shown; the workspace line (branch, sandbox)
    const char *wd;              // the absolute working directory, for @ path completion
    int ctx;                     // context tokens per session
    const char *const *commands; // slash commands as "name\tdescription", NULL-terminated; must stay valid
} UiSetup;

void ui_init(void);                            // after this, stdout may be a terminal in raw mode only inside ui_read
int ui_tty(void);
void ui_clear(void);                           // a fresh screen: what was on it goes up into the scrollback
void ui_end(void);                             // give the terminal back (ui_init may be called again)
void ui_setup(const UiSetup *s);               // what the welcome box, status line and completion show (strings copied)
void ui_banner(const char *title, const char *const *rows); // terminal: the welcome box; pipe: title and rows
void ui_help(void);                            // terminal: the commands and keyboard shortcuts
// A list to choose from with the arrow keys (items NULL-terminated; descs may be NULL): the chosen index, -1 when
// cancelled; def on a pipe.
int ui_pick(const char *title, const char *const *items, const char *const *descs, int def);
char *ui_read(void);                           // one message (malloc'd), or NULL at end of input; may span lines
void ui_printf(const char *fmt, ...) __attribute__((format(printf, 1, 2))); // a line above the live rows

// A streamed turn. who: NULL for the main agent; sub-agents and loops only show their tool calls.
void ui_turn(const char *who);                 // a new assistant turn begins
void ui_think(const char *s, size_t n);        // reasoning (collapsed to one line; ctrl+r shows it)
void ui_text(const char *s, size_t n);         // visible answer text
void ui_turn_end(void);
void ui_tool(const char *who, const lisa_call *c);  // a call starts (or, right before ui_result, is about to be reported)
void ui_result(const char *who, const char *note, const char *out); // its one-line summary and output
void ui_prefill(int tokens, double seconds);   // a prefill of this many tokens starts (seconds 0) or took seconds
void ui_decode(int tokens, double seconds);    // a decode step produced tokens in seconds
void ui_tick(long tokens, int ctx_used, int ctx_max, int agents); // during decoding: refresh the live rows
int ui_interrupted(void);                      // Esc or Ctrl-C was pressed since the last ui_read
void ui_done(void);

// A request's plan (smart mode): a checklist kept live above the spinner. tasks and files: n strings each (files
// may be NULL); the plan is copied.
enum { UI_TODO, UI_RUN, UI_DONE, UI_FAIL };
void ui_plan(int n, const char *const *tasks, const char *const *files);
void ui_task(int i, int state);                // task i's new state
void ui_plan_end(void);                        // the final checklist; the plan is forgotten
void ui_hint(const char *text);                // what the next ui_read asks for (in its input box)
void ui_fold(const char *title, const char *text); // details shown only on ctrl+r at the prompt
void ui_shorten(Buf *o, const char *s, int max); // s's first sentence on one line: at most max columns (< 0: the
                                                 // terminal's width minus -max)                            // clear the live rows
