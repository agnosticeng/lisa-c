// Internal to the terminal interface (ui/*.c): palette, shared state and helpers. The public interface is ui.h.
//
// The screen has two parts. The scrollback is written once (commit) and never touched again; the live rows at the
// bottom (the input box, or the partial line and spinner of a running turn) are composed with lrow and redrawn in
// place with live_show. Text is measured in terminal columns: UTF-8, wide characters, escape sequences skipped.
#pragma once
#include "../ui.h"
#include <signal.h>
#include <stdint.h>

typedef lisa_call Call;

// Palette: 256 colours. The pipe output only uses BOLD, DIM and RESET.
#define RESET "\033[0m"
#define BOLD "\033[1m"
#define DIM "\033[2m"
#define ITAL "\033[3m"
#define UNDER "\033[4m"
#define ACCENT "\033[38;5;173m"
#define GREY "\033[38;5;246m"
#define FAINT "\033[38;5;241m"
#define OK "\033[38;5;114m"
#define BAD "\033[38;5;203m"
#define ICODE "\033[38;5;110m"
#define CODEBG "\033[48;5;235m\033[38;5;252m"
#define ADDBG "\033[48;5;22m\033[38;5;255m"
#define DELBG "\033[48;5;52m\033[38;5;255m"

// state shared by the files
extern int tty;
extern int interrupted;
extern int verbose;
extern int dirty;
extern int quit_now;
extern int in_code;
extern int first_line;
extern int blanks;
extern int at_blank;
extern int ctx_used;
extern volatile sig_atomic_t resized;
extern Buf O;
extern Buf typeahead;
extern Buf tbl;
extern double t_start;
extern double t_tool;
extern double last_ctrlc;
extern double last_tps;
extern long tok_start;
extern UiSetup S;
extern const Call *run_call;
extern Buf run_head;
extern long commits;               // writes to the scrollback so far (commit)
extern int Ln;                     // live rows composed since the last live_show
extern double pf_rate;
extern double dec_tok;
extern double dec_s;
extern double win_tok;
extern double win_s;
extern double dec_rate;
extern double last_pf_rate;

// term.c: output, live rows, scrollback, input bytes
int cols(void);
int lines(void);
void flush(void);
void lrow(const char *s);
void live_clear(void);
void live_show(int row, int col);
extern void (*header)(Buf *o, int W); // fixed rows at the top of the screen, or NULL
void scroll_end(void);             // back to the transcript's last rows
int rawbyte(int ms);               // a byte of input, not typed ahead (scroll keys taken out)
void commit(const char *s);
void block(void);
int getbyte(int ms);
int more_input(void);

// text.c: widths, fitting, wrapping, number formats
uint32_t u8dec(const char *s, size_t n, int *len);
int cp_w(uint32_t c);
size_t esc_len(const char *s, size_t n);
int str_w(const char *s, size_t n);
int strw(const char *s);
int fit(Buf *o, const char *s, size_t n, int max);
int fit_tail(Buf *o, const char *s, size_t n, int max);
void pad(Buf *o, int n);
void rule(Buf *o, const char *l, const char *r, int w);
void clean(Buf *o, const char *s, size_t n);
void wrap(Buf *o, const char *s, size_t n, int col, int width, int indent);
void kfmt(char *b, size_t n, long v);
void dfmt(char *b, size_t n, double s);
const char *rfmt(char *b, double v);

// markdown.c
void code_row(Buf *o, const char *s, size_t n, int W);
void render(Buf *o, const char *s, size_t n, const char *lead, int code);
void table_flush(void);
void md_commit(const char *s, size_t n);

// screens.c: collapsed content (ctrl+r) and the shortcut list
void fold_add(const char *title, const char *text, size_t n);
void folds_clear(void);
void folds_show(void);
// plan.c: the live checklist rows
void plan_rows(void);

// editor.c: the input box as live rows (also drawn under the spinner of a running turn)
typedef struct { int n, kind; size_t from; char item[8][192], desc[8][96]; } Pop;
int box_rows(const Buf *b, size_t cur, const Pop *pop, int sel, int help, int armed, int running, int *col);

enum { NKEYS = 10 };
extern const char *keys[NKEYS][2];
