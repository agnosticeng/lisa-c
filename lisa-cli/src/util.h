// Shared by the lisa commands code and serve: growable byte buffers and small helpers.
#pragma once
#include <stdarg.h>
#include <stddef.h>

typedef struct { char *p; size_t n, cap; } Buf; // p is always NUL-terminated once anything was added

void bput(Buf *b, const char *s, size_t n);
void bputs(Buf *b, const char *s);
void bprintf(Buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void bfree(Buf *b);
const char *bstr(Buf *b); // "" when empty

void die(const char *fmt, ...) __attribute__((format(printf, 1, 2), noreturn));
char *xstrdup(const char *s);
char *slurp(const char *path, size_t *len); // whole file, NUL-terminated; NULL on error
void shquote(Buf *b, const char *s);       // s single-quoted for /bin/sh
char *run_cmd(const char *cmd);            // run a command (not sandboxed): its output without the final newlines, NULL on failure
char *git_in(const char *dir, const char *args); // git -C dir args, stderr discarded; as run_cmd
double now(void);                          // monotonic seconds
