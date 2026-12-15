// A growable string builder.
#ifndef SB_H
#define SB_H
#include <stddef.h>
typedef struct { char *buf; size_t len, cap; } Sb;
void sb_init(Sb *s);
void sb_append(Sb *s, const char *text);
void sb_appendf_int(Sb *s, long v);           // decimal
void sb_join(Sb *s, const char **parts, size_t n, const char *sep);
char *sb_take(Sb *s);                          // the string, owned by the caller; s is empty again
void sb_free(Sb *s);
#endif
