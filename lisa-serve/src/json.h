// lisa serve's JSON: a small parser that keeps each value's raw text, and string escaping.
#pragma once
#include "util.h"
#include <stddef.h>

enum { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ };
typedef struct J { int t; double n; char *s, *key; const char *raw; size_t rawn; struct J *kid, *next; } J;

J *jparse(const char **p, int depth); // NULL when the text is not JSON; *p is left after the value
void jfree(J *j);
void jskip(const char **p);           // whitespace
J *jget(const J *o, const char *k);   // member k of object o, NULL when absent
const char *jstr(const J *o, const char *k);
double jnum(const J *o, const char *k, double d); // numbers and booleans; d when absent
void jesc(Buf *b, const char *s, size_t n);       // escaped for a JSON string, bytes as they are
void jesc_text(Buf *b, const char *s, size_t n);  // the same, with invalid UTF-8 as U+FFFD (token pieces)
void jq(Buf *b, const char *s);                   // a quoted JSON string
