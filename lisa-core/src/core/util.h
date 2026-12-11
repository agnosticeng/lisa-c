// lisa-core: shared helpers.
#pragma once
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Fatal errors: the message goes to die_msg; with die_jmp set (the library's lisa_load) die returns there, otherwise
// the message is printed and the process exits.
extern jmp_buf *die_jmp;
extern char die_msg[256];
static inline void die(const char *f, ...) {
    va_list v; va_start(v, f); vsnprintf(die_msg, sizeof die_msg, f, v); va_end(v);
    if (die_jmp) longjmp(*die_jmp, 1);
    fprintf(stderr, "%s\n", die_msg); exit(1);
}
static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
