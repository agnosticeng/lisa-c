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

// Fatal errors: the message goes to fatal_msg; with fatal_jmp set (the library's lisa_load) fatal returns there, otherwise
// the message is printed and the process exits.
extern jmp_buf *fatal_jmp;
extern char fatal_msg[256];
_Noreturn void fatal(const char *f, ...);
static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
