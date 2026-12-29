// lisa-core: the kernels' machine code.
#pragma once
#include "../../core/util.h"
// The code object of the kernel `key`, "name constants.../threads": the program's own (tools/hsapack.c), else one that clang
// compiles, kept in ~/.cache/lisa. It lives as long as the program.
const char *kernel_code(const char *key, size_t *size);
// For tools/hsapack.c. The preprocessed files, their number in *n; the name of a kernel's code: a hash of its source and flags.
char *const *kernel_units(int *n);
uint64_t kernel_name(const char *key);
