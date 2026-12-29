// lisa-core: the kernels' sources (src/kernels/amd, C++ for OpenCL) as the compiler gets them.
#pragma once
#include "../../core/util.h"
// Of a preprocessed file the kernel fn alone, which keeps its compile short, after its constants (CONSTANT_0...) and its
// groups' threads (GROUP_THREADS); NULL when the file does not define it. The caller frees it.
char *source_kernel(const char *unit, const char *fn, const unsigned *constants, int n, int threads);
// clang (21) compiles a lambda's captures by reference in C++ for OpenCL wrongly: the capture's field is a private pointer
// of 4 bytes, but the reference is stored in it as a generic one of 8, over the next field. The unoptimized LLVM text with
// those stores made private pointers' (a `store ptr` of alignment 4 is nothing else).
char *source_repair(const char *ll);
