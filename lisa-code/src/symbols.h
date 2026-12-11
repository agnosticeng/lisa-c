// lisa-code: definitions in a source file and their line ranges, for the store's code index.
#pragma once
#include <stdlib.h>

typedef struct { char name[128], kind[16], parent[128]; int start, end; } Sym; // lines from 1, end inclusive

// The definitions of text (the content of path; its extension picks the language); at most max. 0 for other files.
int symbols_extract(const char *path, const char *text, Sym *out, int max);
