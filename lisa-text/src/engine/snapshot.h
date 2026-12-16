// lisa-text: a session's state, or the one a prompt forward captured in slot cap - 1 (cap 0: none), for its first len
// tokens as a cached state (snapshot.c).
#pragma once
#include <stddef.h>
int stash(int s, int cap, int len, void **data, size_t *bytes);
