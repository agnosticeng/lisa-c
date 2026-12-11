// lisa-code smart mode: each user message becomes a validated intent, a plan of atomic tasks, and per task a builder
// loop and a verifier loop, each on a fresh context compiled from the store. See docs/store.md.
#pragma once
#include "util.h"

extern const char *flow_practices; // the constant prior at the top of every loop
// root: the worktree; repo: the main checkout (its .lisa/practices.md is read); retries: builder retries per task;
// interactive: the user validates intents in the terminal (else they are validated automatically).
void flow_init(const char *root, int retries, int interactive);
void flow_request(const char *message); // handle one user message, committing each verified task

// A verifier loop over the worktree's uncommitted changes against a request (classic mode with --verify).
// 1 when it passes; otherwise reason says what to change.
int flow_check(const char *request, const char *report, Buf *reason);
