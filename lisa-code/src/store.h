// lisa-code smart mode: the memory store, one SQLite file per repository in its common git directory.
// Memory (intents, criteria, features, tasks, actions, facts, gates) is written only by gates; the code index
// (commits, hunks, blame, symbols, trees) is derived from git and rebuilt on demand. See docs/store.md.
#pragma once
#include "tools.h"
#include <sqlite3.h>

int store_open(const char *gitdir, const char *worktree); // 0 on success
void store_sync(void);         // index the commits reachable from HEAD and the worktree's tree
extern const char *store_schema; // the store tools' schemas, one JSON function schema per line
int store_tool(const Call *c, Buf *out, Buf *note); // 1 when c is a store tool (its answer is in out)
long store_scratch(const char *text, size_t n);     // keep a clipped tool output for the scratch tool; its id

// SQL helpers. types gives one letter per bound argument: i (long), t (const char *, NULL binds null), d (double).
sqlite3_stmt *sq(const char *sql, const char *types, ...); // a prepared statement to step and finalize
long sx(const char *sql, const char *types, ...);          // run; the last inserted rowid
long si(const char *sql, const char *types, ...);          // the first column of the first row; -1 when none
char *ss(const char *sql, const char *types, ...);         // the same as text (malloc'd), NULL when none
const char *col(sqlite3_stmt *st, int i);                  // column i as text, "" for null

// Answers of the store tools, also used to compile contexts.
void store_facts(Buf *out, long intent, const char *paths); // facts in force: global ones, the intent's, the paths'
void store_feature_code(Buf *out, long feature);            // a feature's current code: file: symbol (lines)
void store_history(Buf *out, const char *paths);            // verified actions and commits on these paths, co-changes
long store_gate(const char *kind, const char *verdict, const char *by, const char *detail);
