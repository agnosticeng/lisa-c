// lisa-code tools: read, write, edit, bash. Writes stay inside the project root: write and edit check every path,
// and bash runs under a macOS sandbox profile that only allows writing to the root, the repository's git
// directory, temporary directories and the extra directories given with --allow.
#pragma once
#include "util.h"
#include <lisa.h>

typedef lisa_call Call;

extern const char *tools_schema; // one JSON function schema per line, for the system prompt

// root: directory writes are confined to; wd: where relative paths and commands start (inside root);
// gitdir: the repository's common git directory or NULL; allow: extra writable directories (NULL-terminated).
void tools_init(const char *root, const char *wd, const char *gitdir, const char *const *allow, int sandbox);
const char *arg(const Call *c, const char *key); // NULL when absent
// Start a tool call. Returns 0 when it is done: the result text for the model is in out, a one-line summary for the
// terminal in note. Returns 1 when it started a command in j (bash): call job_read whenever j->fd is readable or
// once a second, and job_done when job_read returns 1.
typedef struct { int pid, fd, timeout, killed, exited, st; long end; Buf out; } Job;
// who: the calling agent (its session id). write and edit refuse an existing file that this agent has not read, or
// that changed after it last read or wrote it (another agent, or a command), so parallel agents never overwrite each
// other's work unseen.
// ro: a read-only caller: write and edit are refused, and bash runs under a profile that cannot write to the project.
int tool_start(const Call *c, Buf *out, Buf *note, Job *j, int who, int ro);
void tools_touched(int who, Buf *list, int clear);
void tools_seen(int who, const char *files); // who has these files' current content (comma-separated, project paths) // the files who wrote or edited, comma-separated; clear forgets them
void tools_on_clip(long (*save)(const char *text, size_t n)); // keep clipped output; its id is shown to the model
// /undo: while a request runs (recording), write and edit keep each file's content before their change; tools_undo puts
// the last request's files back (a file it made is removed) and forgets them.
void tools_record(int on);
int tools_undoable(Buf *list); // the last request's changed files, comma-separated; 0 when there is nothing to undo
int tools_undo(void);          // files restored, or -1 when a write failed
int tools_run(const char *cmd, int ro, int timeout, Buf *out);   // run a command to completion in the sandbox; exit status
int job_read(Job *j); // read what is available without blocking; 1 when the command has ended or timed out
void job_done(Job *j, const Call *c, Buf *out, Buf *note);
int tools_nested(void); // 1 when lisa-code already runs inside a sandbox: its commands run under that one
