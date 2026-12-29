// lisa-code tools: read, write, edit, bash. Writes stay inside the project root: write and edit check every path,
// and bash runs under a sandbox (macOS: sandbox-exec; Linux: Landlock) that only allows writing to the root, the repository's git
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
int tool_start(const Call *c, Buf *out, Buf *note, Job *j, int who);
void tools_touched(int who, Buf *list); // the files who wrote or edited, comma-separated
int job_read(Job *j); // read what is available without blocking; 1 when the command has ended or timed out
void job_done(Job *j, const Call *c, Buf *out, Buf *note);
// Commands run in a running Docker container, where the project (mounted there) is at the directory at; its files are
// read and written from here. spec: name:/at. 0 when it is malformed.
int tools_container(const char *spec);
const char *tools_at(void); // the project's directory as commands see it
int tools_nested(void); // 1 when lisa-code already runs inside a sandbox: its commands run under that one
