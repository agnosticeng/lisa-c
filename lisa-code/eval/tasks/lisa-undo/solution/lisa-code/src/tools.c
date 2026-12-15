#include "tools.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

const char *tools_schema =
    "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read a text file. Lines come numbered.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},"
    "\"offset\":{\"type\":\"integer\",\"description\":\"first line, from 1\"},"
    "\"limit\":{\"type\":\"integer\",\"description\":\"line count, default 2000\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"write\",\"description\":\"Create or overwrite a file inside the project.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},"
    "\"required\":[\"path\",\"content\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"edit\",\"description\":\"Replace old_string by new_string in a file. "
    "old_string must occur exactly once unless replace_all is true; include enough context to make it unique.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"old_string\":{\"type\":\"string\"},"
    "\"new_string\":{\"type\":\"string\"},\"replace_all\":{\"type\":\"boolean\"}},\"required\":[\"path\",\"old_string\",\"new_string\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Run a shell command in the project directory "
    "(search with rg or grep, list with ls or find, build, test, git). Output is stdout and stderr, truncated when long. "
    "Processes it starts in the background are stopped when it ends, so start and query a server in one command.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},"
    "\"timeout\":{\"type\":\"integer\",\"description\":\"seconds, default 120\"}},\"required\":[\"command\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"task\",\"description\":\"Hand a self-contained task to a sub-agent that "
    "has the same tools and returns a short report. Several task calls in one message run in parallel. "
    "Sub-agents cannot start tasks themselves.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\"}},\"required\":[\"prompt\"]}}}\n";

static char root[PATH_MAX], wd[PATH_MAX], profile[8192], ro_profile[8192];
static long (*clip_save)(const char *, size_t);
void tools_on_clip(long (*save)(const char *, size_t)) { clip_save = save; }
static int sandboxed, nested;
int tools_nested(void) { return nested; }

const char *arg(const Call *c, const char *key) {
    for (int i = 0; i < c->n; i++) if (!strcmp(c->key[i], key)) return c->val[i];
    return NULL;
}

static void sb_add(char *prof, size_t cap, const char *dir) { // dir must not hold a '"'
    size_t l = strlen(prof);
    snprintf(prof + l, cap - l, "(allow file-write* (subpath \"%s\"))", dir);
}
static void sb_allow(const char *dir) {
    char r[PATH_MAX];
    if (realpath(dir, r)) sb_add(profile, sizeof profile, r);
}

// Tools' own caches, outside the project: written by builds and package managers in both modes.
static const char *const home_caches[] = {"Library/Caches", ".cache", ".cargo/registry", ".cargo/git", ".npm", "go/pkg/mod", NULL};

// Build output a check may write inside the project (read-only callers still compile and test).
static const char *const build_dirs[] = {"target", "build", "dist", "out", ".build", "node_modules", ".pytest_cache",
                                         ".zig-cache", "zig-cache", ".gradle", NULL};

void tools_init(const char *r, const char *w, const char *gitdir, const char *const *allow, int sandbox) {
    if (!realpath(r, root) || !realpath(w, wd)) die("cannot resolve %s", r);
    sandboxed = sandbox && access("/usr/bin/sandbox-exec", X_OK) == 0;
    // Inside a sandbox already (lisa-code run by lisa-code, a test harness): a second one cannot be applied, and every
    // command would fail. The outer sandbox still confines the commands, so they run under it alone.
    if (sandboxed && system("/usr/bin/sandbox-exec -p '(version 1)(allow default)' /usr/bin/true 2>/dev/null")) {
        sandboxed = 0;
        nested = 1;
    }
    const char *home = getenv("HOME") ? getenv("HOME") : "/nonexistent";
    snprintf(profile, sizeof profile, "(version 1)(allow default)(deny file-write*)(allow file-write* (subpath \"/dev\"))");
    snprintf(ro_profile, sizeof ro_profile, "%s", profile);
    sb_allow(root);
    if (gitdir) sb_allow(gitdir);
    const char *tmp[] = {"/private/tmp", "/private/var/folders", getenv("TMPDIR")};
    for (int i = 0; i < 3; i++) if (tmp[i]) { sb_allow(tmp[i]); sb_add(ro_profile, sizeof ro_profile, tmp[i]); }
    for (int i = 0; home_caches[i]; i++) {
        char d[PATH_MAX];
        snprintf(d, sizeof d, "%s/%s", home, home_caches[i]);
        sb_add(profile, sizeof profile, d);
        sb_add(ro_profile, sizeof ro_profile, d);
    }
    for (; allow && *allow; allow++) sb_allow(*allow);
    // read-only callers: temporary directories, tool caches and the project's build output (target/, __pycache__/...)
    for (int i = 0; build_dirs[i]; i++) {
        char d[PATH_MAX];
        snprintf(d, sizeof d, "%s/%s", root, build_dirs[i]);
        sb_add(ro_profile, sizeof ro_profile, d);
    }
    char re[2 * PATH_MAX] = {0}; // __pycache__ directories anywhere in the project
    for (const char *p = root; *p && strlen(re) < sizeof re - 4; p++) {
        if (strchr(".^$*+?()[]{}|\\", *p)) strncat(re, "\\", 2);
        strncat(re, p, 1);
    }
    size_t l = strlen(ro_profile);
    snprintf(ro_profile + l, sizeof ro_profile - l, "(allow file-write* (regex #\"^%s/(.*/)?__pycache__(/|$)\"))", re);
}

// Absolute, lexically normalized path of p (relative to wd); 0 if it does not stay inside root, symbolic links included.
static int resolve(const char *p, char *out) {
    char tmp[PATH_MAX * 2];
    snprintf(tmp, sizeof tmp, p[0] == '/' ? "%s" : "%s/%s", p[0] == '/' ? p : wd, p);
    char *seg[PATH_MAX / 2]; int n = 0;
    for (char *sv, *s = strtok_r(tmp, "/", &sv); s; s = strtok_r(NULL, "/", &sv)) {
        if (!strcmp(s, ".")) continue;
        if (!strcmp(s, "..")) { if (n) n--; continue; }
        seg[n++] = s;
    }
    out[0] = 0;
    for (int i = 0; i < n; i++) { strlcat(out, "/", PATH_MAX); strlcat(out, seg[i], PATH_MAX); }
    if (!n) strcpy(out, "/");
    size_t rl = strlen(root);
    if (strncmp(out, root, rl) || (out[rl] && out[rl] != '/')) return 0;
    // the deepest existing ancestor must resolve inside root too
    char anc[PATH_MAX], real[PATH_MAX];
    strlcpy(anc, out, sizeof anc);
    for (;;) {
        if (realpath(anc, real)) return !strncmp(real, root, rl) && (!real[rl] || real[rl] == '/');
        char *sl = strrchr(anc, '/');
        if (!sl || sl == anc) return 0;
        *sl = 0;
    }
}

// What each agent last saw of each file: its modification time when the agent last read or wrote it.
static struct Seen { char *path; int who; long long mt; int wrote; } *seen;
static int nseen, capseen;
static long long mtime(const char *path) {
    struct stat st;
    return stat(path, &st) ? -1 : (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec;
}
static struct Seen *seen_find(const char *path, int who) {
    char r[PATH_MAX];
    if (realpath(path, r)) path = r;
    for (int i = 0; i < nseen; i++) if (seen[i].who == who && !strcmp(seen[i].path, path)) return &seen[i];
    return NULL;
}
static void seen_set(const char *path, int who) {
    char r[PATH_MAX];
    if (realpath(path, r)) path = r;
    struct Seen *s = seen_find(path, who);
    if (!s) {
        if (nseen == capseen) { capseen = capseen ? 2 * capseen : 64; seen = realloc(seen, sizeof *seen * capseen); }
        s = &seen[nseen++]; s->path = xstrdup(path); s->who = who; s->wrote = 0;
    }
    s->mt = mtime(path);
}
static void seen_wrote(const char *path, int who) { seen_set(path, who); seen_find(path, who)->wrote = 1; }

void tools_seen(int who, const char *files) {
    char *l = xstrdup(files ? files : "");
    for (char *sv, *f = strtok_r(l, ", ", &sv); f; f = strtok_r(NULL, ", ", &sv)) {
        char full[PATH_MAX];
        if (resolve(f, full) && mtime(full) >= 0) seen_set(full, who);
    }
    free(l);
}
void tools_touched(int who, Buf *list, int clear) {
    size_t rl = strlen(root);
    for (int i = 0; i < nseen; i++) {
        if (seen[i].who != who || !seen[i].wrote) continue;
        if (list) bprintf(list, "%s%s", list->n ? "," : "", seen[i].path + rl + (seen[i].path[rl] == '/'));
        if (clear) seen[i].wrote = 0;
    }
}
// 1 when who may overwrite path; otherwise the reason goes to out.
static int may_write(const char *path, const char *shown, int who, Buf *out) {
    long long now = mtime(path);
    if (now < 0) return 1; // a new file
    struct Seen *s = seen_find(path, who);
    if (!s) { bprintf(out, "error: read %s before changing it", shown); return 0; }
    if (s->mt != now) { bprintf(out, "error: %s changed since you last read it (another agent or a command); read it again", shown); return 0; }
    return 1;
}

// Keep the head and tail of long output.
static void clip(Buf *out, const char *s, size_t n) {
    enum { HALF = 8000 };
    if (n <= 2 * HALF) { bput(out, s, n); return; }
    bput(out, s, HALF);
    long id = clip_save ? clip_save(s, n) : -1;
    if (id > 0) bprintf(out, "\n... [%zu bytes omitted; the whole output is scratch %ld] ...\n", n - 2 * HALF, id);
    else bprintf(out, "\n... [%zu bytes omitted] ...\n", n - 2 * HALF);
    bput(out, s + n - HALF, HALF);
}

static void t_read(const Call *c, Buf *out, Buf *note, int who) {
    const char *p = arg(c, "path"), *o = arg(c, "offset"), *l = arg(c, "limit");
    char full[PATH_MAX];
    snprintf(full, sizeof full, p[0] == '/' ? "%s" : "%s/%s", p[0] == '/' ? p : wd, p);
    size_t n;
    char *s = slurp(full, &n);
    if (!s) { bprintf(out, "error: cannot read %s: %s", p, strerror(errno)); return; }
    if (memchr(s, 0, n < 8192 ? n : 8192)) { bprintf(out, "%s is a binary file (%zu bytes)", p, n); free(s); return; }
    int from = o ? atoi(o) : 1, count = l ? atoi(l) : 2000, line = 1, shown = 0;
    if (from < 1) from = 1;
    Buf b = {0};
    for (char *q = s; *q && shown < count; line++) {
        char *e = strchr(q, '\n');
        size_t len = e ? (size_t)(e - q) : strlen(q);
        if (line >= from) { bprintf(&b, "%6d\t", line); bput(&b, q, len > 2000 ? 2000 : len); bputs(&b, "\n"); shown++; }
        q = e ? e + 1 : q + len;
    }
    seen_set(full, who);
    if (!b.n) bprintf(out, "%s: no lines from %d (the file has %d)", p, from, line - 1);
    else clip(out, b.p, b.n);
    bprintf(note, "read %s (%d lines)", p, shown);
    bfree(&b); free(s);
}

static int mkparents(char *path) {
    for (char *s = path + 1; (s = strchr(s, '/')); s++) {
        *s = 0;
        int r = mkdir(path, 0755);
        *s = '/';
        if (r && errno != EEXIST) return -1;
    }
    return 0;
}

static int save(const char *path, const char *s, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = fwrite(s, 1, n, f);
    return fclose(f) || w != n ? -1 : 0;
}

// Snapshots for /undo: the content of the files the agent changed, kept before the change, so a request's files can be
// put back to their state before it. One snapshot per file per request (the first change wins); /undo restores the last
// request's snapshots and forgets them.
typedef struct { char *path; Buf content; int existed; } Snap;
static Snap *snap;
static int nsnap, capsnap;
static int recording; // 1 while a request runs: write and edit record the file's content before they change it

void tools_record(int on) { recording = on; }

static void snap_add(const char *path, const char *content, size_t n) {
    for (int i = 0; i < nsnap; i++) if (!strcmp(snap[i].path, path)) return; // the first change of the request wins
    if (nsnap == capsnap) { capsnap = capsnap ? 2 * capsnap : 32; snap = realloc(snap, sizeof *snap * capsnap); }
    Snap *s = &snap[nsnap++];
    s->path = xstrdup(path);
    bput(&s->content, content, n);
    s->existed = !stat(path, &(struct stat){0});
}

// The files the last request changed, project-relative, comma-separated; 0 when there is nothing to undo.
int tools_undoable(Buf *list) {
    size_t rl = strlen(root);
    for (int i = 0; i < nsnap; i++) bprintf(list, "%s%s", list->n ? "," : "", snap[i].path + rl + (snap[i].path[rl] == '/'));
    return nsnap;
}

// Put the last request's files back: a file it changed is rewritten to its content before that request, a file it made
// is removed. Returns the number of files restored, or -1 when a write failed.
int tools_undo(void) {
    int n = 0;
    for (int i = 0; i < nsnap; i++) {
        if (snap[i].existed) {
            if (mkparents(snap[i].path) || save(snap[i].path, bstr(&snap[i].content), snap[i].content.n)) return -1;
        } else if (unlink(snap[i].path) && errno != ENOENT) return -1;
        n++;
    }
    free(snap); snap = NULL; nsnap = capsnap = 0;
    return n;
}
static void t_write(const Call *c, Buf *out, Buf *note, int who) {
    const char *p = arg(c, "path"), *s = arg(c, "content");
    char full[PATH_MAX];
    if (!resolve(p, full)) { bprintf(out, "error: %s is outside the project %s", p, root); return; }
    if (!may_write(full, p, who, out)) { bprintf(note, "write %s refused: %s", p, out->p + 7); return; }
    if (recording) { size_t old = 0; char *prev = slurp(full, &old); snap_add(full, prev ? prev : "", prev ? old : 0); free(prev); }
    if (mkparents(full) || save(full, s, strlen(s))) { bprintf(out, "error: cannot write %s: %s", p, strerror(errno)); return; }
    seen_wrote(full, who);
    int lines = 0;
    for (const char *q = s; *q; q++) lines += *q == '\n';
    bprintf(out, "wrote %s (%zu bytes)", p, strlen(s));
    bprintf(note, "write %s (%d lines)", p, lines);
}

static void t_edit(const Call *c, Buf *out, Buf *note, int who) {
    const char *p = arg(c, "path"), *old = arg(c, "old_string"), *new = arg(c, "new_string"), *all = arg(c, "replace_all");
    char full[PATH_MAX];
    if (!resolve(p, full)) { bprintf(out, "error: %s is outside the project %s", p, root); return; }
    if (!*old) { bputs(out, "error: old_string is empty; use write to create a file"); return; }
    if (!may_write(full, p, who, out)) { bprintf(note, "edit %s refused: %s", p, out->p + 7); return; }
    char *s = slurp(full, NULL);
    if (!s) { bprintf(out, "error: cannot read %s: %s", p, strerror(errno)); return; }
    int hits = 0, every = all && !strcmp(all, "true");
    size_t ol = strlen(old);
    for (char *q = s; (q = strstr(q, old)); q += ol) hits++;
    if (!hits || (hits > 1 && !every)) {
        if (hits) bprintf(out, "error: old_string occurs %d times in %s; add context or set replace_all", hits, p);
        else bprintf(out, "error: old_string not found in %s", p);
        bprintf(note, "edit %s failed", p);
        free(s); return;
    }
    Buf b = {0};
    char *q = s;
    for (char *m; (m = strstr(q, old)); q = m + ol) { bput(&b, q, m - q); bputs(&b, new); if (!every) { q = m + ol; break; } }
    bputs(&b, q);
    if (recording) snap_add(full, s, strlen(s));
    if (save(full, b.p, b.n)) bprintf(out, "error: cannot write %s: %s", p, strerror(errno));
    else { seen_wrote(full, who); bprintf(out, "edited %s (%d replacement%s)", p, hits, hits > 1 ? "s" : ""); bprintf(note, "edit %s", p); }
    bfree(&b); free(s);
}

// bash: the command runs in the background so that other agents keep decoding meanwhile.
static int bash_start(const Call *c, Buf *out, Job *j, int ro) {
    const char *cmd = arg(c, "command"), *t = arg(c, "timeout");
    int fd[2];
    if (pipe(fd)) { bprintf(out, "error: pipe: %s", strerror(errno)); return 0; }
    pid_t pid = fork();
    if (pid < 0) { bprintf(out, "error: fork: %s", strerror(errno)); close(fd[0]); close(fd[1]); return 0; }
    if (!pid) {
        setpgid(0, 0);
        int nul = open("/dev/null", O_RDONLY);
        dup2(nul, 0); dup2(fd[1], 1); dup2(fd[1], 2);
        close(fd[0]); close(fd[1]);
        if (chdir(wd)) _exit(126);
        if (sandboxed) execl("/usr/bin/sandbox-exec", "sandbox-exec", "-p", ro ? ro_profile : profile, "/bin/sh", "-c", cmd, (char *)NULL);
        else execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    close(fd[1]);
    fcntl(fd[0], F_SETFL, O_NONBLOCK);
    *j = (Job){.pid = pid, .fd = fd[0], .timeout = t && atoi(t) > 0 ? atoi(t) : 120};
    j->end = time(NULL) + j->timeout;
    return 1;
}

int job_read(Job *j) {
    char tmp[65536];
    for (;;) {
        ssize_t n = read(j->fd, tmp, sizeof tmp);
        if (n > 0) { if (j->out.n < (16 << 20)) bput(&j->out, tmp, n); continue; }
        if (n == 0 || errno != EAGAIN) return 1;
        break;
    }
    // the shell has exited, but something it started in the background still holds the output open: end it
    if (!j->exited && waitpid(j->pid, &j->st, WNOHANG) == j->pid) { j->exited = 1; killpg(j->pid, SIGKILL); return 1; }
    if (time(NULL) >= j->end) { j->killed = 1; killpg(j->pid, SIGKILL); return 1; }
    return 0;
}

// A failure the sandbox caused looks like any other permission error: say where it comes from, so the model does not
// spend turns probing it.
static void sandbox_note(Buf *out, const char *text, int rc) {
    if (!sandboxed || !rc) return;
    if (strstr(text, "sandbox_apply") || strstr(text, "sandbox-exec"))
        bputs(out, "\n[note: this command runs inside lisa-code's macOS sandbox, and sandboxes cannot be nested: a program "
              "that calls sandbox-exec itself fails here with \"Operation not permitted\". Retrying will not help. Test "
              "around it, or say in your report that it needs to run outside the sandbox.]");
    else if (strstr(text, "Operation not permitted") || strstr(text, "Read-only file system"))
        bprintf(out, "\n[note: commands run in a sandbox that allows writes only inside the project %s, its git "
                "directory, the temporary directories and the tools' caches. A write elsewhere fails with \"Operation not "
                "permitted\". Write inside the project or a temporary directory instead of retrying.]", root);
}

void job_done(Job *j, const Call *c, Buf *out, Buf *note) {
    close(j->fd);
    int st = j->st;
    if (!j->exited) waitpid(j->pid, &st, 0);
    killpg(j->pid, SIGKILL); // what the command left running in the background (servers, watchers) ends with it
    int rc = j->killed ? -1 : WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    clip(out, bstr(&j->out), j->out.n);
    sandbox_note(out, bstr(&j->out), rc);
    if (j->killed) bprintf(out, "\n[killed after %d s]", j->timeout);
    else if (rc) bprintf(out, "%s[exit status %d]", j->out.n ? "\n" : "", rc);
    else if (!j->out.n) bputs(out, "[no output]");
    const char *cmd = arg(c, "command"), *nl = strchr(cmd, '\n');
    bprintf(note, "bash %.*s%s%s", nl ? (int)(nl - cmd) : 100, cmd, nl || strlen(cmd) > 100 ? " ..." : "",
            rc ? " (failed)" : "");
    bfree(&j->out);
}

int tools_run(const char *cmd, int ro, int timeout, Buf *out) {
    char t[16];
    snprintf(t, sizeof t, "%d", timeout);
    Call c = {.name = "bash", .n = 2, .key = {"command", "timeout"}, .val = {(char *)cmd, t}};
    Job j;
    if (!bash_start(&c, out, &j, ro)) return -1;
    while (!job_read(&j)) { struct pollfd p = {j.fd, POLLIN, 0}; poll(&p, 1, 1000); }
    close(j.fd);
    int st = j.st;
    if (!j.exited) waitpid(j.pid, &st, 0);
    killpg(j.pid, SIGKILL);
    clip(out, bstr(&j.out), j.out.n);
    bfree(&j.out);
    return j.killed ? -1 : WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

int tool_start(const Call *c, Buf *out, Buf *note, Job *j, int who, int ro) {
    static const struct { const char *name, *need[3]; void (*fn)(const Call *, Buf *, Buf *, int); } T[] = {
        {"read", {"path"}, t_read},
        {"write", {"path", "content"}, t_write},
        {"edit", {"path", "old_string", "new_string"}, t_edit},
        {"bash", {"command"}, NULL},
    };
    for (size_t i = 0; i < sizeof T / sizeof *T; i++) {
        if (strcmp(c->name, T[i].name)) continue;
        for (int k = 0; k < 3 && T[i].need[k]; k++)
            if (!arg(c, T[i].need[k])) { bprintf(out, "error: %s needs the parameter %s", c->name, T[i].need[k]); bprintf(note, "%s: missing %s", c->name, T[i].need[k]); return 0; }
        if (ro && T[i].fn && T[i].fn != t_read) {
            bprintf(out, "error: %s is not available to you: you only read and check", c->name);
            bprintf(note, "%s refused (read-only)", c->name);
            return 0;
        }
        if (!T[i].fn) { if (bash_start(c, out, j, ro)) return 1; }
        else T[i].fn(c, out, note, who);
        if (!note->n) { const char *nl = strchr(bstr(out), '\n'); bprintf(note, "%s: %.*s", c->name, nl ? (int)(nl - out->p) : 160, bstr(out)); }
        return 0;
    }
    bprintf(out, "error: unknown tool %s", c->name);
    bprintf(note, "unknown tool %s", c->name);
    return 0;
}
