#include "tools.h"
#include <ctype.h>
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
#ifdef __linux__
#include <linux/landlock.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#define st_mtimespec st_mtim
#endif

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

static char root[PATH_MAX], wd[PATH_MAX], profile[8192];
static int sandboxed, nested;
int tools_nested(void) { return nested; }

static char box[128], box_at[PATH_MAX]; // --container: "" without
int tools_container(const char *spec) {
    return sscanf(spec, "%127[^:]:%1023s", box, box_at) == 2 && box_at[0] == '/' && box_at[1];
}
const char *tools_at(void) { return box[0] ? box_at : wd; }
// The path on this side of p, a path as the model gives it; NULL for one that only the container has.
static const char *local(const char *p, char *out) {
    size_t l = strlen(box_at);
    if (p[0] != '/') snprintf(out, PATH_MAX, "%s/%s", wd, p);
    else if (!box[0]) snprintf(out, PATH_MAX, "%s", p);
    else if (!strncmp(p, box_at, l) && (!p[l] || p[l] == '/')) snprintf(out, PATH_MAX, "%s%s", root, p + l);
    else return NULL;
    return out;
}

const char *arg(const Call *c, const char *key) {
    for (int i = 0; i < c->n; i++) if (!strcmp(c->key[i], key)) return c->val[i];
    return NULL;
}

#ifdef __linux__
// The sandbox is Landlock's: the command gives up, for itself and all it starts, every way to create, change or remove a file
// but below these directories. It does not cover a file's mode, owner and times, nor what a service outside does for the command.
static char *writable[64]; static int nwritable;
static void sb_allow(const char *dir) {
    char r[PATH_MAX];
    if (nwritable == 64) die("too many --allow directories");
    if (realpath(dir, r)) writable[nwritable++] = strdup(r); // one that does not exist has nothing to write below it
}
static long landlock_version(void) { return syscall(SYS_landlock_create_ruleset, NULL, 0, LANDLOCK_CREATE_RULESET_VERSION); }
static int confine(void) { // the calling process; 0 when done
    uint64_t rights = LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_REMOVE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE | LANDLOCK_ACCESS_FS_MAKE_CHAR |
                      LANDLOCK_ACCESS_FS_MAKE_DIR | LANDLOCK_ACCESS_FS_MAKE_REG | LANDLOCK_ACCESS_FS_MAKE_SOCK | LANDLOCK_ACCESS_FS_MAKE_FIFO |
                      LANDLOCK_ACCESS_FS_MAKE_BLOCK | LANDLOCK_ACCESS_FS_MAKE_SYM | LANDLOCK_ACCESS_FS_REFER | LANDLOCK_ACCESS_FS_TRUNCATE;
    struct landlock_ruleset_attr set = {.handled_access_fs = rights};
    const int fd = (int)syscall(SYS_landlock_create_ruleset, &set, sizeof set.handled_access_fs, 0);
    if (fd < 0) return -1;
    for (int i = 0; i < nwritable; i++) {
        struct landlock_path_beneath_attr at = {.allowed_access = rights, .parent_fd = open(writable[i], O_PATH | O_DIRECTORY | O_CLOEXEC)};
        if (at.parent_fd < 0) continue;
        const long r = syscall(SYS_landlock_add_rule, fd, LANDLOCK_RULE_PATH_BENEATH, &at, 0);
        close(at.parent_fd);
        if (r) return -1;
    }
    const int bad = prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || syscall(SYS_landlock_restrict_self, fd, 0);
    close(fd);
    return bad ? -1 : 0;
}
#else
static void sb_allow(const char *dir) { // dir must not hold a '"'
    char r[PATH_MAX];
    size_t l = strlen(profile);
    snprintf(profile + l, sizeof profile - l, "(allow file-write* (subpath \"%s\"))", realpath(dir, r) ? r : dir);
}
#endif

// Tools' own caches, outside the project: written by builds and package managers.
static const char *const home_caches[] = {"Library/Caches", ".cache", ".cargo/registry", ".cargo/git", ".npm", "go/pkg/mod", NULL};

void tools_init(const char *r, const char *w, const char *gitdir, const char *const *allow, int sandbox) {
    if (!realpath(r, root) || !realpath(w, wd)) die("cannot resolve %s", r);
#ifdef __linux__
    sandboxed = sandbox;
    if (sandbox && landlock_version() < 3) die("this Linux cannot confine commands to the project (Landlock, in kernels from 6.2); --no-sandbox runs them unconfined");
    sb_allow("/dev"); sb_allow("/tmp"); sb_allow("/var/tmp");
#else
    sandboxed = sandbox && access("/usr/bin/sandbox-exec", X_OK) == 0;
    // Inside a sandbox already (lisa-code run by lisa-code, a test harness): a second one cannot be applied, and every
    // command would fail. The outer sandbox still confines the commands, so they run under it alone.
    if (sandboxed && system("/usr/bin/sandbox-exec -p '(version 1)(allow default)' /usr/bin/true 2>/dev/null")) {
        sandboxed = 0;
        nested = 1;
    }
#endif
    const char *home = getenv("HOME") ? getenv("HOME") : "/nonexistent";
    snprintf(profile, sizeof profile, "(version 1)(allow default)(deny file-write*)(allow file-write* (subpath \"/dev\"))"); // macOS
    sb_allow(root);
    if (gitdir) sb_allow(gitdir);
    const char *tmp[] = {"/private/tmp", "/private/var/folders", getenv("TMPDIR")};
    for (int i = 0; i < 3; i++) if (tmp[i]) sb_allow(tmp[i]);
    for (int i = 0; home_caches[i]; i++) {
        char d[PATH_MAX];
        snprintf(d, sizeof d, "%s/%s", home, home_caches[i]);
        sb_allow(d);
    }
    for (; allow && *allow; allow++) sb_allow(*allow);
}

// Absolute, lexically normalized path of p (relative to wd); 0 if it does not stay inside root, symbolic links included.
static int resolve(const char *p, char *out) {
    char tmp[PATH_MAX];
    if (!local(p, tmp)) return 0;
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
void tools_touched(int who, Buf *list) {
    size_t rl = strlen(root);
    for (int i = 0; i < nseen; i++) {
        if (seen[i].who != who || !seen[i].wrote) continue;
        if (list) bprintf(list, "%s%s", list->n ? "," : "", seen[i].path + rl + (seen[i].path[rl] == '/'));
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
    bprintf(out, "\n... [%zu bytes omitted] ...\n", n - 2 * HALF);
    bput(out, s + n - HALF, HALF);
}

// A file that only the container has.
static char *box_read(const char *p, size_t *n) {
    Buf c = {0}, o = {0};
    bprintf(&c, "docker exec %s cat -- ", box); shquote(&c, p); bputs(&c, " 2>/dev/null");
    FILE *f = popen(c.p, "r");
    bfree(&c);
    char tmp[65536];
    for (size_t r; f && (r = fread(tmp, 1, sizeof tmp, f)) > 0; ) if (o.n < (16 << 20)) bput(&o, tmp, r);
    if (!f || pclose(f)) { bfree(&o); errno = ENOENT; return NULL; }
    *n = o.n;
    return o.p ? o.p : xstrdup("");
}

static void t_read(const Call *c, Buf *out, Buf *note, int who) {
    const char *p = arg(c, "path"), *o = arg(c, "offset"), *l = arg(c, "limit");
    char full[PATH_MAX];
    size_t n;
    char *s;
    if (local(p, full)) s = slurp(full, &n);
    else { snprintf(full, sizeof full, "%s", p); s = box_read(p, &n); }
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

static void t_write(const Call *c, Buf *out, Buf *note, int who) {
    const char *p = arg(c, "path"), *s = arg(c, "content");
    char full[PATH_MAX];
    if (!resolve(p, full)) { bprintf(out, "error: %s is outside the project %s%s", p, tools_at(), box[0] ? "; change it with bash" : ""); return; }
    if (!may_write(full, p, who, out)) { bprintf(note, "write %s refused: %s", p, out->p + 7); return; }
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
    if (!resolve(p, full)) { bprintf(out, "error: %s is outside the project %s%s", p, tools_at(), box[0] ? "; change it with bash" : ""); return; }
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
    if (save(full, b.p, b.n)) bprintf(out, "error: cannot write %s: %s", p, strerror(errno));
    else { seen_wrote(full, who); bprintf(out, "edited %s (%d replacement%s)", p, hits, hits > 1 ? "s" : ""); bprintf(note, "edit %s", p); }
    bfree(&b); free(s);
}

static void box_exec(const char *cmd, int secs) { // timeout(1): ending docker exec would leave the command running
    char t[16];
    snprintf(t, sizeof t, "%d", secs);
    execlp("docker", "docker", "exec", "-w", box_at, box, "timeout", "-k", "2", t, "bash", "-c", cmd, (char *)NULL);
}

// bash: the command runs in the background so that other agents keep decoding meanwhile.
static int bash_start(const Call *c, Buf *out, Job *j) {
    const char *cmd = arg(c, "command"), *t = arg(c, "timeout");
    int fd[2], secs = t && atoi(t) > 0 ? atoi(t) : 120;
    if (pipe(fd)) { bprintf(out, "error: pipe: %s", strerror(errno)); return 0; }
    pid_t pid = fork();
    if (pid < 0) { bprintf(out, "error: fork: %s", strerror(errno)); close(fd[0]); close(fd[1]); return 0; }
    if (!pid) {
        setpgid(0, 0);
        int nul = open("/dev/null", O_RDONLY);
        dup2(nul, 0); dup2(fd[1], 1); dup2(fd[1], 2);
        close(fd[0]); close(fd[1]);
        if (box[0]) { box_exec(cmd, secs); _exit(127); }
        if (chdir(wd)) _exit(126);
#ifdef __linux__
        if (sandboxed && confine()) { fputs("lisa-code: the command could not be confined to the project, and did not run\n", stderr); _exit(126); }
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
#else
        if (sandboxed) execl("/usr/bin/sandbox-exec", "sandbox-exec", "-p", profile, "/bin/sh", "-c", cmd, (char *)NULL);
        else execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
#endif
        _exit(127);
    }
    close(fd[1]);
    fcntl(fd[0], F_SETFL, O_NONBLOCK);
    *j = (Job){.pid = pid, .fd = fd[0], .timeout = secs};
    j->end = time(NULL) + j->timeout + (box[0] ? 10 : 0);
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
#ifdef __linux__
    const char *denied = "Permission denied";
#else
    const char *denied = "Operation not permitted";
#endif
    if (strstr(text, "sandbox_apply") || strstr(text, "sandbox-exec"))
        bputs(out, "\n[note: this command runs inside lisa-code's macOS sandbox, and sandboxes cannot be nested: a program "
              "that calls sandbox-exec itself fails here with \"Operation not permitted\". Retrying will not help. Test "
              "around it, or say in your report that it needs to run outside the sandbox.]");
    else if (strstr(text, denied) || strstr(text, "Read-only file system"))
        bprintf(out, "\n[note: commands run in a sandbox that allows writes only inside the project %s, its git "
                "directory, the temporary directories and the tools' caches. A write elsewhere fails with \"%s\". "
                "Write inside the project or a temporary directory instead of retrying.]", root, denied);
}

void job_done(Job *j, const Call *c, Buf *out, Buf *note) {
    close(j->fd);
    int st = j->st;
    if (!j->exited) waitpid(j->pid, &st, 0);
    killpg(j->pid, SIGKILL); // what the command left running in the background (servers, watchers) ends with it
    if (box[0] && WIFEXITED(st) && (WEXITSTATUS(st) == 124 || WEXITSTATUS(st) == 137)) j->killed = 1;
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

int tool_start(const Call *c, Buf *out, Buf *note, Job *j, int who) {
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
        if (!T[i].fn) { if (bash_start(c, out, j)) return 1; }
        else T[i].fn(c, out, note, who);
        if (!note->n) { const char *nl = strchr(bstr(out), '\n'); bprintf(note, "%s: %.*s", c->name, nl ? (int)(nl - out->p) : 160, bstr(out)); }
        return 0;
    }
    bprintf(out, "error: unknown tool %s", c->name);
    bprintf(note, "unknown tool %s", c->name);
    return 0;
}
