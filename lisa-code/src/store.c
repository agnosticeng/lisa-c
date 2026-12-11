// The smart mode's store: schema, SQL helpers, the git-derived code index and the read-only store tools.
#include "store.h"
#include "symbols.h"
#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static sqlite3 *db;
static char wt[PATH_MAX];

static const char *schema_sql =
    "create table if not exists gate (id integer primary key, ts int, kind text, verdict text, by text, detail text);"
    "create table if not exists intent (id int, rev int, ts int, title text, goal text, constraints text, status text,"
    "  origin text, confidence real, source text, gate int, primary key (id, rev));"
    "create table if not exists criterion (intent int, n int, rev int, text text, check_cmd text, status text, gate int,"
    "  primary key (intent, n, rev));"
    "create table if not exists feature (id int, rev int, ts int, name text, summary text, status text, gate int,"
    "  primary key (id, rev));"
    "create table if not exists intent_feature (intent int, feature int, effect text, gate int);"
    "create table if not exists feature_code (feature int, path text, symbol text, origin text, gate int);"
    "create table if not exists task (id integer primary key, intent int, intent_rev int, ts int, text text, files text,"
    "  criteria text, status text);"
    "create table if not exists action (id integer primary key, ts int, task int, intent int, input text, output text,"
    "  commit_id text, check_kind text, check_detail text, gate int, invalid_by int);"
    "create table if not exists fact (id integer primary key, ts int, kind text, text text, path text, symbol text,"
    "  intent int, feature int, gate int, invalid_by int);"
    "create table if not exists commit_ (id text primary key, ts int, subject text, body text, intent int);"
    "create table if not exists hunk (commit_id text, path text, old_start int, old_n int, new_start int, new_n int);"
    "create index if not exists hunk_path on hunk (path);"
    "create index if not exists hunk_commit on hunk (commit_id);"
    "create table if not exists blame (blob text, start int, n int, commit_id text, primary key (blob, start));"
    "create table if not exists blame_done (blob text primary key);"
    "create table if not exists symbol (blob text, name text, kind text, start int, end int, parent text);"
    "create index if not exists symbol_blob on symbol (blob);"
    "create table if not exists symbol_done (blob text primary key);"
    "create table if not exists tree (worktree text, path text, blob text, primary key (worktree, path));"
    "create virtual table if not exists search using fts5(kind, ref, title, body);"
    "create table if not exists scratch (id integer primary key, body blob);"
    "create view if not exists intent_now as select * from intent i where rev = (select max(rev) from intent where id = i.id);"
    "drop view if exists criterion_now;" // a revision removes the criteria it does not restate
    "create view criterion_now as select * from criterion c"
    "  where rev = (select max(rev) from criterion where intent = c.intent and n = c.n) and status != 'removed';"
    "create view if not exists feature_now as select * from feature f where rev = (select max(rev) from feature where id = f.id);";

// ── SQL helpers ─────────────────────────────────────────────────────────────────────────────────

static sqlite3_stmt *vprep(const char *sql, const char *types, va_list ap) {
    sqlite3_stmt *st;
    if (sqlite3_prepare_v2(db, sql, -1, &st, NULL)) die("store: %s\n  in %s", sqlite3_errmsg(db), sql);
    for (int i = 0; types && types[i]; i++) {
        if (types[i] == 'i') sqlite3_bind_int64(st, i + 1, va_arg(ap, long));
        else if (types[i] == 'd') sqlite3_bind_double(st, i + 1, va_arg(ap, double));
        else { const char *s = va_arg(ap, const char *); if (s) sqlite3_bind_text(st, i + 1, s, -1, SQLITE_TRANSIENT); }
    }
    return st;
}
sqlite3_stmt *sq(const char *sql, const char *types, ...) {
    va_list ap; va_start(ap, types);
    sqlite3_stmt *st = vprep(sql, types, ap);
    va_end(ap);
    return st;
}
long sx(const char *sql, const char *types, ...) {
    va_list ap; va_start(ap, types);
    sqlite3_stmt *st = vprep(sql, types, ap);
    va_end(ap);
    int r;
    while ((r = sqlite3_step(st)) == SQLITE_ROW) {}
    if (r != SQLITE_DONE) die("store: %s\n  in %s", sqlite3_errmsg(db), sql);
    sqlite3_finalize(st);
    return sqlite3_last_insert_rowid(db);
}
long si(const char *sql, const char *types, ...) {
    va_list ap; va_start(ap, types);
    sqlite3_stmt *st = vprep(sql, types, ap);
    va_end(ap);
    long v = sqlite3_step(st) == SQLITE_ROW && sqlite3_column_type(st, 0) != SQLITE_NULL ? sqlite3_column_int64(st, 0) : -1;
    sqlite3_finalize(st);
    return v;
}
char *ss(const char *sql, const char *types, ...) {
    va_list ap; va_start(ap, types);
    sqlite3_stmt *st = vprep(sql, types, ap);
    va_end(ap);
    char *v = sqlite3_step(st) == SQLITE_ROW && sqlite3_column_type(st, 0) != SQLITE_NULL ? xstrdup(col(st, 0)) : NULL;
    sqlite3_finalize(st);
    return v;
}
const char *col(sqlite3_stmt *st, int i) { const char *s = (const char *)sqlite3_column_text(st, i); return s ? s : ""; }

int store_open(const char *gitdir, const char *worktree) {
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/lisa", gitdir);
    mkdir(path, 0755);
    strlcat(path, "/store.db", sizeof path);
    if (sqlite3_open(path, &db)) return -1;
    sqlite3_busy_timeout(db, 5000);
    char *err = NULL;
    if (sqlite3_exec(db, "pragma journal_mode=wal;", NULL, NULL, &err) ||
        sqlite3_exec(db, schema_sql, NULL, NULL, &err)) {
        fprintf(stderr, "lisa-code: store: %s\n", err);
        return -1;
    }
    snprintf(wt, sizeof wt, "%s", worktree);
    return 0;
}

long store_gate(const char *kind, const char *verdict, const char *by, const char *detail) {
    return sx("insert into gate (ts, kind, verdict, by, detail) values (?, ?, ?, ?, ?)", "itttt", (long)time(NULL), kind,
              verdict, by, detail);
}

long store_scratch(const char *text, size_t n) {
    if (!db) return -1;
    sqlite3_stmt *st = sq("insert into scratch (body) values (?)", NULL);
    sqlite3_bind_text(st, 1, text, (int)n, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_finalize(st);
    return sqlite3_last_insert_rowid(db);
}

// ── code index ──────────────────────────────────────────────────────────────────────────────────

static void index_symbols(const char *path, const char *blob) {
    if (si("select 1 from symbol_done where blob = ?", "t", blob) == 1) return;
    Buf c = {0};
    bprintf(&c, "cat-file blob %s", blob);
    char *text = git_in(wt, c.p);
    bfree(&c);
    static Sym s[4096];
    int n = text && strlen(text) < (1 << 20) ? symbols_extract(path, text, s, 4096) : 0;
    for (int i = 0; i < n; i++)
        sx("insert into symbol values (?, ?, ?, ?, ?, ?)", "tttiit", blob, s[i].name, s[i].kind, (long)s[i].start,
           (long)s[i].end, s[i].parent[0] ? s[i].parent : NULL);
    sx("insert or ignore into symbol_done values (?)", "t", blob);
    free(text);
}

void store_sync(void) {
    if (!db) return;
    sx("savepoint sync", NULL); // nested in a request's own transaction
    // commits not indexed yet, with their -U0 hunks
    char *revs = git_in(wt, "rev-list --max-count=2000 HEAD");
    Buf todo = {0};
    for (char *r = revs, *e; r && *r; r = e ? e + 1 : r + strlen(r)) {
        e = strchr(r, '\n');
        if (e) *e = 0;
        if (si("select 1 from commit_ where id = ?", "t", r) != 1) bprintf(&todo, " %s", r);
    }
    free(revs);
    if (todo.n) {
        Buf c = {0};
        bputs(&c, "show -U0 --no-color --no-renames ");
        shquote(&c, "--format=%x01%H%x1f%ct%x1f%s%x1f%(trailers:key=Lisa-Intent,valueonly,separator=%x20)%x1f%b%x02");
        bputs(&c, todo.p);
        char *log = git_in(wt, c.p);
        bfree(&c);
        char id[64] = "", path[PATH_MAX] = "";
        for (char *l = log, *e; l && *l; l = e ? e + 1 : l + strlen(l)) {
            if (*l == 1) { // a commit header: id, time, subject, intent, body
                char *end = strchr(l, 2);
                if (!end) break;
                *end = 0;
                char *f[5] = {l + 1}, *p = l + 1;
                for (int k = 1; k < 5 && (p = strchr(p, 0x1f)); k++) { *p++ = 0; f[k] = p; }
                if (!f[4]) break;
                snprintf(id, sizeof id, "%s", f[0]);
                long intent = atol(f[3]);
                if (intent > 0) sx("insert or ignore into commit_ values (?, ?, ?, null, ?)", "titi", id, atol(f[1]), f[2], intent);
                else { // no intent: the message is what is known about why, so it is kept and searchable
                    char *b = f[4];
                    size_t bn = strlen(b);
                    while (bn && isspace((unsigned char)b[bn - 1])) b[--bn] = 0;
                    if (bn > 2000) b[bn = 2000] = 0;
                    sx("insert or ignore into commit_ values (?, ?, ?, ?, null)", "titt", id, atol(f[1]), f[2], bn ? b : NULL);
                    char ref[16];
                    snprintf(ref, sizeof ref, "%.8s", id);
                    sx("insert into search values ('commit', ?, ?, ?)", "ttt", ref, f[2], bn ? b : f[2]);
                }
                e = strchr(end + 1, '\n');
                continue;
            }
            e = strchr(l, '\n');
            if (e) *e = 0;
            if (!strncmp(l, "--- a/", 6)) snprintf(path, sizeof path, "%s", l + 6);
            else if (!strncmp(l, "+++ b/", 6)) snprintf(path, sizeof path, "%s", l + 6);
            else if (!strncmp(l, "@@ -", 4) && id[0] && path[0]) {
                long os = 0, on = 1, ns = 0, nn = 1;
                char *p = l + 4;
                os = strtol(p, &p, 10); if (*p == ',') on = strtol(p + 1, &p, 10);
                if ((p = strchr(p, '+'))) { ns = strtol(p + 1, &p, 10); if (*p == ',') nn = strtol(p + 1, &p, 10); }
                sx("insert into hunk values (?, ?, ?, ?, ?, ?)", "ttiiii", id, path, os, on, ns, nn);
            }
        }
        free(log);
    }
    bfree(&todo);
    // the worktree's tree at HEAD, and the symbols of its source files
    sx("delete from tree where worktree = ?", "t", wt);
    char *ls = git_in(wt, "ls-tree -r --full-tree HEAD");
    int files = 0;
    for (char *l = ls, *e; l && *l; l = e ? e + 1 : l + strlen(l)) {
        e = strchr(l, '\n');
        if (e) *e = 0;
        char mode[16], type[16], blob[64];
        char *tab = strchr(l, '\t');
        if (!tab || sscanf(l, "%15s %15s %63s", mode, type, blob) != 3 || strcmp(type, "blob")) continue;
        sx("insert or replace into tree values (?, ?, ?)", "ttt", wt, tab + 1, blob);
        if (files++ < 3000) index_symbols(tab + 1, blob);
    }
    free(ls);
    sx("release sync", NULL);
}

static char *blob_of(const char *path) { return ss("select blob from tree where worktree = ? and path = ?", "tt", wt, path); }

// Blame of a committed file, cached by blob.
static void ensure_blame(const char *path, const char *blob) {
    if (si("select 1 from blame_done where blob = ?", "t", blob) == 1) return;
    Buf c = {0};
    bputs(&c, "blame --porcelain HEAD -- "); shquote(&c, path);
    char *out = git_in(wt, c.p);
    bfree(&c);
    sx("savepoint blame", NULL);
    for (char *l = out, *e; l && *l; l = e ? e + 1 : l + strlen(l)) {
        e = strchr(l, '\n');
        if (e) *e = 0;
        char sha[64];
        long a, b, n;
        if (strlen(l) > 40 && isxdigit((unsigned char)l[0]) && sscanf(l, "%63s %ld %ld %ld", sha, &a, &b, &n) == 4 && strlen(sha) == 40)
            sx("insert or ignore into blame values (?, ?, ?, ?)", "tiit", blob, b, n, sha);
    }
    sx("insert or ignore into blame_done values (?)", "t", blob);
    sx("release blame", NULL);
    free(out);
}

// ── answers ─────────────────────────────────────────────────────────────────────────────────────

// paths: comma- or space-separated; each fact on one of them, plus global facts and the intent's.
void store_facts(Buf *out, long intent, const char *paths) {
    sqlite3_stmt *st = sq("select id, kind, text, path, symbol from fact where invalid_by is null and kind != 'rejection'"
                          " and (path is null or instr(',' || ? || ',', ',' || path || ',') or intent = ?) order by id", "ti",
                          paths ? paths : "", intent);
    while (sqlite3_step(st) == SQLITE_ROW) {
        bprintf(out, "#%s %s: %s", col(st, 0), col(st, 1), col(st, 2));
        if (*col(st, 3)) bprintf(out, " (%s%s%s)", col(st, 3), *col(st, 4) ? ": " : "", col(st, 4));
        bputs(out, "\n");
    }
    sqlite3_finalize(st);
}

void store_feature_code(Buf *out, long feature) {
    // lines blamed on the commits of the intents that shaped the feature, grouped by file and enclosing symbol
    sqlite3_stmt *st = sq("select distinct t.path, t.blob from intent_feature f join commit_ c on c.intent = f.intent"
                          " join hunk h on h.commit_id = c.id join tree t on t.worktree = ? and t.path = h.path"
                          " where f.feature = ?", "ti", wt, feature);
    while (sqlite3_step(st) == SQLITE_ROW) ensure_blame(col(st, 0), col(st, 1));
    sqlite3_finalize(st);
    st = sq("select t.path, coalesce(s.name, '(top level)'), min(max(b.start, coalesce(s.start, b.start))),"
            " max(min(b.start + b.n - 1, coalesce(s.end, b.start + b.n - 1)))"
            " from intent_feature f join commit_ c on c.intent = f.intent join tree t on t.worktree = ?"
            " join blame b on b.blob = t.blob and b.commit_id = c.id"
            " left join symbol s on s.blob = t.blob and s.start <= b.start + b.n - 1 and s.end >= b.start"
            "   and s.kind != 'class' and s.kind != 'struct' and s.kind != 'impl'"
            " where f.feature = ? group by t.path, s.name order by t.path, 3 limit 40", "ti", wt, feature);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) { bprintf(out, "  %s: %s (%s-%s)\n", col(st, 0), col(st, 1), col(st, 2), col(st, 3)); n++; }
    sqlite3_finalize(st);
    st = sq("select fc.path, fc.symbol, s.start, s.end from feature_code fc join tree t on t.worktree = ? and t.path = fc.path"
            " left join symbol s on s.blob = t.blob and s.name = fc.symbol where fc.feature = ?", "ti", wt, feature);
    while (sqlite3_step(st) == SQLITE_ROW) { bprintf(out, "  %s: %s (%s-%s)\n", col(st, 0), col(st, 1), col(st, 2), col(st, 3)); n++; }
    sqlite3_finalize(st);
    if (!n) bputs(out, "  (no committed code linked yet)\n");
}

// A commit without an intent, from columns id, ts, subject, body: its message is what is known about why.
static void commit_line(Buf *out, sqlite3_stmt *st) {
    time_t ts = sqlite3_column_int64(st, 1);
    char day[16];
    strftime(day, sizeof day, "%Y-%m-%d", localtime(&ts));
    bprintf(out, "  commit %.8s (%s): %s\n", col(st, 0), day, col(st, 2));
    const char *b = col(st, 3);
    for (int k = 0; *b && k < 400; k++) { // the body, indented, at most 400 characters
        const char *e = strchr(b, '\n');
        int len = e ? (int)(e - b) : (int)strlen(b);
        if (k + len > 400) len = 400 - k;
        if (len) bprintf(out, "    %.*s\n", len, b);
        k += len;
        b = e ? e + 1 : b + strlen(b);
    }
}

void store_history(Buf *out, const char *paths) {
    const char *P = paths ? paths : "";
    sqlite3_stmt *st = sq("select a.id, a.input, a.output, a.check_kind, a.check_detail, a.commit_id from action a"
                          " where a.invalid_by is null and exists (select 1 from hunk h where h.commit_id = a.commit_id"
                          " and instr(',' || ? || ',', ',' || h.path || ',')) order by a.id desc limit 6", "t", P);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        if (!n++) bputs(out, "Verified actions on these files (newest first):\n");
        bprintf(out, "  action #%s (%.8s): %.300s\n    -> %.400s\n    checked by %s: %.200s\n", col(st, 0), col(st, 5),
                col(st, 1), col(st, 2), col(st, 3), col(st, 4));
    }
    sqlite3_finalize(st);
    st = sq("select c.id, c.ts, c.subject, c.body from commit_ c where c.intent is null and exists (select 1 from hunk h"
            " where h.commit_id = c.id and instr(',' || ? || ',', ',' || h.path || ',')) order by c.ts desc limit 5", "t", P);
    n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        if (!n++) bputs(out, "Earlier commits on these files, made without lisa (newest first; the message is their intent):\n");
        commit_line(out, st);
    }
    sqlite3_finalize(st);
    st = sq("select h2.path, count(distinct h1.commit_id) k from hunk h1 join hunk h2 on h2.commit_id = h1.commit_id"
            " and h2.path != h1.path where instr(',' || ? || ',', ',' || h1.path || ',')"
            " and not instr(',' || ? || ',', ',' || h2.path || ',') group by 1 order by 2 desc limit 8", "tt", P, P);
    n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        bprintf(out, "%s%s (%s)", n++ ? ", " : "Files that changed together with these: ", col(st, 0), col(st, 1));
    }
    if (n) bputs(out, "\n");
    sqlite3_finalize(st);
}

// ── tools ───────────────────────────────────────────────────────────────────────────────────────

const char *store_schema =
    "{\"type\":\"function\",\"function\":{\"name\":\"find\",\"description\":\"Search the project memory: intents (requested "
    "changes), features, facts (rules, decisions, conventions), commits made without lisa (by their message) and "
    "symbols (definitions in the code). Answers ids to ask "
    "about next.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"},\"kind\":{\"type\":"
    "\"string\",\"description\":\"intent, feature, fact, commit or symbol; default all\"}},\"required\":[\"query\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"feature\",\"description\":\"A feature: its summary, the intents that "
    "shaped it, its current code as file: symbol (lines), and the facts about it.\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"id\":{\"type\":\"integer\"},\"name\":{\"type\":\"string\"}}}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"why\",\"description\":\"Why code is there: the commit that wrote a "
    "line or symbol, its intent and criteria (or its message when it was made without lisa), how it was checked, and the facts about the file.\",\"parameters\":{\"type\":"
    "\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"line\":{\"type\":\"integer\"},\"symbol\":{\"type\":"
    "\"string\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"intent\",\"description\":\"Everything known about an intent: goal, "
    "constraints, criteria with status, tasks, verified actions, commits and rejected attempts.\",\"parameters\":{\"type\":"
    "\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}},\"required\":[\"id\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"related\",\"description\":\"What moves with a file: files changed in "
    "the same commits, features touching it, verified actions and earlier commits on it, facts that apply.\",\"parameters\":{\"type\":"
    "\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"symbols\",\"description\":\"Definitions with line ranges, from the "
    "index (committed code): those of a file, or those with a name.\",\"parameters\":{\"type\":\"object\",\"properties\":"
    "{\"path\":{\"type\":\"string\"},\"name\":{\"type\":\"string\"}}}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"scratch\",\"description\":\"Lines of a long tool output that was "
    "clipped (its id is in the clipped output).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":"
    "\"integer\"},\"from\":{\"type\":\"integer\"},\"to\":{\"type\":\"integer\"}},\"required\":[\"id\"]}}}\n";

static long num(const Call *c, const char *k) { const char *v = arg(c, k); return v ? atol(v) : -1; }

static void t_find(const Call *c, Buf *out) {
    const char *q = arg(c, "query"), *kind = arg(c, "kind");
    Buf m = {0};
    int words = 0;
    for (const char *p = q; *p; ) { // every word as a prefix, any of them
        while (*p && !isalnum((unsigned char)*p)) p++;
        const char *s = p;
        while (isalnum((unsigned char)*p) || *p == '_') p++;
        if (p > s) bprintf(&m, "%s\"%.*s\"*", words++ ? " OR " : "", (int)(p - s), s);
    }
    int n = 0;
    if (words && (!kind || strcmp(kind, "symbol"))) {
        sqlite3_stmt *st = sq("select kind, ref, title, snippet(search, 3, '', '', '...', 12) from search where search match ?"
                              " and (? is null or kind = ?) order by rank limit 12", "ttt", m.p, kind, kind);
        while (sqlite3_step(st) == SQLITE_ROW) { bprintf(out, "%s #%s: %s - %s\n", col(st, 0), col(st, 1), col(st, 2), col(st, 3)); n++; }
        sqlite3_finalize(st);
    }
    if (!kind || !strcmp(kind, "symbol")) {
        sqlite3_stmt *st = sq("select s.kind, s.name, t.path, s.start, s.end, s.parent from symbol s join tree t on t.blob = s.blob"
                              " and t.worktree = ? where s.name like '%' || ? || '%' order by length(s.name) limit 12", "tt", wt, q);
        while (sqlite3_step(st) == SQLITE_ROW) {
            bprintf(out, "symbol %s %s%s%s in %s (%s-%s)\n", col(st, 0), *col(st, 5) ? col(st, 5) : "", *col(st, 5) ? "." : "",
                    col(st, 1), col(st, 2), col(st, 3), col(st, 4));
            n++;
        }
        sqlite3_finalize(st);
    }
    if (!n) bprintf(out, "nothing found for %s", q);
    bfree(&m);
}

static void t_feature(const Call *c, Buf *out) {
    long id = num(c, "id");
    const char *name = arg(c, "name");
    if (id < 0 && name) id = si("select id from feature_now where name like '%' || ? || '%' order by id desc", "t", name);
    sqlite3_stmt *st = sq("select id, name, summary, status from feature_now where id = ?", "i", id);
    if (sqlite3_step(st) != SQLITE_ROW) { bputs(out, "no such feature"); sqlite3_finalize(st); return; }
    bprintf(out, "feature #%s %s (%s): %s\n", col(st, 0), col(st, 1), col(st, 3), col(st, 2));
    sqlite3_finalize(st);
    st = sq("select i.id, i.title, i.status, f.effect from intent_feature f join intent_now i on i.id = f.intent"
            " where f.feature = ? order by i.id desc limit 10", "i", id);
    bputs(out, "intents:\n");
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(out, "  #%s %s (%s, %s)\n", col(st, 0), col(st, 1), col(st, 2), col(st, 3));
    sqlite3_finalize(st);
    bputs(out, "code now:\n");
    store_feature_code(out, id);
    st = sq("select id, kind, text from fact where invalid_by is null and feature = ?", "i", id);
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(out, "fact #%s %s: %s\n", col(st, 0), col(st, 1), col(st, 2));
    sqlite3_finalize(st);
}

static void t_why(const Call *c, Buf *out) {
    const char *path = arg(c, "path"), *sym = arg(c, "symbol");
    long line = num(c, "line"), from = line, to = line;
    char *blob = blob_of(path);
    if (!blob) { bprintf(out, "%s is not in the last commit (new or uncommitted lines belong to the running task)", path); return; }
    if (sym) {
        sqlite3_stmt *st = sq("select start, end, kind from symbol where blob = ? and name = ? limit 1", "tt", blob, sym);
        if (sqlite3_step(st) == SQLITE_ROW) { from = sqlite3_column_int(st, 0); to = sqlite3_column_int(st, 1); }
        sqlite3_finalize(st);
        if (from < 0) { bprintf(out, "no symbol %s in %s", sym, path); free(blob); return; }
    }
    if (from < 0) { bputs(out, "error: why needs line or symbol"); free(blob); return; }
    ensure_blame(path, blob);
    char *in = ss("select name || ' (' || start || '-' || end || ')' from symbol where blob = ? and start <= ? and end >= ?"
                  " order by end - start limit 1", "tii", blob, from, from);
    if (to != from) bprintf(out, "%s:%ld-%ld\n", path, from, to);
    else bprintf(out, "%s:%ld\n", path, from);
    if (in) { bprintf(out, "in %s\n", in); free(in); }
    sqlite3_stmt *st = sq("select distinct c.id, c.ts, c.subject, c.body, c.intent, i.title, i.status from blame b join commit_ c on c.id = b.commit_id"
                          " left join intent_now i on i.id = c.intent where b.blob = ? and b.start <= ? and b.start + b.n - 1 >= ?"
                          " order by c.ts desc limit 6", "tii", blob, to, from);
    while (sqlite3_step(st) == SQLITE_ROW) {
        if (!*col(st, 4)) { commit_line(out, st); continue; } // made without lisa: the message stands in for the intent
        bprintf(out, "  commit %.8s \"%s\" -> intent #%s \"%s\" (%s)\n", col(st, 0), col(st, 2), col(st, 4), col(st, 5), col(st, 6));
        sqlite3_stmt *a = sq("select id, input, check_kind, check_detail from action where commit_id = ? and invalid_by is null",
                             "t", col(st, 0));
        while (sqlite3_step(a) == SQLITE_ROW)
            bprintf(out, "    action #%s: %.200s; checked by %s: %.200s\n", col(a, 0), col(a, 1), col(a, 2), col(a, 3));
        sqlite3_finalize(a);
        a = sq("select n, text, status from criterion_now where intent = ?", "t", col(st, 4));
        while (sqlite3_step(a) == SQLITE_ROW) bprintf(out, "    criterion %s: %s (%s)\n", col(a, 0), col(a, 1), col(a, 2));
        sqlite3_finalize(a);
    }
    sqlite3_finalize(st);
    Buf f = {0};
    store_facts(&f, -1, path);
    if (f.n) bprintf(out, "facts:\n%s", f.p);
    bfree(&f);
    free(blob);
}

static void t_intent(const Call *c, Buf *out) {
    long id = num(c, "id");
    sqlite3_stmt *st = sq("select title, goal, constraints, status, source from intent_now where id = ?", "i", id);
    if (sqlite3_step(st) != SQLITE_ROW) { bputs(out, "no such intent"); sqlite3_finalize(st); return; }
    bprintf(out, "intent #%ld %s (%s)\ngoal: %s\n", id, col(st, 0), col(st, 3), col(st, 1));
    if (*col(st, 2)) bprintf(out, "constraints:\n%s\n", col(st, 2));
    bprintf(out, "asked: %.400s\n", col(st, 4));
    sqlite3_finalize(st);
    st = sq("select n, text, status, check_cmd from criterion_now where intent = ? order by n", "i", id);
    while (sqlite3_step(st) == SQLITE_ROW)
        bprintf(out, "criterion %s (%s): %s%s%s\n", col(st, 0), col(st, 2), col(st, 1), *col(st, 3) ? "  check: " : "", col(st, 3));
    sqlite3_finalize(st);
    st = sq("select id, status, text, files from task where intent = ? order by id", "i", id);
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(out, "task #%s (%s): %.200s [%s]\n", col(st, 0), col(st, 1), col(st, 2), col(st, 3));
    sqlite3_finalize(st);
    st = sq("select id, output, commit_id, check_kind from action where intent = ? and invalid_by is null", "i", id);
    while (sqlite3_step(st) == SQLITE_ROW)
        bprintf(out, "action #%s (%.8s, %s): %.300s\n", col(st, 0), col(st, 2), col(st, 3), col(st, 1));
    sqlite3_finalize(st);
    st = sq("select distinct h.path from commit_ c join hunk h on h.commit_id = c.id where c.intent = ?", "i", id);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(out, "%s%s", n++ ? ", " : "files: ", col(st, 0));
    if (n) bputs(out, "\n");
    sqlite3_finalize(st);
    st = sq("select text from fact where intent = ? and kind = 'rejection' order by id desc limit 6", "i", id);
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(out, "rejected: %.300s\n", col(st, 0));
    sqlite3_finalize(st);
}

static void t_related(const Call *c, Buf *out) {
    const char *path = arg(c, "path");
    store_history(out, path);
    sqlite3_stmt *st = sq("select distinct fe.id, fe.name from hunk h join commit_ c on c.id = h.commit_id"
                          " join intent_feature f on f.intent = c.intent join feature_now fe on fe.id = f.feature"
                          " where h.path = ?", "t", path);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) bprintf(out, "%s#%s %s", n++ ? ", " : "features: ", col(st, 0), col(st, 1));
    if (n) bputs(out, "\n");
    sqlite3_finalize(st);
    Buf f = {0};
    store_facts(&f, -1, path);
    if (f.n) bprintf(out, "facts:\n%s", f.p);
    bfree(&f);
    if (!out->n) bprintf(out, "nothing recorded about %s", path);
}

static void t_symbols(const Call *c, Buf *out) {
    const char *path = arg(c, "path"), *name = arg(c, "name");
    sqlite3_stmt *st = sq("select t.path, s.kind, s.name, s.start, s.end, s.parent from symbol s join tree t on t.blob = s.blob"
                          " and t.worktree = ? where (? is null or t.path = ?) and (? is null or s.name = ?)"
                          " order by t.path, s.start limit 200", "ttttt", wt, path, path, name, name);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        bprintf(out, "%s: %s %s%s%s (%s-%s)\n", col(st, 0), col(st, 1), col(st, 5), *col(st, 5) ? "." : "", col(st, 2),
                col(st, 3), col(st, 4));
        n++;
    }
    sqlite3_finalize(st);
    if (!n) bputs(out, "no symbols indexed (the index covers committed code)");
}

static void t_scratch(const Call *c, Buf *out) {
    long id = num(c, "id"), from = num(c, "from"), to = num(c, "to");
    char *s = ss("select body from scratch where id = ?", "i", id);
    if (!s) { bputs(out, "no such scratch output"); return; }
    if (from < 1) from = 1;
    if (to < from) to = from + 199;
    long line = 1;
    for (char *p = s; *p && line <= to; line++) {
        char *e = strchr(p, '\n');
        size_t l = e ? (size_t)(e - p) : strlen(p);
        if (line >= from) { bprintf(out, "%6ld\t", line); bput(out, p, l > 2000 ? 2000 : l); bputs(out, "\n"); }
        p = e ? e + 1 : p + l;
    }
    free(s);
}

int store_tool(const Call *c, Buf *out, Buf *note) {
    static const struct { const char *name, *need; void (*fn)(const Call *, Buf *); } T[] = {
        {"find", "query", t_find}, {"feature", NULL, t_feature}, {"why", "path", t_why}, {"intent", "id", t_intent},
        {"related", "path", t_related}, {"symbols", NULL, t_symbols}, {"scratch", "id", t_scratch}};
    for (size_t i = 0; i < sizeof T / sizeof *T; i++) {
        if (strcmp(c->name, T[i].name)) continue;
        if (!db) bputs(out, "error: the memory store is not open (smart mode only)");
        else if (T[i].need && !arg(c, T[i].need)) bprintf(out, "error: %s needs the parameter %s", c->name, T[i].need);
        else {
            T[i].fn(c, out);
            if (out->n > 6000) { out->n = 6000; out->p[out->n] = 0; bputs(out, "\n[answer cut at 6000 bytes]"); }
        }
        const char *a = c->n ? c->val[0] : "";
        bprintf(note, "%s %.80s", c->name, a);
        return 1;
    }
    return 0;
}
