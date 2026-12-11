# Proposal: smart-context mode (memory store and compiled contexts)

Status: implemented as `--context smart` (intent validation is the user's in the terminal and automatic with
`-p`; at most `--retries` builder retries per task). The current behavior stays as
`--context classic`: one growing session per conversation. Both modes share the tools, the
sandbox and the engine. It applies the fourteen agentchad research notes to lisa-code:
one user, one machine, one model in-process. The notes publish design proposals and cite results
from other work, with no measurements of their own. This design follows their structure. lisa-code's
own measurements (see [Measuring](#measuring)) decide whether it stays.

## Principles taken from the notes

1. **Contexts are compiled, not accumulated.** In an accumulating transcript, the intent's share of
   the context is I / (I + n·T). For an 800-token intent and 4k-token turns, that is 2% after 10
   turns. Each loop starts empty and gets about 6k tokens, built from memory in a fixed order.
2. **Many small loops.** A long chain succeeds with probability p^N, so it fails often over 200
   steps. Short loops, each verified and retried from a clean context, do better. Splitting a task
   without verification gains nothing. Loops share state through the store, never through
   transcripts.
3. **Memory is a database.** It is an append-only typed log. Queries use exact predicates first
   (intent, file, status): similarity search cannot answer "everything for this intent".
4. **Only proven actions enter memory.** An action is an input→output pair plus how it was checked.
   Reasoning, drafts and rejected attempts are discarded; a rejection survives only as a short fact
   ("X was rejected because Y"). A later revert or regression invalidates the action.
5. **Verification before generation.** Objective checks come first (build, types, tests), then a
   model review against each acceptance criterion, in a fresh context that never sees the builder's
   reasoning. A human verdict outranks the model's.
6. **Git is ground truth.** Every change is linked to its intent when it is written. Files that
   historically change together are retrieved together.
7. **A constant prior at the top.** Best practices are kept short and byte-identical in every loop,
   ordered by cost of violation with security first. Being identical, the prefix is reused (here:
   forked) for free.
8. **Humans step in on the intent, not the transcript.** A correction updates the intent, and the
   loops working on it stop and re-plan. Merging stays human, along with deletions, secrets and
   migrations.

## Flow

```
user message
  └─ intent loop: explore, extract goal, constraints, acceptance criteria, open questions; the project
     notes it found (PROJECT lines) go to every later loop, which does not explore again
       └─ validate intent (human by default; see the open questions)
            └─ planner loop: split into atomic tasks (target files, the criteria each one serves);
               skipped when the intent loop proposed one small task (TASK and FILES lines)
                 └─ per task, in parallel sessions:
                      builder loop (compiled context, tools) ──▶ candidate diff
                      objective checks: the criteria's CHECK commands
                      verifier loop: review per criterion; skipped when every criterion of the task
                      has a CHECK command and all of them pass
                         pass ─▶ commit the task's files (trailer Lisa-Intent: <id>), store the action
                         fail ─▶ store the rejection fact, new builder loop (at most r retries)
            └─ all tasks verified ─▶ report
```

Each loop is a fresh `lisa_fork` of the constant prefix plus a compiled body, so no session lives
longer than one loop. A builder loop still accumulates its own tool calls. If it outgrows its budget
(about 12k tokens), it ends and hands over a short state: files touched, last result, what is left.

## Context order (about 6k tokens)

| # | Layer | Source | Cached |
| --- | --- | --- | --- |
| 1 | Best practices, system instructions, tool schemas | `practices` (global + repository), fixed text | yes: the forked prefix |
| 2 | Validated intent: goal, constraints, acceptance criteria | `intent` | per intent |
| 3 | Related changes: earlier diffs for this intent; commits made without lisa on the targets, with their messages; files that co-change with the targets | `change`, git | no |
| 4 | Validated actions on these files or this intent (input → output → check), and rejection facts | `action`, `fact` | no |
| 5 | The atomic task and the target files' current content, last, next to where generation starts | `task`, working tree | no |

Long tool output inside a loop is clipped to its head and tail plus a handle. The full text goes to
a scratch table that is purged when the loop ends: it is not memory.

## Store

There is one SQLite file per repository: `<git-common-dir>/lisa/store.db`. Every worktree and loop
shares it, and the sandbox already allows writing there. SQLite ships with macOS (`-lsqlite3`) and is
public domain.

The design starts from the questions the model must answer in a few hundred tokens:

| Question | Example |
| --- | --- |
| Which code implements this feature? | "CSV export" → `src/export.c: export_csv` (lines 40–118), `src/cli.c: parse_args` (lines 12–15) |
| Why is this code here? | `src/export.c:57` → intent #12 "Export quoted fields", criterion 2, checked by `make test` |
| What do we know about this intent? | goal, criteria and their status, tasks, verified actions, commits, rejected approaches |
| What moves with this file? | files that change together with it, features touching it, conventions that apply |
| Where is this symbol? | definitions with line ranges, without reading whole files |

### The key decision: code links go through git, not stored line numbers

Line numbers change with every edit, so an anchor like "feature 3 = export.c:40–118" goes stale.
Instead:

- Each commit lisa-code makes carries the trailer `Lisa-Intent: <id>`. The store records
  commit → intent, so the link is exact and written once.
- `git blame` maps every current line to the commit that last wrote it. It is cached per file
  content (blob hash), so a cached entry never goes stale and is shared by all branches and worktrees.
- Then feature → intents → commits → the lines those commits still own today. The lines are found
  at the time of the query, so they are always current. Code rewritten later by another intent moves
  to that intent: blame follows ownership.
- Symbols (functions, types) are indexed per blob the same way. A query answers with
  `file: symbol (lines)` instead of bare line ranges.
- Code that predates lisa-code, or that was committed without it, has no trailer. Its commit message
  stands in for the intent: the index keeps the subject and the body (up to 2,000 characters), `why`
  and `related` show them, and `find` searches them (`kind = commit`). No intent is inferred from
  them: that would cost model calls and give links that are only probable, while the message is the
  author's own account of why. A mapping loop can also link features to symbols directly
  (`feature_code`), and a gate validates each link.

### Schema

Two kinds of tables:

- **Memory:** intents, features, actions, facts. Only gates write to it. It is append-only: an entity
  keeps every revision, and `*_now` views give the latest revision.
- **Code index:** derived from git. It can be rebuilt at any time and needs no validation.

```sql
-- ── memory: written by gates only, append-only ─────────────────────────────────────────────
create table gate (            -- every verdict, by whom; validated rows point here
  id integer primary key, ts int,
  kind text,                   -- intent, plan, action, fact, feature, link
  verdict text,                -- pass, fail
  by text,                     -- human, check (test, build), verifier (model review)
  detail text);

create table intent (          -- a requested change
  id int, rev int, ts int,
  title text, goal text, constraints text,
  status text,                 -- draft, needs_clarification, validated, done, superseded
  origin text,                 -- user
  confidence real,             -- 1 for user intents
  source text,                 -- the words it was extracted from
  gate int,
  primary key (id, rev));

create table criterion (       -- acceptance criteria, each one checkable on its own
  intent int, n int, rev int,
  text text,
  check_cmd text,              -- a command that proves it, when one exists
  status text,                 -- open, met, failed
  gate int,
  primary key (intent, n, rev));

create table feature (         -- a lasting capability of the product, which intents add to and change
  id int, rev int, ts int,
  name text, summary text,
  status text,                 -- active, removed
  gate int,
  primary key (id, rev));

create table intent_feature (intent int, feature int, effect text, gate int); -- effect: adds, changes, removes
create table feature_code (    -- direct links, for code without lisa commits
  feature int, path text, symbol text, origin text, gate int);

create table task (            -- an atomic unit of work, planned from one intent revision
  id integer primary key, intent int, intent_rev int, ts int,
  text text, files text, criteria text, status text);

create table action (          -- a verified input -> output pair; no reasoning or drafts
  id integer primary key, ts int, task int, intent int,
  input text,                  -- what the loop was asked
  output text,                 -- what it produced (a summary; the diff is the commit)
  commit_id text,
  check_kind text, check_detail text,  -- test, build, review, human; the command and its result
  gate int,
  invalid_by int);             -- a later revert, regression or correction (a gate id)

create table fact (            -- short knowledge that outlives a loop
  id integer primary key, ts int,
  kind text,                   -- convention, environment, decision, rejection
  text text,                   -- "tests run with make test", "approach X rejected: breaks Y"
  path text, symbol text, intent int, feature int,   -- what it is about, if anything
  gate int, invalid_by int);

-- ── code index: derived from git, rebuildable ─────────────────────────────────────────────────
create table commit_ (id text primary key, ts int, subject text,
  body text,                   -- the message body, kept only for commits without an intent
  intent int);                 -- from the Lisa-Intent trailer; null for commits made without lisa
create table hunk (commit_id text, path text,        -- what each commit touched: co-change, history
  old_start int, old_n int, new_start int, new_n int);
create table blame (blob text, start int, n int, commit_id text, primary key (blob, start));
create table symbol (blob text, name text, kind text, start int, end int, parent text);
create table tree (worktree text, path text, blob text, primary key (worktree, path)); -- refreshed after commits

-- ── search and scratch ────────────────────────────────────────────────────────────────────────
create virtual table search using fts5(kind, ref, title, body);  -- intents, features, facts, symbol names
create table scratch (id integer primary key, loop int, body blob); -- clipped tool output, purged per loop
```

`blame` and `symbol` are keyed by blob hash, so they are filled lazily on the first query about a
file and kept for good. `tree` maps a worktree's paths to blobs, so a query reads the current
content. Lines that are not committed yet belong to the running task.

### The central query: from a feature to its code today

```sql
select t.path, s.name, s.kind, min(b.start), max(b.start + b.n - 1)
from intent_feature f
join commit_ c on c.intent = f.intent
join tree t    on t.worktree = :wt
join blame b   on b.blob = t.blob and b.commit_id = c.id
left join symbol s on s.blob = t.blob and b.start between s.start and s.end
where f.feature = :feature
group by t.path, s.name
union
select fc.path, fc.symbol, s.kind, s.start, s.end   -- direct links for older code
from feature_code fc join tree t on t.worktree = :wt and t.path = fc.path
left join symbol s on s.blob = t.blob and s.name = fc.symbol
where fc.feature = :feature;
```

`why` runs the same joins backwards: line → blob → blame range → commit → intent → features,
criteria and actions.

## Tools seen by the model

All tools only read. Each answer is bounded (about 1k tokens) and ends with the ids the model can
ask about next. Several narrow tools are easier for a model than one tool with many modes. Their
schemas sit in the cached prefix, so they cost nothing per loop.

| Tool | Arguments | Answers |
| --- | --- | --- |
| `find` | `query`, optional `kind` (intent, feature, fact, commit, symbol) | Ranked matches: kind, id, title, location |
| `feature` | `id` or `name` | Summary, the intents that shaped it (newest first), current code as `file: symbol (lines)`, related facts |
| `why` | `path`, `line` or `symbol` | The owning commit, its intent and the criterion it served, the action and how it was checked (for a commit without an intent, its message), facts on this file or symbol |
| `intent` | `id` | Goal, constraints, criteria with status, tasks, verified actions, commits, files, rejection facts |
| `related` | `path` | Files that change with it (by shared commits), features touching it, recent verified actions, earlier commits without an intent and their messages, conventions |
| `symbols` | `path`, or `name` | Definitions with line ranges, from the index (no file read) |
| `scratch` | `id`, `from`, `to` | Lines of a clipped tool output from this loop |

Example (`why src/export.c 57`):

```
src/export.c:57 in export_csv (40-118)
commit 3f2a9c1 "Quote fields containing separators"  -> intent #12 "Export quoted fields" (done)
  criterion 2: "fields with commas are quoted" - met, checked by: make test (test_export_quotes)
  feature #3 "CSV export" (changes)
facts: convention "export functions return bytes written, -1 on error" (src/export.c)
next: intent 12, feature 3, related src/export.c
```

By role: the builder gets `read`, `edit`, `write`, `bash` and the store tools. The verifier gets
`read`, `bash` (no writes), the store tools and `verdict` (pass or fail per criterion, with a
reason). The intent and planner loops get the store tools only; lisa-code parses their structured
output.

Writes are not tools. Gates make them: intent validation, the planner's feature links once
validated, verified actions, and facts from the verifier or the user. The model proposes; the
store records what was checked.

### Filling the index

- **Symbols:** a built-in extractor of about 200 lines handles C, Objective-C, Metal, Python,
  JavaScript/TypeScript, Go and Rust (definitions by pattern, ranges by braces or indentation). It
  is good enough for anchors. It is not a compiler front end, and it can be swapped out later.
- **Blame:** `git blame --porcelain` per file on first use, cached by blob.
- **History:** on each sync, the commits reachable from `HEAD` (the last 2,000) that are not indexed
  yet fill `commit_` and `hunk` in a single `git show -U0`. Commits without a trailer also go into
  `search` with their message.

## What changes in lisa-code

- `main.c`: `--context classic|smart`. classic is today's loop, unchanged. smart runs the flow above.
  The sandbox serves both.
- `agent.c`: one loop = fork the prefix, append the compiled body, run to an answer, free the
  session. The current code already does this once it is given a body and a toolset per role.
- New: `store.c` (SQLite, the code index and the store tools), `symbols.c` (the extractor), `compile.c`
  (the five layers), `flow.c` (intent → plan → build → verify).
- Practices: a short global list shipped with lisa-code, plus `.lisa/practices.md` in the repository
  if present.

## What changes for lisa-core

- In smart mode, long contexts matter much less: loops stay under about 16k tokens. (classic mode still
  needs them.)
- What matters more: a **fast prefix fork** (ideally sharing the prefix's cache pages instead of
  copying), **fast prefill of 4k to 6k tokens** (every loop starts with one), and **batched decode
  across sessions** (parallel builder and verifier loops).

## Measuring

The intent-adherence note proposes the test, and it is cheap to run here. Use the same model and the
same tasks, and vary only context construction: `--context classic` against `--context smart`. For
each run, record success (hidden tests), adherence to the criteria, regressions, tokens prefilled
and decoded, and wall time. The `gate` table also gives the verifier's false-positive rate whenever
a human disagrees with it.

## Open questions

1. Intent validation: always a human (one Enter in the terminal, or an edit), or the AI verifier
   unless the intent touches deletions, secrets or migrations?
2. Retries per task before escalating to the user (the notes suggest few, often under ten).
3. Scope of the store: one per repository, or one per machine (the "one brain" note), with
   repository as a column?
