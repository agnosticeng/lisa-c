# lisa-code task set

Coding tasks with hidden checks, to measure lisa-code on the same work before and after a change.

```sh
eval/run.sh                                   # every task
eval/run.sh -- --compact 50                   # options after -- go to lisa-code
eval/run.sh py-lru c-calc                     # some tasks
eval/run.sh --name try1 --timeout 600         # results in build/eval/try1, 10 minutes per task
eval/run.sh --validate                        # each check fails on the starting files and passes with solve.sh
```

Each task runs in a fresh copy under `build/eval/NAME/TASK` (not in a temporary directory: lisa-code's sandbox lets
commands write there). The agent gets `prompt.txt` with `-p`; afterwards `check.sh` grades the copy, with files the
agent never saw in `hidden/`. Per task the run leaves the output (`TASK.log`), the raw turns (`TASK.trace`), the
counters (`TASK.stats`) and the check's output (`TASK.check.log`); `results.jsonl` has one line per task.

## Tasks

| Task | Language | Kind |
| --- | --- | --- |
| py-inventory | Python | fix bugs, add error handling and tests |
| py-lru | Python | implement a class from its docstrings, O(1), with tests |
| py-csv-report | Python | new CLI script: CSV quoting, sorting, skipped rows |
| py-rename | Python | rename a function across modules, imports and tests |
| py-dates | Python | find bugs from failing tests, edge cases (year end) |
| py-perf | Python | make quadratic code fast without changing results |
| c-calc | C | precedence, parentheses, unary minus, errors |
| c-wc | C | new combinable flags, error handling, extend tests |
| c-asan | C | overflows and a leak (AddressSanitizer, leaks) |
| js-async | JavaScript | missing awaits, rejections, concurrency |
| go-race | Go | data race, WaitGroup misuse, sorting ties |
| rust-duration | Rust | parser and formatter from doc comments, errors |
| git-revert | git | find the breaking commit in history, revert only it |
| lisa-undo | C (lisa-code) | a feature across files, with a stub-engine test |
| lisa-readdir | C (lisa-code) | extend a tool, schema and tests |
| lisa-explain | reading | answer questions about lisa-code's code, no edits |
| chat-ledger | Python | one conversation of several requests, later ones change earlier rules |
| chat-carriers | Python | one conversation, 10 requests over six large tariff files, 41 checks |
| sess-notes, sess-textkit | Python | several requests, a new process for each |
| sess-carriers | Python | chat-carriers with a new process for each request |
| wide-formats | Python | one request: six independent parsers, a command line and tests, 30 checks |

The lisa-* tasks extract lisa-code's sources at a pinned commit of this repository (`setup.sh`).

## Terminal-Bench 2.1

`tb.py` runs [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1) with lisa-code on the Mac and its
commands in each task's container (`--container`). It needs Docker and a checkout of the benchmark:

    python3 eval/tb.py DATA draw --count 20
    python3 eval/tb.py DATA run --bin build/lisa/lisa-code --name NAME --runs 3
    python3 eval/tb.py DATA report --name NAME

- **Sample:** `draw` goes through the tasks in a fixed random order and keeps the first ones whose reference solution
  passes on this machine (the images are Intel ones and run under Rosetta). What it skips, and why, is in
  `build/tb/sample.json`. Draw once, before any run.
- **Limits:** the task's own time, processor and memory limits. The tests enter the container when the agent has ended.
- **Working directory:** a directory of the Mac mounted in the container while the agent works. Before the tests it
  becomes a directory of the container again: some tests move files between it and `/tmp`, which fails across a mount.
- **Helper:** a privileged container in the task container's PID namespace, only to end that mount. The agent's commands
  never use it.
- **Left behind:** containers are stopped, not removed: `docker container prune --filter label=lisa-tb`.

These are not leaderboard scores.
