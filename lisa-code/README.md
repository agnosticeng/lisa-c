# lisa-code

A coding agent for the terminal, run by a local model. It reads, searches and edits the files of a
repository, runs commands, and iterates until the task is done. The model is Qwen 4 (35B-A3B), run
in-process by the [lisa-core](../lisa-core) engine on Apple Silicon. It is written in C; its only
library is the system SQLite.

It runs as `lisa code` (the repository's `make` builds `build/lisa`). On its own it also builds
against `../lisa-core/tests/stub.c`, an engine that replays scripted replies, which the tests use.

## Build and run

```sh
make                          # against the stub engine: build/stub/lisa-code
make test                     # scripted end-to-end session in a throwaway repository
make LISA_CORE=../lisa-core   # against lisa-core (build/liblisa.a, include/lisa.h): build/lisa/lisa-code
```

```sh
cd my-repo
lisa-code                                  # interactive: one task per line, /exit to quit
lisa-code -p "Fix the failing test in parser.c"
```

Options:

- `-m`: a model, as a GGUF path or `org/name:QUANT`. With the stub, the path of a script.
- `--effort`: reasoning effort, one the model offers (Qwen 4: `off`, `low`, `high`, `xhigh`). The
  default is the model's (`high` for Qwen 4); `low` answers sooner.
- `--temp`: sampling temperature. The default is the model's recommended sampling.
- `--ctx`: tokens per session.
- `--sessions`: engine sessions. The default is 18: the system prompt, the agent and 16 sub-agents.
  Fewer sessions leave more context to each.
- `--steps`: model turns per task. The default is 200.
- `--allow DIR`: let commands write to DIR too (a build cache, for example).
- `--no-sandbox`: run commands without the sandbox.

## Context modes

- **classic** (`--context classic`, the default): one session per conversation that only grows, the
  usual agent loop. Past `--compact` percent of the context, the model summarizes the conversation
  and goes on in a fresh session. `--verify` adds a verifier loop after each request; its rejection
  goes back to the agent (at most `--retries` times).
- **smart** (`--context smart`, see [docs/store.md](docs/store.md)): each message becomes an
  intent (goal, constraints, criteria, facts), which the user validates in the terminal (with `-p`
  it is validated automatically). A planner splits it into tasks (for a small change the intent loop
  proposes the one task itself and the planner is skipped); each task gets a builder loop and then a
  verifier loop, both on fresh contexts compiled from the memory store: the facts in force, what the
  intent loop already found in the project (so they do not explore again),
  earlier verified work on the same files, files that change with them, rejected attempts, and the
  target files' content. A verified task is committed with a `Lisa-Intent` trailer and recorded as
  an action; a rejected one is retried from a clean state. When every criterion a task serves has a
  check command and all of them pass, the commands are the proof and the verifier loop is skipped. The store is SQLite in the repository's
  git directory, so memory outlives the session, and the store tools (`find`, `feature`, `why`,
  `intent`, `related`, `symbols`, `scratch`) answer from it.

Both modes share the tools, the sandbox and the engine interface, so they can be
compared on the same tasks. Each run prints its counters; `--stats` appends them as JSON.

## How it works

**Autopilot, confined to the project.** Nothing asks for approval. Instead:

- lisa works in place, in the current directory, on the branch checked out: its edits show up in
  `git diff` like your own. Classic mode commits nothing. Smart mode commits each verified task, and
  only the files that task touched, with `Lisa-Intent` and `Lisa-Task` trailers; your own uncommitted
  changes stay uncommitted. A rejected attempt is undone by restoring the files it touched from `HEAD`.
- `write` and `edit` refuse any path outside the project (the repository root), after resolving `..` and symbolic links.
- `bash` runs under `sandbox-exec`, the macOS kernel sandbox. It can write only to the project, the
  repository's git directory (so `git commit` works), `/dev`, the temporary directories and any
  `--allow` directory. Reading and network access are not restricted.
- Outside a git repository, the project is the current directory.

**Tools.** The model gets five tools, declared in the Qwen 4 format:

| Tool | Does |
| --- | --- |
| `read` | Reads a text file with numbered lines (`offset`, `limit`). |
| `write` | Creates or overwrites a file. |
| `edit` | Replaces a string that must occur exactly once (or every occurrence, with `replace_all`). |
| `bash` | Runs a shell command, with a timeout. Search goes through `rg`, `grep` and `find`. Commands run in the background, so while one sub-agent waits for a build the others keep decoding. |
| `task` | Hands a task to a sub-agent. Several `task` calls in one turn run in parallel, decoded together. Sub-agents have the same tools but cannot start tasks. |

Long outputs keep their first and last 8 KB.

**Chat format.** lisa-code knows no model. The engine describes the model's chat format
(`lisa_info()`: role markers, reasoning tags, the text around the tool schemas, the tool-call syntax,
recommended sampling), and lisa-code writes the conversation from it as tokens. Each conversation
lives in one engine session that only grows: the history is never sent again. With Qwen 4 a turn
looks like this:

```
<|im_start|>system\nReasoning effort is set to high.\n\n# Tools ... <tools>{json}...</tools> ...<|im_end|>
<|im_start|>system\n(lisa-code instructions)<|im_end|>
<|im_start|>user\n(task)<|im_end|>
<|im_start|>assistant\n<think>(reasoning)</think>(text)<tool_call>
<function=edit>
<parameter=path>
src/a.c
</parameter>
...
</function>
</tool_call><|im_end|>
<|im_start|>tool\n(result)\n<|im_end|>
<|im_start|>assistant\n<think>...
```

The system prompt (tools and instructions) sits in its own session. Every agent and sub-agent
starts as a fork of it, so it is prefilled once. Tool output and user text are tokenized with
control tokens disabled, so a file cannot close a message. The reasoning stays in the context, as
the template does by default. The terminal shows it dimmed, and shows each tool call as a one-line
summary.

## Layout

| File | Role |
| --- | --- |
| `src/main.c` | Command line, workspace and sandbox setup, the interactive loop |
| `src/agent.c` | Prompt building from `lisa_info()`, the loop that decodes some agents while others run commands, tool-call parsing, display |
| `src/tools.c` | `read`, `write`, `edit`, `bash`, path confinement and the sandbox profile |
| `src/lisa.h` | The engine interface lisa-code needs (a copy until lisa-core ships it) |
| `src/stub.c` | A scripted stand-in engine for building and testing without a model |
| `docs/lisa-core-interface.md` | What lisa-core must provide, and in which order |

## Limits

- No context compaction yet: a session stops when its context is full.
- No interrupt key: Ctrl-C quits. Commands stop at their timeout.
- The stub engine is not a model. Real runs need the lisa-core library.
