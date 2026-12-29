# lisa-code

A coding agent for the terminal, run by a local model. It reads, searches and edits the files of a
repository, runs commands, and iterates until the task is done. The model is Qwen 4 (35B-A3B) unless `-m` names another, run
in-process by the [lisa-text](../lisa-text) engine on Apple Silicon. It is written in C, with no
library beyond the system's.

It runs as `lisa code` (the repository's `make` builds `build/lisa`). On its own it also builds
against `../lisa-text/tests/stub.c`, an engine that replays scripted replies, which the tests use.

## Build and run

```sh
make                          # against the stub engine: build/stub/lisa-code
make test                     # scripted end-to-end session in a throwaway repository
make LISA_TEXT=../lisa-text   # against lisa-text (build/liblisa-text.a, include/lisa.h): build/lisa/lisa-code
```

```sh
cd my-repo
lisa-code                                  # interactive: one task per line, /exit to quit
lisa-code -p "Fix the failing test in parser.c"
```

Options:

- `-m`: a model, as a GGUF path or `org/name:QUANT`. With the stub, the path of a script.
- `--draft`: a DFlash2 draft in place of MTP (a Hugging Face cache id such as `incoai/Qwen4-35B-A3B-DFlash2`, or a
  directory). Faster for the agent alone and for up to 4 sub-agents at once.
- `--effort`: reasoning effort, one the model offers (Qwen 4: `off`, `low`, `high`, `xhigh`). The
  default is the model's (`high` for Qwen 4); `low` answers sooner.
- `--temp`: sampling temperature. The default is the model's recommended sampling.
- `--ctx`: tokens per session.
- `--sessions`: engine sessions. The default is 18: the system prompt, the agent and 16 sub-agents,
  or as many as the memory holds (at least 2: no sub-agents).
  Fewer sessions leave more context to each.
- `--steps`: model turns per task. The default is 200.
- `--allow DIR`: let commands write to DIR too (a build cache, for example).
- `--no-sandbox`: run commands without the sandbox.
- `--stats FILE`: append the run's counters to FILE as one JSON line.
- `--trace FILE`: append every turn, message and tool result to FILE as raw text, to see what the model wrote.

## Long conversations

One session holds the conversation. When it is nearly full (16k tokens left, or `--compact` percent used), it goes on in a
fresh one that holds:

- your requests, word for word (past a fifth of the context, the oldest ones are shortened);
- a summary the model writes of the work: what is done, decisions, facts, commands, what failed, what is next;
- the last turns exactly as they were, up to a fifth of the context, so the model goes on in the middle of what it was doing.

A command's output that would not fit is cut, and so is a turn that fills the context: the model is told, and goes on after
the compaction. lisa never commits by itself.

## How it works

**Autopilot, confined to the project.** Nothing asks for approval. Instead:

- lisa works in place, in the current directory, on the branch checked out: its edits show up in
  `git diff` like your own, and it commits nothing by itself.
- `write` and `edit` refuse any path outside the project (the repository root), after resolving `..` and symbolic links.
- `bash` runs under the kernel's sandbox, `sandbox-exec` on macOS and Landlock on Linux (6.2 or later; without it lisa code
  does not start unless `--no-sandbox` says so). It can write only to the project, the
  repository's git directory (so `git commit` works), `/dev`, the temporary directories and any
  `--allow` directory. Reading and network access are not restricted, nor on Linux
  changes to the mode, owner and times of files elsewhere.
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

**Guards.** A model can go wrong in ways a loop does not notice, so lisa-code watches for them:

- The same call with the same result again: from the third time the result says so; from the fifth the call is refused,
  and after three refusals in a row the agent must stop and report.
- A turn that closes its reasoning and stops, with no reply and no call: lisa-code asks the model to go on or report
  (twice at most).
- The step limit: the last turn's calls do not run, and the model writes its final report instead.
- A command the sandbox refused: the result says it was the sandbox, and what may be written. When lisa-code already runs
  inside a sandbox (lisa-code testing lisa-code), its commands run under that one, since sandboxes cannot be nested.

**Markup in values.** A file can hold the format's markup (a stub script, a fixture). The reasoning ends, and a call
opens and closes, only at the special tokens the model generates, never at the same characters written as text; a
parameter ends only before a parameter its tool declares (`lisa_calls_for`). The instructions also tell the model to
copy such markup with a command rather than type it.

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
| `src/lisa.h` | The engine interface lisa-code needs (a copy until lisa-text ships it) |
| `src/stub.c` | A scripted stand-in engine for building and testing without a model |
| `docs/lisa-text-interface.md` | What lisa-text must provide, and in which order |

## Limits

- Esc interrupts the agent and kills its commands; otherwise commands stop at their timeout.
- The stub engine is not a model. Real runs need the lisa-text library.
