# lisa-cli

The `lisa` command, and the code the tools share: the terminal interface of `lisa code` and the helpers of
`lisa code` and `lisa serve`.

```sh
lisa                       # on a terminal: choose the command and a model
lisa code                  # the coding agent (the default command; see ../lisa-code)
lisa serve --port 8080     # the OpenAI-compatible server (see ../lisa-serve)
lisa run -p "Hello" -n 64  # the engine's own generation command (see ../lisa-text)
lisa image -p "A red fox"  # an image from a prompt (see ../lisa-image; -i FILE edits one)
lisa models                # the supported models in the Hugging Face cache, as -m takes them
```

`lisa` alone on a terminal shows its pickers (↑↓, j/k or a digit, Enter; Esc quits): the command; a model, from
the GGUF quants of the Hugging Face cache (`~/.cache/huggingface/hub`) whose architecture the engine runs (Qwen 4, LFM3),
the default first (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`; on Linux `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS`). It then runs the
command as if it had been typed with `-m` (and `-c` for `run`). For `serve` with a model that reads images it first asks whether to (`--vision`). For `image` it asks for the size, then the prompt.

## Layout

| Path | What it is |
| --- | --- |
| `src/lisa.c` | `main`: the commands, `lisa models` and the launcher |
| `src/util.h`, `src/util.c` | Buffers, files, processes and time, shared by code and serve |
| `src/ui.h` | The terminal interface's API (used by lisa-code and the launcher) |
| `src/ui/term.c` | Terminal modes and signals; the screen: fixed header, scrollable transcript, live rows at the bottom; input and scroll keys |
| `src/ui/text.c` | Display widths (UTF-8, wide characters, escape sequences), fitting, wrapping, number formats |
| `src/ui/markdown.c` | Markdown rendering: inline styles, headings, lists, quotes, code blocks, tables |
| `src/ui/editor.c` | The input box: multi-line editing, history, the `/` and `@` popups, the status line |
| `src/ui/turn.c` | A model turn: spinner, collapsed reasoning, streamed text, prefill and decode speeds |
| `src/ui/calls.c` | Tool calls and their results: status dots, truncated output, numbered diffs, grouped loop rows |
| `src/ui/screens.c` | Welcome box, help, pickers and folds (Ctrl-R) |

On a terminal the interface takes the whole window, on the terminal's alternate screen (the shell's screen comes
back intact on exit, Ctrl-C and fatal signals). The welcome box stays fixed at the top, the input box and status line
on the last rows, and the conversation scrolls between them: mouse wheel, PgUp/PgDn, Shift+↑/↓; sending a message
goes back to the end. With the mouse wheel captured, text is selected with Option-drag (Terminal, iTerm2) or
Shift-drag (most others). When stdin or stdout is not a terminal everything is plain text, line by line, for scripts
and tests.

## Build and test

```sh
make         # build/stub/lisa, against the stub engine (scripted replies, no model)
make test    # text helpers; help and dispatch; `lisa models` on a fake cache; the launcher in a pseudo-terminal
```

In the stub build `lisa run` and `lisa image` are stand-ins that print their arguments (`tests/run_main.c`): they need
the engine itself. The real `lisa`, on lisa-text, is built by the repository's Makefile.
