# lisa

Local inference on Apple Silicon, in plain C and Metal, with the tools built on it. One command:

```sh
make                 # builds build/lisa (and the engine library)
lisa                 # on a terminal: choose the command, the model and the context mode
lisa code --context smart
lisa serve --port 8080
lisa run -p "Hello" -n 64
make test            # lisa-cli, lisa-code and lisa-serve against the stub engine (no model needed)
```

| Project | What it is |
| --- | --- |
| [lisa-core](lisa-core) | The inference engine: Qwen 4 (`qwen4exp` GGUF) on Metal, MTP or DFlash2 speculative decoding, QSA long context, several sessions decoded together; `lisa run`. |
| [lisa-code](lisa-code) | A terminal coding agent with a classic and a smart (memory store, verified tasks) context mode; `lisa code` |
| [lisa-serve](lisa-serve) | An OpenAI-compatible HTTP server with tool calls, streaming and a prompt cache; `lisa serve` |
| [lisa-cli](lisa-cli) | The `lisa` command (a launcher when run alone, `lisa models`) that dispatches to the three; the terminal interface and the helpers code and serve share |

Each project has its own README and Makefile. Third-party attributions are in [NOTICE](NOTICE).
