# lisa

Local inference on Apple Silicon, in plain C and Metal, with the tools built on it. One command:

```sh
make                 # builds build/lisa
lisa                 # on a terminal: choose the command and the model
lisa code
lisa serve --port 8080
lisa run -p "Hello" -n 64
lisa image -p "A red fox in the snow" -o fox.png
lisa image -i fox.png -p "Make it night"
make test            # the tests of lisa-cli, lisa-code, lisa-serve (stub engine) and lisa-image; no model needed
```

| Project | What it is |
| --- | --- |
| [lisa-text](lisa-text) | The text engine: Qwen 4 (`qwen4exp` GGUF) on Metal, MTP or DFlash2 speculative decoding, QSA long context, several sessions decoded together; `lisa run`. |
| [lisa-core](lisa-core) | What the two engines share: the GPU backend, the Metal kernels both use, weight files, the tokenizer, pictures |
| [lisa-code](lisa-code) | A terminal coding agent that works in place and compacts long conversations; `lisa code` |
| [lisa-serve](lisa-serve) | An OpenAI-compatible HTTP server with tool calls, streaming and a prompt cache; `lisa serve` |
| [lisa-image](lisa-image) | Images from a prompt, or from a prompt and pictures, with Qwen-Image-2.1-Turbo (its weights are for non-commercial use); `lisa image` |
| [lisa-cli](lisa-cli) | The `lisa` command (a launcher when run alone, `lisa models`) that dispatches to the others; the terminal interface and the helpers code and serve share |

Each project has its own README and Makefile. Third-party attributions are in [NOTICE](NOTICE).
