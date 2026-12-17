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
| [lisa-text](lisa-text) | The text engine: Qwen 4 (`qwen4exp` GGUF) on Metal, MTP or DFlash2 speculative decoding, QSA long context; LFM3 1.7B (`lfm3` GGUF); several sessions decoded together; `lisa run`. |
| [lisa-core](lisa-core) | What the two engines share: the GPU backend, the Metal kernels both use, weight files, the tokenizer, pictures |
| [lisa-code](lisa-code) | A terminal coding agent that works in place and compacts long conversations; `lisa code` |
| [lisa-serve](lisa-serve) | An OpenAI-compatible HTTP server with tool calls, streaming and a prompt cache; `lisa serve` |
| [lisa-image](lisa-image) | Images from a prompt, or from a prompt and pictures, with Qwen-Image-2.1-Turbo (its weights are for non-commercial use); from a prompt with FLUX.2 klein 4B in 4 bits, on iOS too; `lisa image` |
| [lisa-cli](lisa-cli) | The `lisa` command (a launcher when run alone, `lisa models`) that dispatches to the others; the terminal interface and the helpers code and serve share |

## Releases

Three packages are released, each with its own version and its own tag, `<package>-v<version>`. A release bumps only the
packages whose contents changed; the others keep their version.

| Package | Release it when these change |
| --- | --- |
| `lisa-text` | `lisa-text`, or what it uses of `lisa-core` |
| `lisa-image` | `lisa-image`, or what it uses of `lisa-core` |
| `lisa-cli` | `lisa-cli`, `lisa-code` or `lisa-serve`; also either engine, to ship its change in `lisa`, which has both built in |

Changes to tests or docs alone release nothing. `git log <package>-v<version>.. -- lisa-image lisa-core` lists what is new
since a package's last release (up to `v0.0.6`, one tag released the three together). Publishing a GitHub release on the
tag builds that package and attaches its archive. Only `lisa-cli` releases are marked as the latest: publish the others
with `gh release create --latest=false`.

Each project has its own README and Makefile. Third-party attributions are in [NOTICE](NOTICE).
