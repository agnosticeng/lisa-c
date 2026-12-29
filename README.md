# lisa

Local inference in plain C, on Apple Silicon with Metal and, on Linux, on AMD's RDNA4 cards, with the tools
built on it. One command:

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

## Quick start on Linux

For a Radeon RX 9070 or 9070 XT, tested on Ubuntu 26.04 (HSA 7.1; older ones may not know these cards). Install `lisa` (in `~/.local/bin`; the same command updates it, and
installs it on a Mac too), download the model, serve it:

```sh
curl -fsSL https://raw.githubusercontent.com/agnosticeng/lisa-c/main/install.sh | sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF --include "*IQ3_XXS-0*.gguf" --include "ngram/*BF16*" --include "mmproj*"
lisa serve           # with --vision, it reads images too
```

`lisa serve` then answers on `http://127.0.0.1:8080/v1`, as OpenAI's API does:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

`lisa code` starts the coding agent in the current directory, `lisa run -c -p "Hello"` answers one prompt.

- `hf` is Hugging Face's command: `pip install -U huggingface_hub`, or `uv tool install huggingface_hub`.
- The download is 56 GB: the model, 15.5 GB, whose experts all fit a card of 16 GB, and its n-gram table, 41 GB. The table stays
  on the disk, where each token reads 16 short rows: on a fast NVMe drive it decodes as fast as from the RAM. Where unsloth's
  quants are in the cache already, their table (11.5 GB, less precise) serves without `ngram/`.
- `lisa code` and `lisa serve` take up to 8 sessions by default; `--sessions 4` makes a lone one 2 to 4 % faster.
- Images are off by default. `lisa serve --vision` takes them as `image_url` parts (`data:` URLs), and `lisa run --image photo.jpg -p "What is this?"`
  reads one: PNG, JPEG and GIF, made smaller past a megapixel (1024 x 1024 takes about a second). They need the model's `mmproj*` file
  (0.9 GB) and about 1 GB of memory, most of it the machine's.
- `lisa image` and LFM3 do not work on Linux yet.

## Build

On a Mac, `make` needs Xcode 26. On Linux it goes through HSA alone, without ROCm's HIP:

```sh
sudo apt install make gcc clang-21 clang lld-21 libhsa-runtime-dev rocm-device-libs-21 zstd   # Ubuntu 26.04
make                 # build/lisa, which compiles each kernel at its first use, into ~/.cache/lisa
make RELEASE=1       # build/release/lisa, with its kernels compiled: it needs only libhsa-runtime64 and libzstd where it runs
make lib             # build/release/liblisa-text.so and .a
```

A release holds the kernels that `IQ3_XXS` above and unsloth's `UD-IQ4_XS` use; another quantization has the missing ones
compiled at their first use, which takes clang and lld 21.

## Projects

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
tag builds that package and attaches its archive, for macOS and, but for `lisa-image`, for Linux. Only `lisa-cli` releases are marked as the latest: publish the others
with `gh release create --latest=false`.

Each project has its own README and Makefile. Third-party attributions are in [NOTICE](NOTICE).
