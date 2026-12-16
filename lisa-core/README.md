# lisa-core

What the engines share: [lisa-text](../lisa-text) (Qwen 4, LFM3) and [lisa-image](../lisa-image) (images from prompts). It holds the
GPU backend and the Metal kernels both use, the weight files, the tokenizer and the preparation of pictures, in plain C but for the
Metal backend. It is not a library of its own: each engine compiles the sources it needs into its library, so an app can
load either one without the other.

| Path | Role |
| --- | --- |
| `src/kernels/` | The Metal kernels both engines dispatch, Splash's but for the files named as lisa's here (see NOTICE): |
| `src/kernels/abi/`, `common/` | The parameters shared with the host, the tiles' code; lisa's `prelude.h`, before each of its own files |
| `src/kernels/vision/` | The vision tower: patches, positions, its dense projections and attention |
| `src/kernels/linear/` | lisa's `weights.metal` (the weights re-tiled for the projections, rows in bf16) |
| `src/metal/` | The Metal backend (`metal.m`, the only Objective-C) |
| `src/core/` | `gpu.h` backend interface, `ops` dispatch helpers (scratch, row tables, projections), `checks` the `LISA_*` switches, `util.h` |
| `src/gguf/` | GGUF parsing and mapping (one or two shards, Hugging Face cache ids); a safetensors draft |
| `src/tokenizer/` | Byte-level BPE with the Qwen pre-tokenizer |
| `src/image/` | A picture file as the resized RGB rows the tower reads |
| `tools/kpack.c`, `tools/names.txt` | Packs the kernels' sources for embedding; the identifiers that keep their names |

Another GPU API is another backend and its kernels; the core and the models' graphs do not change.

## The kernels

The kernels are compiled at run time from their Metal sources, embedded in the library as text (no metallib; without
comments, shortened and LZMA-compressed): a library a source file, built at the first dispatch of one of its kernels, so a
kernel nothing dispatches is never compiled; Apple's shader cache keeps them across runs. `make kernels` compiles
them all offline, for errors at build time.

An engine's own kernels are in its `src/kernels`, under the same names for the folders. Each library embeds the bundle of
the shared ones and its own, and the `lisa` command that of all: `build/text.lzma`, `build/image.lzma` and `build/lisa.lzma`,
which `make` builds; the engines' Makefiles do it themselves. A kernel that a second engine starts to use moves here.
