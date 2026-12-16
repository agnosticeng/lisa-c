# lisa-core

What the engines share: [lisa-text](../lisa-text) (Qwen 4) and [lisa-image](../lisa-image) (images from prompts). It holds the
GPU backend and its Metal kernels, the weight files, the tokenizer and the preparation of pictures, in plain C but for the
Metal backend. It is not a library of its own: each engine compiles the sources it needs into its library, so an app can
load either one without the other.

| Path | Role |
| --- | --- |
| `src/kernels/` | Every Metal kernel, by subject; Splash's but for the files named as lisa's here (see NOTICE): |
| `src/kernels/abi/`, `common/` | The parameters shared with the host, the tiles' code; lisa's `prelude.h`, before each of its own files |
| `src/kernels/linear/` | Projections, and lisa's `weights.metal` (the weights re-tiled for them) |
| `src/kernels/attention/` | Attention, its block indexer, RoPE, the key/value pages' commits |
| `src/kernels/recurrent/` | The gated delta rule, prompt and decode, and its cached states' codec |
| `src/kernels/experts/` | Routing, grouping and the expert passes |
| `src/kernels/model/` | Hyper-connections, the n-gram embedding; lisa's `qwen4.metal` (embedding, PLE, norms, copies) and `sampling.metal` |
| `src/kernels/vision/` | The vision tower: patches, positions, its dense projections and attention |
| `src/kernels/draft/` | lisa's DFlash2 draft: its layers (`dflash.metal`), its verify tree (`tree.metal`) |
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

One bundle holds the kernels of both engines, lisa-image's own included (`../lisa-image/src/kernels`), and each library embeds
it whole. `make` builds it (`build/kernels.lzma`); the engines' Makefiles do it themselves.
