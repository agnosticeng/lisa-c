# lisa-image

Images from a prompt, or from a prompt and pictures, on Apple Silicon, with [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo), in
plain C and Metal on lisa-core's GPU backend; on an iPhone or iPad too, with [FLUX.2 klein 4B](#flux2-klein-4b). `lisa image`:

```sh
hf download Qwen/Qwen-Image-2.1-Turbo      # 32.4 GB
lisa image -p "A red fox sitting in fresh snow at sunrise" -o fox.png
lisa image -p "..." --size 2752x1536 --seed 7
lisa image -i fox.png -p "Make it night, with a full moon"
lisa image -i fox.png -i teapot.jpg -p "Put the teapot from <image2> in the snow in front of the fox from <image1>"
```

**The weights are under the Qwen Research License: non-commercial use only.** lisa's own licence does not change that.

The model is made for about 4 megapixels: 2048x2048, 2400x1792, 2528x1696, 2752x1536 and their
portrait forms. Other sizes work when both sides are multiples of 32, from 256 up to 4.6 megapixels in all. Detailed
prompts of several sentences give the best images. The same seed, size and prompt give the same image; another size
gives another composition, not a smaller copy.

The default is 1024x1024, much faster and still sharp (`--size 2048` is a square). On an M5 Max, start to finish:

| Size | Time | |
| --- | --- | --- |
| 512x512 | 3 s | lettering comes out garbled |
| 768x768 | 7 s | |
| 1280x736 | 14 s | |
| 1024x1024 | 15 s | the default |
| 1536x1536 | 43 s | |
| 2048x2048 | 95 s | the most detail |

## FLUX.2 klein 4B

[FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) draws in 4 steps, from a prompt alone, in 4
bits: unsloth's GGUF files of its transformer and of its text encoder, Qwen3 4B, with the reference's image decoder
(bf16) and tokenizer. About 5 GB on disk, under 4 GB of memory at 1024x1024: it is the model of iPhones and iPads, and
of Macs with little memory. Apache 2.0.

```sh
hf download unsloth/FLUX.2-klein-4B-GGUF flux-2-klein-4b-Q4_K_M.gguf   # 2.6 GB
hf download unsloth/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf                  # 2.5 GB
hf download black-forest-labs/FLUX.2-klein-4B vae/diffusion_pytorch_model.safetensors tokenizer/tokenizer.json
lisa image -m black-forest-labs/FLUX.2-klein-4B -p "A red fox sitting in fresh snow at sunrise" -o fox.png
```

`-m black-forest-labs/FLUX.2-klein-4B:Q8_0` takes another of unsloth's quantizations, for both GGUF files; Q4_K_M is the
one checked against the reference. An app gives a directory
instead, which holds the two GGUF files (`flux-2-klein-*.gguf`, `Qwen3-4B-*.gguf`), `vae/` and `tokenizer/`.

Sizes are as Qwen-Image's, multiples of 32; on an iPhone or iPad 1024x1024 pixels at most (`LISA_DRAW_AREA_MAX_IOS`). On an M5 Max, start to finish, the memory at its peak:

| Size | Time | Memory |
| --- | --- | --- |
| 512x512 | 2.2 s | 3.3 GB |
| 768x768 | 3.4 s | 3.4 GB |
| 1024x1024 | 6.1 s | 3.8 GB |
| 1536x1536 | 16 s | 8.0 GB, the image decoder's: Macs alone |

The text encoder's weights and then the transformer's are repacked, for the GPU's matrix tiles, into the memory the
image decoder later takes; the GGUF files stay mapped, a window of them wired at a time. On an iOS device with the
memory for them besides (at most 55% of its RAM: not an 8 GB iPhone), the repacked weights, 4 GB, stay from one image
to the next until two seconds after the last, sparing each image after the first the 6 s an iPhone takes to read and
repack them; on a Mac that saves nothing measurable. Compared with the reference
(diffusers, fed the same 4-bit weights dequantized), the velocities agree to a cosine of 0.9998 and the pixels to
0.99993; the 4 bits themselves move the image more than that (`src/klein/`).

## Editing

`-i` gives a picture to start from, up to four; the prompt says what to change, or what to make of them, and calls them
`<image1>`, `<image2>` and so on, in their order. Any format macOS reads does (PNG, JPEG, HEIC, WebP...), with its
transparency; a picture is turned upright and converted to sRGB. Neither side may be more than 16 times the other.

The model reads every picture at about one megapixel, whatever its size and the result's. Without `--size`, the result has
the proportions of the last picture, at about 1024x1024 pixels; `--size 2048` keeps them at about 2048x2048, and
`--size 1024x1024` does not. A picture costs time and memory, as the image's rows read its rows at every step. On an M5 Max:

| Pictures | 1024x1024 | Memory during the steps | 2048x2048 | Memory during the steps |
|---|---|---|---|---|
| 0 | 15 s | 19 GB | | 30 GB |
| 1 | 19 s | 20 GB | 118 s | 34 GB |
| 4 | 37 s | 26 GB | 157 s | 34 GB |

The first step is the longest: it also reads the pictures.

Not supported: the 2.1 checkpoint that is not Turbo, Qwen-Image's quantized weights, editing with FLUX.2 klein, `lisa serve`.

## As a library

`make lib` builds `build/liblisa-image.dylib`, which a release ships with its interface, `include/lisa-image.h`; `make
release` the rest of it: `liblisa-image.a`, to link, and `LisaImage.xcframework`, the same for Xcode and Swift packages,
for macOS, iOS and the iOS simulator (which has no Metal 4: it builds there, and draws on a device). It needs no other
file than the model's, and macOS 26 or iOS 26; on iOS an A17 Pro or later, and FLUX.2 klein, whose 3.3 to 3.8 GB want
the `com.apple.developer.kernel.increased-memory-limit` entitlement on an 8 GB device.

```c
if (lisa_draw_load(NULL)) puts(lisa_draw_error());            // from the Hugging Face cache; or a directory
uint8_t *rgba = malloc(1024 * 1024 * 4);
lisa_draw_request r = {.prompt = "A red fox", .width = 1024, .height = 1024, .seed = 1};
if (lisa_draw(&r, rgba)) puts(lisa_draw_error());             // blocks; r.progress follows the steps, or stops it
lisa_draw_png("fox.png", rgba, 1024, 1024);
lisa_draw_unload();                                           // memory given back; another model may load
```

An edit takes the pictures as the contents of their files:

```c
lisa_draw_image pictures[] = {{bytes, size}};
lisa_draw_edit_request e = {.draw = {.prompt = "Make it night", .seed = 1}, .images = pictures, .count = 1};
if (lisa_draw_fit(&pictures[0], 1024, &e.draw.width, &e.draw.height)) puts(lisa_draw_error()); // to keep its proportions
if (lisa_draw_edit(&e, rgba)) puts(lisa_draw_error());        // rgba holds width * height * 4 bytes
```

It draws any number of images, of any sizes, one at a time. Memory, for Qwen-Image: about 19 GB at 1024x1024 and 30 GB at 2048x2048, and
17 GB more for the first second or two, as the text encoder gives way to the transformer; under 1 GB between images. An
edit takes up to 26 GB and 34 GB, and as much more at its start, for up to four seconds: 48 GB at most.

## How it works

Each model has its own directory, `src/qwen/` and `src/klein/`, with the same three stages. Qwen-Image's:

1. The text encoder (`src/qwen/encoder.c`), Qwen3-VL 8B's language model, runs once over the prompt; its memory is then freed.
2. The diffusion transformer (`src/qwen/transformer.c`), 32 blocks, runs 8 steps from noise. The prompt's keys and values are
   the same at every step, so they are computed once. Attention is over the whole image: time grows faster than pixels.
3. The image decoder (`src/qwen/vae.c`), a convolutional net, turns the latents into pixels in one piece, without tiles.

An edit's pictures go in twice. The text encoder sees them: its vision tower (`src/qwen/vision.c`) makes rows of the prompt of
them. The transformer reads their latents, which the decoder's counterpart (`src/qwen/vae.c`) makes, in those rows' places.
They come before the image, at time 0, so that their keys and values too are computed once.

Weights are bf16, read from the mapped files in place; sums are kept in fp32.

FLUX.2 klein's: Qwen3 4B's first 27 layers over the prompt in its chat template, padded to 512 tokens, three of their
outputs side by side (`src/klein/encoder.c`); 5 double-stream and 20 single-stream blocks for 4 steps
(`src/klein/transformer.c`), whose modulations depend on the step alone and are computed once; and the image decoder,
FLUX.2's own (`src/klein/vae.c`).

| Path | Role |
| --- | --- |
| `include/lisa-image.h`, `src/draw.c` | The library's interface, which opens one model or the other |
| `src/qwen/qwen.c`, `src/klein/klein.c` | Each model's files, its loop over the steps, the memory its stages share |
| `src/main.c` | The command line, over that interface |
| `src/weights.c`, `src/tokens.c` | The checkpoint's safetensors files and its `tokenizer.json` |
| `src/layers.c` | The dispatches both transformers share |
| `src/picture.c` | The pictures of an edit: decoded by the system, resized as Pillow does |
| `src/noise.c` | PyTorch's CPU generator, so that a seed means what it means there |
| `src/png.c` | The PNG file, through ImageIO |
| `src/kernels/metal/image/` | The kernels lisa-core does not have: `attention`, `layers`, `conv`, `klein` |
| `tests/` | `make test`: the noise, the PNG writer, pictures read and resized, the library's interface, the command line; no model needed. `make test-model`: the library drawing and editing several images |

lisa-core's build packs the kernels, so a new identifier of Metal's library goes in `lisa-core/tools/names.txt`.

## Checking against the reference

A build with `make CHECKS=1` writes every stage's values to `LISA_IMAGE_DUMP=DIR` (`tokens`, `text`, `noise`, for an edit `picture0`, `vision0` in bf16 and `reference`,
`velocity0` to `7`, `latent`, `pixels`; raw fp32) and reads `text`, `reference` and `latent` from `LISA_IMAGE_FEED=DIR` in place of its
own. `LISA_IMAGE_POISON=1` fills the memory a stage starts from with NaNs: the image must not change. `LISA_PROF=1` prints the GPU time of each kernel.
