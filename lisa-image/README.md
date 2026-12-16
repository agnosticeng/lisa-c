# lisa-image

Images from a prompt, or from a prompt and pictures, on Apple Silicon, with [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo), in
plain C and Metal on lisa-core's GPU backend. `lisa image`:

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

Not supported: the 2.1 checkpoint that is not Turbo, quantized weights, `lisa serve`.

## As a library

`make lib` builds `build/liblisa-image.dylib`, which a release ships with its interface, `include/lisa-image.h`; `make
release` the rest of it: `liblisa-image.a`, to link, and `LisaImage.xcframework`, the same for Xcode and Swift packages
(macOS alone: no iPhone or iPad has the memory). It needs
no other file than the model's, and macOS 26.

```c
if (lisa_draw_load(NULL)) puts(lisa_draw_error());            // from the Hugging Face cache; or a directory
uint8_t *rgba = malloc(1024 * 1024 * 4);
lisa_draw_request r = {.prompt = "A red fox", .width = 1024, .height = 1024, .seed = 1};
if (lisa_draw(&r, rgba)) puts(lisa_draw_error());             // blocks; r.progress follows the steps, or stops it
lisa_draw_png("fox.png", rgba, 1024, 1024);
```

An edit takes the pictures as the contents of their files:

```c
lisa_draw_image pictures[] = {{bytes, size}};
lisa_draw_edit_request e = {.draw = {.prompt = "Make it night", .seed = 1}, .images = pictures, .count = 1};
if (lisa_draw_fit(&pictures[0], 1024, &e.draw.width, &e.draw.height)) puts(lisa_draw_error()); // to keep its proportions
if (lisa_draw_edit(&e, rgba)) puts(lisa_draw_error());        // rgba holds width * height * 4 bytes
```

It draws any number of images, of any sizes, one at a time. Memory: about 19 GB at 1024x1024 and 30 GB at 2048x2048, and
17 GB more for the first second or two, as the text encoder gives way to the transformer; under 1 GB between images. An
edit takes up to 26 GB and 34 GB, and as much more at its start, for up to four seconds: 48 GB at most.

## How it works

1. The text encoder (`src/encoder.c`), Qwen3-VL 8B's language model, runs once over the prompt; its memory is then freed.
2. The diffusion transformer (`src/transformer.c`), 32 blocks, runs 8 steps from noise. The prompt's keys and values are
   the same at every step, so they are computed once. Attention is over the whole image: time grows faster than pixels.
3. The image decoder (`src/vae.c`), a convolutional net, turns the latents into pixels in one piece, without tiles.

An edit's pictures go in twice. The text encoder sees them: its vision tower (`src/vision.c`) makes rows of the prompt of
them. The transformer reads their latents, which the decoder's counterpart (`src/vae.c`) makes, in those rows' places.
They come before the image, at time 0, so that their keys and values too are computed once.

Weights are bf16, read from the mapped files in place; sums are kept in fp32.

| Path | Role |
| --- | --- |
| `include/lisa-image.h`, `src/draw.c` | The library's interface: the loop over the steps, the memory the stages share |
| `src/main.c` | The command line, over that interface |
| `src/weights.c`, `src/tokens.c` | The checkpoint's safetensors files and its `tokenizer.json` |
| `src/layers.c` | The dispatches both transformers share |
| `src/picture.c` | The pictures of an edit: decoded by the system, resized as Pillow does |
| `src/noise.c` | PyTorch's CPU generator, so that a seed means what it means there |
| `src/png.c` | The PNG file, through ImageIO |
| `src/kernels/image/` | The kernels lisa-core does not have: `attention`, `layers`, `conv` |
| `tests/` | `make test`: the noise, the PNG writer, pictures read and resized, the library's interface, the command line; no model needed. `make test-model`: the library drawing and editing several images |

lisa-core's build packs the kernels, so a new identifier of Metal's library goes in `lisa-core/tools/names.txt`.

## Checking against the reference

A build with `make CHECKS=1` writes every stage's values to `LISA_IMAGE_DUMP=DIR` (`tokens`, `text`, `noise`, for an edit `picture0`, `vision0` in bf16 and `reference`,
`velocity0` to `7`, `latent`, `pixels`; raw fp32) and reads `text`, `reference` and `latent` from `LISA_IMAGE_FEED=DIR` in place of its
own. `LISA_IMAGE_POISON=1` fills the memory a stage starts from with NaNs: the image must not change. `LISA_PROF=1` prints the GPU time of each kernel.
