# What lisa-text and lisa-image share: the GPU backend, the weight files, the tokenizer, pictures and the Metal kernels
# both dispatch. It has no library of its own: each engine compiles the sources it needs. This Makefile builds the bundles
# of kernels they embed, these and their own: build/text.lzma, build/image.lzma, and build/lisa.lzma, all of them, for lisa.
# Each engine keeps its kernels twice: kernels/metal, these, and kernels/amd, which only the HSA backend reads.
# make: the three. make kernels: the Metal sources compiled offline.
SHARED = $(wildcard src/kernels/metal/*/*.metal)
TEXT = $(wildcard ../lisa-text/src/kernels/metal/*/*.metal)
IMAGE = $(wildcard ../lisa-image/src/kernels/metal/*/*.metal)
# FLUX.2 klein's GGUF weights take lisa-text's prefill projections
GGUF = ../lisa-text/src/kernels/metal/linear/gguf_linear.metal
KERNELS = $(SHARED) $(TEXT) $(IMAGE)
CFLAGS = -O2 -Wall -Wno-c23-extensions -fno-common

all: build/text.lzma build/image.lzma build/lisa.lzma
# The Metal sources, compiled at run time (src/backends/metal/metal.m): lisa's kernels and the vendored ones (Apache-2.0, see
# NOTICE), minified with the headers they include (build/*.min) and compressed, embedded in metal.o
build/text.lzma: UNITS = $(SHARED) $(TEXT)
build/image.lzma: UNITS = $(SHARED) $(IMAGE) $(GGUF)
build/lisa.lzma: UNITS = $(KERNELS)
build/text.lzma: $(SHARED) $(TEXT)
build/image.lzma: $(SHARED) $(IMAGE) $(GGUF)
build/lisa.lzma: $(KERNELS)
build/%.lzma: $(wildcard src/kernels/metal/*/*.h ../lisa-text/src/kernels/metal/*/*.h) tools/names.txt build/kpack Makefile
	build/kpack tools/names.txt build/$*.min $@ $(UNITS)
build/kpack: tools/kpack.c
	@mkdir -p build
	clang $(CFLAGS) $< -lcompression -o $@

# make kernels: every unit compiled offline as lisa compiles it at run time, for errors and warnings at build time
kernels: $(KERNELS)
	@mkdir -p build/air
	for f in $(KERNELS); do xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Werror -Wno-sometimes-uninitialized -Isrc -I../lisa-text/src -c $$f -o build/air/unit.air || exit 1; done

clean:
	rm -rf build
.PHONY: all kernels clean
