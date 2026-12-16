# What lisa-text and lisa-image share: the GPU backend, the weight files, the tokenizer, pictures and the Metal kernels.
# It has no library of its own: each engine compiles the sources it needs. This Makefile builds what they embed.
# make: build/kernels.lzma. make kernels: the Metal sources compiled offline.
KERNELS = $(wildcard src/kernels/*/*.metal ../lisa-image/src/kernels/*/*.metal)
CFLAGS = -O2 -Wall -Wno-c23-extensions -fno-common

# The Metal sources, compiled at run time (src/metal/metal.m): lisa's kernels and the vendored ones (Apache-2.0, see
# NOTICE), minified with the headers they include (build/kernels.min) and compressed, embedded in metal.o
build/kernels.lzma: $(KERNELS) $(wildcard src/kernels/*/*.h) tools/names.txt build/kpack
	build/kpack tools/names.txt build/kernels.min $@ $(KERNELS)
build/kpack: tools/kpack.c
	@mkdir -p build
	clang $(CFLAGS) $< -lcompression -o $@

# make kernels: every unit compiled offline as lisa compiles it at run time, for errors and warnings at build time
kernels: $(KERNELS)
	@mkdir -p build/air
	for f in $(KERNELS); do xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Werror -Wno-sometimes-uninitialized -Isrc -c $$f -o build/air/unit.air || exit 1; done

clean:
	rm -rf build
.PHONY: kernels clean
