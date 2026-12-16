# make: build/lisa, the command line. make lib: the engine as a library (include/lisa.h), build/liblisa.a to link and
# build/liblisa.dylib for an app that loads it at run time (dlopen); a release ships the second.
# make check: build/decode_check (see tools/decode_check.c). make kernels: the Metal sources compiled offline.
ENGINE = src/core/checks.c src/core/ops.c src/gguf/gguf.c src/tokenizer/tokenizer.c src/image/image.c $(wildcard src/models/qwen4/*.c) src/metal/metal.m
KERNELS = $(wildcard src/kernels/*/*.metal ../lisa-image/src/kernels/*/*.metal)
HDR = include/lisa.h $(wildcard src/*/*.h src/models/*/*.h)
CFLAGS = -O2 -Wall -Wno-c23-extensions -fno-common $(if $(CHECKS),-DLISA_CHECKS)

FRAMEWORKS = -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO
LINK = build/liblisa.a $(FRAMEWORKS)
build/lisa: src/main.c build/liblisa.a $(HDR)
	clang $(CFLAGS) src/main.c $(LINK) -o $@
build/decode_check: tools/decode_check.c build/liblisa.a include/lisa.h
	clang $(CFLAGS) -Iinclude tools/decode_check.c $(LINK) -o $@

# one object per source; the kernels' sources are embedded in metal.o, so the library needs no file at run time
OBJ = $(patsubst src/%,build/obj/%.o,$(ENGINE) src/lisa.c $(wildcard src/engine/*.c) src/chat.c)
build/obj/%.o: src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) -fobjc-arc -c $< -o $@
build/obj/metal/metal.m.o: build/kernels.lzma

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
# One object that exports the lisa_ interface, and what src/main.c uses for its errors and checks. The engine's other
# names (S, fail, rows...) stay out of the programs' namespace. -fno-common: without it, two globals of one name in two
# projects silently share their memory instead of failing to link.
EXPORT = _lisa_* _gpu_report _gpu_compile_s _check* _fatal
build/liblisa.a: $(OBJ)
	ld -r $(foreach s,$(EXPORT),-exported_symbol '$(s)') $^ -o build/liblisa.o
	rm -f $@; ar rcs $@ build/liblisa.o
# The same engine as a dynamic library, which exports the lisa_ interface alone: compiled for size and optimised as one,
# as the lisa command is (the top Makefile)
SMALL = -arch arm64 -mmacosx-version-min=26.0 -Oz -flto -fno-unwind-tables -fno-asynchronous-unwind-tables
build/liblisa.dylib: $(patsubst build/obj/%,build/dylib/%,$(OBJ))
	clang -dynamiclib $(SMALL) $^ -Wl,-exported_symbol,'_lisa_*' $(FRAMEWORKS) \
	  -Wl,-dead_strip,-x,-no_data_const,-no_function_starts,-no_compact_unwind,-no_data_in_code_info \
	  -install_name @rpath/liblisa.dylib -o $@
	codesign --force --sign - $@
build/dylib/%.o: src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) $(SMALL) -fobjc-arc -c $< -o $@
build/dylib/metal/metal.m.o: build/kernels.lzma
lib: build/liblisa.a build/liblisa.dylib
check: build/decode_check

clean:
	rm -rf build
.PHONY: lib check kernels clean
