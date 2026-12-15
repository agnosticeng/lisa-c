# make: build/lisa, the command line. make lib: build/liblisa.a, the engine as a library (include/lisa.h).
# make check: build/decode_check (see tools/decode_check.c). make kernels: the Metal sources compiled offline.
ENGINE = src/core/checks.c src/core/ops.c src/gguf/gguf.c src/tokenizer/tokenizer.c $(wildcard src/models/qwen4/*.c) src/metal/metal.m
PRELUDE = src/kernels/common/prelude.h
LISA_SRC = $(addprefix src/kernels/,linear/weights.metal model/sampling.metal model/qwen4.metal draft/dflash.metal draft/tree.metal)
KERNELS = $(PRELUDE) $(LISA_SRC)
HDR = include/lisa.h $(wildcard src/*/*.h src/models/*/*.h)
CFLAGS = -O2 -Wall -fno-common

LINK = build/liblisa.a -framework Metal -framework Foundation
build/lisa: src/main.c build/liblisa.a $(HDR)
	clang $(CFLAGS) src/main.c $(LINK) -o $@
build/decode_check: tools/decode_check.c build/liblisa.a include/lisa.h
	clang $(CFLAGS) -Iinclude tools/decode_check.c $(LINK) -o $@

# one object per source; the kernels' sources are embedded in metal.o, so the library needs no file at run time
OBJ = $(patsubst src/%,build/obj/%.o,$(ENGINE) src/lisa.c $(wildcard src/engine/*.c) src/chat.c)
build/obj/%.o: src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) -fobjc-arc -c $< -o $@
build/obj/metal/metal.m.o: build/kernels.deflate

# The Metal sources, compiled at run time (src/metal/metal.m): lisa's kernels (LISA_SRC, each after PRELUDE)
# and the vendored ones (the rest of src/kernels, Apache-2.0, see NOTICE), each file as "\1path\n" then its text and a newline, by the paths their includes use
VENDOR_SRC = $(filter-out $(LISA_SRC),$(wildcard src/kernels/*/*.metal))
VENDOR_HDR = $(filter-out $(PRELUDE),$(wildcard src/kernels/abi/*.h src/kernels/common/*.h))
build/kernels.src: $(KERNELS) $(VENDOR_SRC) $(VENDOR_HDR) Makefile # a file moved keeps its date: the list is the Makefile's
	@mkdir -p build
	@for f in $(KERNELS) $(VENDOR_SRC) $(VENDOR_HDR); do printf '\001%s\n' "$${f#src/}"; cat $$f; echo; done > $@
# embedded without comments and redundant blanks (build/kernels.min), as raw DEFLATE (tools/kpack.c)
build/kernels.deflate: build/kernels.src build/kpack
	build/kpack build/kernels.src build/kernels.min $@
build/kpack: tools/kpack.c
	@mkdir -p build
	clang $(CFLAGS) $< -lcompression -o $@

# make kernels: every unit compiled offline as lisa compiles it at run time, for errors and warnings at build time
kernels: $(KERNELS) $(VENDOR_SRC) $(VENDOR_HDR)
	@mkdir -p build/air
	for f in $(LISA_SRC); do cat $(PRELUDE) $$f > build/air/unit.metal && \
		xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -c build/air/unit.metal -o build/air/unit.air || exit 1; done
	for f in $(VENDOR_SRC); do xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -Isrc -c $$f -o build/air/unit.air || exit 1; done
# One object that exports the lisa_ interface, and what src/main.c uses for its errors and --debug. The engine's other
# names (S, fail, rows...) stay out of the programs' namespace. -fno-common: without it, two globals of one name in two
# projects silently share their memory instead of failing to link.
EXPORT = _lisa_* _gpu_report _gpu_prof _gpu_compile_s _dbg _die_jmp _die_msg
build/liblisa.a: $(OBJ)
	ld -r $(foreach s,$(EXPORT),-exported_symbol '$(s)') $^ -o build/liblisa.o
	rm -f $@; ar rcs $@ build/liblisa.o
lib: build/liblisa.a
check: build/decode_check

clean:
	rm -rf build
.PHONY: lib check kernels clean
