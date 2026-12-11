# make: build/lisa, the command line. make lib: build/liblisa.a, the engine as a library (include/lisa.h).
# make check: build/decode_check (see tools/decode_check.c).
ENGINE = src/core/ops.c src/gguf/gguf.c src/tokenizer/tokenizer.c src/models/qwen4/qwen4.c src/metal/metal.m
KERNELS = src/metal/common.metal src/metal/linear.metal src/models/qwen4/qwen4.metal src/models/qwen4/dflash.metal
HDR = include/lisa.h $(wildcard src/*/*.h src/models/*/*.h)
CFLAGS = -O2 -Wall -Wno-unused-function

LINK = build/liblisa.a -framework Metal -framework Foundation
build/lisa: src/main.c build/liblisa.a $(HDR)
	clang $(CFLAGS) src/main.c $(LINK) -o $@
build/decode_check: tools/decode_check.c build/liblisa.a include/lisa.h
	clang $(CFLAGS) -Iinclude tools/decode_check.c $(LINK) -o $@

# one object per source; the kernels are embedded in metal.o, so the library needs no file at run time
OBJ = $(patsubst src/%,build/obj/%.o,$(ENGINE) src/lisa.c src/chat.c)
build/obj/%.o: src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) -fobjc-arc -c $< -o $@
build/obj/metal/metal.m.o: $(KERNELS)
build/liblisa.a: $(OBJ)
	rm -f $@; ar rcs $@ $^
lib: build/liblisa.a
check: build/decode_check

clean:
	rm -rf build
.PHONY: lib check clean
