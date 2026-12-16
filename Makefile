# lisa: local inference on Apple Silicon. `make` builds build/lisa, the one command (code, serve, run, image), on the
# lisa-core engine; each project also builds and tests on its own (lisa-code and lisa-serve against a stub engine).
# The whole program is compiled for size and optimised as one (-flto). DEBUG=1: -O2 and symbols; CHECKS=1: the engine's
# check switches (lisa-core/src/core/checks.h).
CORE = $(wildcard lisa-core/src/*/*.c lisa-core/src/models/*/*.c lisa-core/src/*/*.m) lisa-core/src/lisa.c lisa-core/src/chat.c
SRC = $(CORE) $(wildcard lisa-code/src/*.c lisa-serve/src/*.c lisa-cli/src/*.c lisa-cli/src/ui/*.c lisa-image/src/*.c) lisa-core/src/main.c
HDR = $(wildcard */include/*.h */src/*.h */src/*/*.h lisa-core/src/models/*/*.h) Makefile
CFLAGS = -Wall -Wno-c23-extensions -fno-common -fobjc-arc -Ilisa-core/include -Ilisa-cli/src -Ilisa-serve/src $(if $(CHECKS),-DLISA_CHECKS) \
	$(if $(DEBUG)$(CHECKS),-O2 -g,-Oz -flto -fno-unwind-tables -fno-asynchronous-unwind-tables)
SMALL = -Wl,-dead_strip,-x,-no_exported_symbols,-no_data_const,-no_function_starts,-no_compact_unwind,-no_data_in_code_info
OUT = build/$(if $(CHECKS),checks,$(if $(DEBUG),debug,obj))
OBJ = $(patsubst %,$(OUT)/%.o,$(SRC))

build/lisa$(if $(CHECKS),-checks,$(if $(DEBUG),-debug)): $(OBJ)
	clang $(CFLAGS) $^ $(if $(DEBUG)$(CHECKS),,$(SMALL)) -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -o $@
$(OUT)/%.o: % $(HDR)
	@mkdir -p $(@D)
	clang $(CFLAGS) $(MAIN) -c $< -o $@
$(OUT)/lisa-code/src/main.c.o: MAIN = -DMAIN=code_main
$(OUT)/lisa-serve/src/serve.c.o: MAIN = -DMAIN=serve_main
$(OUT)/lisa-core/src/main.c.o: MAIN = -DMAIN=run_main
$(OUT)/lisa-image/src/main.c.o: MAIN = -DMAIN=image_main
$(OUT)/lisa-core/src/metal/metal.m.o: lisa-core/build/kernels.lzma
lisa-core/build/kernels.lzma: FORCE
	@$(MAKE) -s -C lisa-core build/kernels.lzma

test:
	$(MAKE) -C lisa-cli test
	$(MAKE) -C lisa-code test
	$(MAKE) -C lisa-serve test
	$(MAKE) -C lisa-image test
clean:
	rm -rf build
	$(MAKE) -C lisa-core clean
	$(MAKE) -C lisa-code clean
	$(MAKE) -C lisa-serve clean
	$(MAKE) -C lisa-image clean
	$(MAKE) -C lisa-cli clean
FORCE:
.PHONY: test clean FORCE
