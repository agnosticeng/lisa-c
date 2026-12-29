# `make` on Linux: build/lisa (code, serve, run), for an RDNA4 Radeon (gfx1201) through HSA; lisa-image is not there yet.
# Needs gcc 14, libhsa-runtime-dev and, for the kernels, clang and lld 21 with the ROCm device libraries; a release also zstd.
# RELEASE=1: build/release/lisa, for any x86-64-v3 processor, which holds its kernels: the sources, and the code of those in
# lisa-text/src/kernels/amd/compiled.txt. Without it the sources are read where they are, each kernel compiled at its first use.
# make lib: lisa-text as a library with its kernels in it, build/release/liblisa-text.a and .so (lisa-text/include/lisa.h).
# CHECKS=1: the engine's check switches (lisa-core/src/core/checks.h).
CORE = $(filter-out %/image.c,$(wildcard lisa-core/src/*/*.c)) $(wildcard lisa-core/src/backends/hsa/*.c lisa-core/src/backends/hsa/linux/*.c)
TEXT = $(wildcard lisa-text/src/*/*.c lisa-text/src/models/*/*.c) lisa-text/src/lisa.c lisa-text/src/chat.c lisa-text/src/main.c
SRC = $(CORE) $(TEXT) $(wildcard lisa-code/src/*.c lisa-serve/src/*.c lisa-cli/src/*.c lisa-cli/src/ui/*.c)
HDR = $(wildcard */include/*.h */src/*.h */src/*/*.h lisa-text/src/models/*/*.h lisa-core/src/backends/hsa/*.h lisa-core/src/backends/hsa/linux/*.h) Makefile linux.mk
DIR = build/$(if $(RELEASE),release,linux$(if $(CHECKS),-checks))
PACK = build/release/kernels.zst
CFLAGS = -std=gnu2x -O2 -march=$(if $(RELEASE),x86-64-v3,native) -Wall -Wno-unused-result -Wno-format-truncation -Wno-maybe-uninitialized -fno-common -DLISA_NO_IMAGE $(if $(RELEASE),-fPIC) $(if $(CHECKS),-DLISA_CHECKS) \
  -Ilisa-core/src/backends/hsa/linux -include linux.h -Ilisa-text/include -Ilisa-cli/src -Ilisa-serve/src \
  $(if $(RELEASE),-DKERNEL_PACK='"$(PACK)"',-DKERNEL_ROOTS='"$(CURDIR)/lisa-core/src:$(CURDIR)/lisa-text/src"')
OBJ = $(patsubst %,$(DIR)/%.o,$(SRC))

$(if $(RELEASE)$(CHECKS),$(DIR)/lisa,build/lisa): $(OBJ)
	gcc $^ $(if $(RELEASE),-s) -lhsa-runtime64 -lm -lpthread -o $@
$(DIR)/%.o: % $(HDR)
	@mkdir -p $(@D)
	gcc $(CFLAGS) $(MAIN) -c $< -o $@
$(DIR)/lisa-code/src/main.c.o: MAIN = -DMAIN=code_main
$(DIR)/lisa-serve/src/serve.c.o: MAIN = -DMAIN=serve_main
$(DIR)/lisa-text/src/main.c.o: MAIN = -DMAIN=run_main
$(if $(RELEASE),$(DIR)/lisa-core/src/backends/hsa/kernels.c.o: $(PACK))

# Both export the lisa_ interface alone
ENGINE = $(patsubst %,$(DIR)/%.o,$(CORE) $(filter-out %/main.c,$(TEXT)))
lib:
	$(MAKE) RELEASE=1 build/release/liblisa-text.a build/release/liblisa-text.so
build/release/liblisa-text.a: $(ENGINE)
	ld -r $^ -o build/release/liblisa-text.o
	objcopy -w --keep-global-symbol='lisa_*' build/release/liblisa-text.o
	rm -f $@; ar rcs $@ build/release/liblisa-text.o
build/release/liblisa-text.so: $(ENGINE)
	echo '{ global: lisa_*; local: *; };' > build/release/exports
	gcc -shared -s $^ -Wl,--version-script=build/release/exports -Wl,-soname,liblisa-text.so -Wl,-z,defs -lhsa-runtime64 -lm -lpthread -o $@

# The kernels a release holds
KEYS = lisa-text/src/kernels/amd/compiled.txt
$(PACK): build/hsapack $(KEYS) $(wildcard lisa-*/src/kernels/amd/*/*)
	@mkdir -p $(@D)
	@mkdir -p build/cache
	XDG_CACHE_HOME=$(CURDIR)/build/cache LISA_KERNELS=lisa-core/src:lisa-text/src build/hsapack $(KEYS) $(@:.zst=.bin)
	zstd -19 -qf $(@:.zst=.bin) -o $@
build/hsapack: lisa-core/tools/hsapack.c lisa-core/src/backends/hsa/kernels.c lisa-core/src/backends/hsa/source.c $(HDR)
	@mkdir -p build
	gcc -std=gnu2x -D_GNU_SOURCE -O2 -Wall -Wno-format-truncation -Wno-unused-result lisa-core/tools/hsapack.c lisa-core/src/backends/hsa/kernels.c lisa-core/src/backends/hsa/source.c -o $@
kernels: $(PACK)

test:
	$(MAKE) -C lisa-cli test
	$(MAKE) -C lisa-code test
	$(MAKE) -C lisa-serve test
	bash lisa-core/tests/hsa_kernels.sh build/kernels
clean:
	rm -rf build lisa-core/build lisa-cli/build lisa-code/build lisa-serve/build
.PHONY: lib kernels test clean
