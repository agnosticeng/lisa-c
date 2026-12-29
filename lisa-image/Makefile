# make        the command alone: build/lisa-image (the root Makefile builds it into lisa, as `lisa image`)
# make lib    build/liblisa-image.dylib, for an app that loads it at run time (include/lisa-image.h)
# make release   what a release ships beside it: build/release/liblisa-image.a and build/LisaImage.xcframework, for macOS,
#             iOS and the iOS simulator (../lisa-core/tools/library.mk). An iPhone or iPad draws with FLUX.2 klein 4B in
#             4 bits; Qwen-Image needs a Mac's memory
# make test   the checks without the model; make test-model: the library drawing several images, with the model
CORE = $(addprefix ../lisa-core/src/,core/checks.c core/ops.c gguf/gguf.c tokenizer/tokenizer.c backends/metal/metal.m)
SRC = $(filter-out src/main.c,$(wildcard src/*.c src/qwen/*.c src/klein/*.c))
HDR = src/image.h src/qwen/qwen.h src/klein/klein.h include/lisa-image.h $(wildcard ../lisa-core/src/*/*.h) Makefile
CFLAGS = -O2 -Wall -Wno-c23-extensions -fno-common -DKERNELS='"../../../build/image.lzma"' -fobjc-arc $(if $(CHECKS),-DLISA_CHECKS)
FRAMEWORKS = -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO
KERNELS = ../lisa-core/build/image.lzma

all: build/lisa-image
build/lisa-image: src/main.c $(SRC) $(CORE) $(HDR) $(KERNELS)
	@mkdir -p build
	clang $(CFLAGS) src/main.c $(SRC) $(CORE) $(FRAMEWORKS) -o $@
build/check: tests/check.c $(SRC) $(CORE) $(HDR) $(KERNELS)
	@mkdir -p build
	clang $(CFLAGS) tests/check.c $(SRC) $(CORE) $(FRAMEWORKS) -o $@
$(KERNELS): FORCE
	@$(MAKE) -s -C ../lisa-core build/image.lzma
# As lisa-text builds liblisa-text.dylib: for size, as one, the interface alone exported
SMALL = -arch arm64 -mmacosx-version-min=26.0 -Oz -flto -fno-unwind-tables -fno-asynchronous-unwind-tables
OBJ = $(patsubst src/%,build/dylib/image/%.o,$(SRC)) $(patsubst ../lisa-core/src/%,build/dylib/core/%.o,$(CORE))
build/dylib/image/%.o: src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) $(SMALL) -c $< -o $@
build/dylib/core/%.o: ../lisa-core/src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) $(SMALL) -c $< -o $@
build/dylib/core/backends/metal/metal.m.o: $(KERNELS)
build/liblisa-image.dylib: $(OBJ)
	clang -dynamiclib $(SMALL) $^ -Wl,-exported_symbol,'_lisa_draw*' $(FRAMEWORKS) \
	  -Wl,-dead_strip,-x,-no_data_const,-no_function_starts,-no_compact_unwind,-no_data_in_code_info \
	  -install_name @rpath/liblisa-image.dylib -o $@
	codesign --force --sign - $@
lib: build/liblisa-image.dylib
NAME = liblisa-image
MODULE = LisaImage
INTERFACE = include/lisa-image.h
EXPORTED = _lisa_draw*
SOURCES = $(CORE) $(SRC)
PLATFORMS = macosx iphoneos iphonesimulator
include ../lisa-core/tools/library.mk
build/library: tests/library.c include/lisa-image.h
	@mkdir -p build
	clang -O2 -Wall -Wextra $< -o $@

test: build/lisa-image build/check build/library lib
	sh tests/run.sh
MODEL = Qwen/Qwen-Image-2.1-Turbo
test-model: build/library lib
	build/library build/liblisa-image.dylib $(MODEL) build
clean:
	rm -rf build
FORCE:
.PHONY: all lib test test-model clean FORCE
