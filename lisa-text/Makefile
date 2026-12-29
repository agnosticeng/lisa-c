# make: build/lisa, the command line. make lib: the engine as a library (include/lisa.h), build/liblisa-text.a to link and
# build/liblisa-text.dylib for an app that loads it at run time (dlopen).
# make release: what a release ships beside the .dylib, the .a and the XCFramework (../lisa-core/tools/library.mk).
# make check: build/decode_check (see tools/decode_check.c).
CORE = $(addprefix ../lisa-core/src/,core/checks.c core/ops.c gguf/gguf.c tokenizer/tokenizer.c image/image.c image/prepare.c backends/metal/metal.m)
SRC = $(wildcard src/models/*.c src/models/*/*.c) src/lisa.c $(wildcard src/engine/*.c) src/chat.c
HDR = include/lisa.h $(wildcard src/*/*.h src/models/*.h src/models/*/*.h ../lisa-core/src/*/*.h) Makefile
KERNELS = ../lisa-core/build/text.lzma
CFLAGS = -O2 -Wall -Wno-c23-extensions -fno-common -DKERNELS='"../../../build/text.lzma"' $(if $(CHECKS),-DLISA_CHECKS)

FRAMEWORKS = -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO
LINK = build/liblisa-text.a $(FRAMEWORKS)
.DEFAULT_GOAL = build/lisa
build/lisa: src/main.c build/liblisa-text.a $(HDR)
	clang $(CFLAGS) src/main.c $(LINK) -o $@
build/decode_check: tools/decode_check.c build/liblisa-text.a include/lisa.h
	clang $(CFLAGS) -Iinclude tools/decode_check.c $(LINK) -o $@

# one object per source; the kernels' sources are embedded in metal.o, so the library needs no file at run time
OBJ = $(patsubst ../lisa-core/src/%,build/obj/core/%.o,$(CORE)) $(patsubst src/%,build/obj/text/%.o,$(SRC))
build/obj/core/%.o: ../lisa-core/src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) -fobjc-arc -c $< -o $@
build/obj/text/%.o: src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) -c $< -o $@
build/obj/core/backends/metal/metal.m.o build/dylib/core/backends/metal/metal.m.o: $(KERNELS)
$(KERNELS): FORCE
	@$(MAKE) -s -C ../lisa-core build/text.lzma
# One object that exports the lisa_ interface, and what src/main.c uses for its errors and checks. The engine's other
# names (S, fail, rows...) stay out of the programs' namespace. -fno-common: without it, two globals of one name in two
# projects silently share their memory instead of failing to link.
EXPORT = _lisa_* _gpu_report _gpu_compile_s _check* _fatal
build/liblisa-text.a: $(OBJ)
	ld -r $(foreach s,$(EXPORT),-exported_symbol '$(s)') $^ -o build/liblisa-text.o
	rm -f $@; ar rcs $@ build/liblisa-text.o
# The same engine as a dynamic library, which exports the lisa_ interface alone: compiled for size and optimised as one,
# as the lisa command is (the top Makefile)
SMALL = -arch arm64 -mmacosx-version-min=26.0 -Oz -flto -fno-unwind-tables -fno-asynchronous-unwind-tables
build/liblisa-text.dylib: $(patsubst build/obj/%,build/dylib/%,$(OBJ))
	clang -dynamiclib $(SMALL) $^ -Wl,-exported_symbol,'_lisa_*' $(FRAMEWORKS) \
	  -Wl,-dead_strip,-x,-no_data_const,-no_function_starts,-no_compact_unwind,-no_data_in_code_info \
	  -install_name @rpath/liblisa-text.dylib -o $@
	codesign --force --sign - $@
build/dylib/core/%.o: ../lisa-core/src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) $(SMALL) -fobjc-arc -c $< -o $@
build/dylib/text/%.o: src/% $(HDR)
	@mkdir -p $(dir $@)
	clang $(CFLAGS) $(SMALL) -c $< -o $@
lib: build/liblisa-text.a build/liblisa-text.dylib
# make release: build/release/liblisa-text.a and build/LisaText.xcframework (macOS, iOS, the iOS simulator)
NAME = liblisa-text
MODULE = LisaText
INTERFACE = include/lisa.h
EXPORTED = _lisa_*
SOURCES = $(CORE) $(SRC)
PLATFORMS = macosx iphoneos iphonesimulator
include ../lisa-core/tools/library.mk
check: build/decode_check

clean:
	rm -rf build
FORCE:
.PHONY: lib check clean FORCE
