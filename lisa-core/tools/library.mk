# A library as a release ships it beside its .dylib, included by lisa-text's and lisa-image's Makefiles:
#   build/release/$(NAME).a          static, for macOS, the interface alone visible
#   build/$(MODULE).xcframework      the same as a static framework for each of PLATFORMS, for Xcode and Swift packages
# The Makefile sets NAME, MODULE, INTERFACE (the header), EXPORTED (a pattern of symbols), SOURCES, HDR, KERNELS, CFLAGS
# and PLATFORMS. VERSION is the release's. Compiled for size, without LTO, whose objects only their own Xcode reads.
VERSION ?= 0.0.0
TOOLS := $(dir $(lastword $(MAKEFILE_LIST)))
TARGET_macosx = arm64-apple-macos26.0
TARGET_iphoneos = arm64-apple-ios26.0
TARGET_iphonesimulator = arm64-apple-ios26.0-simulator
slice_objects = $(patsubst %,build/slice/$(1)/%.o,$(subst ../,,$(SOURCES)))

define slice # 1: an SDK
build/slice/$(1)/lisa-core/%.o: ../lisa-core/% $$(HDR)
	@mkdir -p $$(@D)
	xcrun -sdk $(1) clang $$(CFLAGS) -Oz -target $$(TARGET_$(1)) $$(if $$(filter %.m,$$<),-fobjc-arc) -c $$< -o $$@
build/slice/$(1)/src/%.o: src/% $$(HDR)
	@mkdir -p $$(@D)
	xcrun -sdk $(1) clang $$(CFLAGS) -Oz -target $$(TARGET_$(1)) -c $$< -o $$@
build/slice/$(1)/lisa-core/src/backends/metal/metal.m.o: $$(KERNELS)
build/slice/$(1)/$$(NAME).a: $$(call slice_objects,$(1))
	xcrun -sdk $(1) clang -target $$(TARGET_$(1)) -nostdlib -r -Wl,-exported_symbol,'$$(EXPORTED)' $$^ -o build/slice/$(1)/$$(NAME).o
	xcrun -sdk $(1) libtool -static -o $$@ build/slice/$(1)/$$(NAME).o
endef
$(foreach p,macosx iphoneos iphonesimulator,$(eval $(call slice,$(p))))

release: build/release/$(NAME).a xcframework
build/release/$(NAME).a: build/slice/macosx/$(NAME).a
	@mkdir -p $(@D)
	cp $< $@
xcframework: $(foreach p,$(PLATFORMS),build/slice/$(p)/$(NAME).a)
	sh $(TOOLS)xcframework.sh $(MODULE) $(INTERFACE) $(VERSION) build/$(MODULE).xcframework $^
.PHONY: release xcframework
