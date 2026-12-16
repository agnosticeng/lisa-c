# make                           against the stub engine (scripted replies, no model): build/stub/lisa-serve
# make LISA_CORE=../lisa-core    against the lisa-core engine: build/lisa/lisa-serve
all: bin
SRC = $(wildcard src/*.c) ../lisa-cli/src/util.c
HDR = $(wildcard src/*.h) ../lisa-cli/src/util.h ../lisa-core/include/lisa.h
CFLAGS = -O2 -Wall -fno-common -Wextra -Wno-unused-parameter -I../lisa-core/include -I../lisa-cli/src

ifdef LISA_CORE
OUT = build/lisa
LIB = $(LISA_CORE)/build/liblisa.a
DEPS = $(LIB)
ENGINE = $(LIB) -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO
$(LIB): FORCE
	$(MAKE) -C $(LISA_CORE) lib
else
OUT = build/stub
DEPS = ../lisa-core/tests/stub.c ../lisa-core/src/chat.c
ENGINE = ../lisa-core/tests/stub.c ../lisa-core/src/chat.c
endif

bin: $(OUT)/lisa-serve
$(OUT)/lisa-serve: $(SRC) $(HDR) $(DEPS) Makefile
	@mkdir -p $(OUT)
	clang $(CFLAGS) $(SRC) $(ENGINE) -o $@

test:
	$(MAKE) LISA_CORE=
	sh tests/run.sh

clean:
	rm -rf build

FORCE:
.PHONY: all bin test clean FORCE
