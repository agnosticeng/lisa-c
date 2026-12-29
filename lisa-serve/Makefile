# make                           against the stub engine (scripted replies, no model): build/stub/lisa-serve
# make LISA_TEXT=../lisa-text    against the lisa-text engine: build/lisa/lisa-serve
all: bin
SRC = $(wildcard src/*.c) ../lisa-cli/src/util.c
HDR = $(wildcard src/*.h) ../lisa-cli/src/util.h ../lisa-text/include/lisa.h
CFLAGS = -O2 -Wall -fno-common -Wextra -Wno-unused-parameter -I../lisa-text/include -I../lisa-cli/src
ifeq ($(shell uname),Linux)
CFLAGS += -D_GNU_SOURCE
LIBS = -lm
endif

ifdef LISA_TEXT
OUT = build/lisa
LIB = $(LISA_TEXT)/build/liblisa-text.a
DEPS = $(LIB)
ENGINE = $(LIB) -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO
$(LIB): FORCE
	$(MAKE) -C $(LISA_TEXT) lib
else
OUT = build/stub
DEPS = ../lisa-text/tests/stub.c ../lisa-text/src/chat.c
ENGINE = ../lisa-text/tests/stub.c ../lisa-text/src/chat.c
endif

bin: $(OUT)/lisa-serve
$(OUT)/lisa-serve: $(SRC) $(HDR) $(DEPS) Makefile
	@mkdir -p $(OUT)
	clang $(CFLAGS) $(SRC) $(ENGINE) $(LIBS) -o $@

test:
	$(MAKE) LISA_TEXT=
	sh tests/run.sh

clean:
	rm -rf build

FORCE:
.PHONY: all bin test clean FORCE
