# make                           against the stub engine (scripted replies, no model): build/stub/lisa-code
# make LISA_TEXT=../lisa-text    against the lisa-text engine (its build/liblisa-text.a, built here): build/lisa/lisa-code
# Both use the engine's interface, ../lisa-text/include/lisa.h.
all: bin
CLI = ../lisa-cli/src
SRC = src/main.c src/agent.c src/tools.c $(CLI)/util.c $(wildcard $(CLI)/ui/*.c)
HDR = $(wildcard src/*.h $(CLI)/*.h $(CLI)/ui/*.h) ../lisa-text/include/lisa.h
CFLAGS = -O2 -Wall -fno-common -Wextra -Wno-unused-parameter -I../lisa-text/include -I$(CLI)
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

bin: $(OUT)/lisa-code
$(OUT)/lisa-code: $(SRC) $(HDR) $(DEPS) Makefile
	@mkdir -p $(OUT)
	clang $(CFLAGS) $(SRC) $(ENGINE) $(LIBS) -o $@

test:
	$(MAKE) LISA_TEXT=
	@mkdir -p build
	clang $(CFLAGS) tests/calls.c ../lisa-text/tests/stub.c ../lisa-text/src/chat.c $(CLI)/util.c $(LIBS) -o build/calls
	./build/calls
	sh tests/run.sh

clean:
	rm -rf build

FORCE:
.PHONY: all bin test clean FORCE
