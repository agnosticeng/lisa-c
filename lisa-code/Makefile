# make                           against the stub engine (scripted replies, no model): build/stub/lisa-code
# make LISA_CORE=../lisa-core    against the lisa-core engine (its build/liblisa.a, built here): build/lisa/lisa-code
# Both use the engine's interface, ../lisa-core/include/lisa.h.
all: bin
CLI = ../lisa-cli/src
SRC = src/main.c src/agent.c src/tools.c $(CLI)/util.c $(wildcard $(CLI)/ui/*.c)
HDR = $(wildcard src/*.h $(CLI)/*.h $(CLI)/ui/*.h) ../lisa-core/include/lisa.h
CFLAGS = -O2 -Wall -fno-common -Wextra -Wno-unused-parameter -I../lisa-core/include -I$(CLI)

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

bin: $(OUT)/lisa-code
$(OUT)/lisa-code: $(SRC) $(HDR) $(DEPS) Makefile
	@mkdir -p $(OUT)
	clang $(CFLAGS) $(SRC) $(ENGINE) -o $@

test:
	$(MAKE) LISA_CORE=
	@mkdir -p build
	clang $(CFLAGS) tests/calls.c ../lisa-core/tests/stub.c ../lisa-core/src/chat.c $(CLI)/util.c -o build/calls
	./build/calls
	sh tests/run.sh

clean:
	rm -rf build

FORCE:
.PHONY: all bin test clean FORCE
