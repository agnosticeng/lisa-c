# make        the `lisa` command against the stub engine (scripted replies, no model): build/stub/lisa
# make test   its checks: the terminal text helpers, the commands, `lisa models` and the launcher (in a pty)
# `lisa run` and `lisa image` are stand-ins here (tests/run_main.c). The real `lisa`, on the lisa-text engine, is built by the
# Makefile at the repository root.
all: bin
UI = $(wildcard src/ui/*.c)
CODE = $(addprefix ../lisa-code/src/,agent.c tools.c)
HDR = $(wildcard src/*.h src/ui/*.h ../lisa-code/src/*.h) ../lisa-text/include/lisa.h
ENGINE = ../lisa-text/tests/stub.c ../lisa-text/src/chat.c
CFLAGS = -O2 -Wall -fno-common -Wextra -Wno-unused-parameter -I../lisa-text/include -Isrc
ifeq ($(shell uname),Linux)
CFLAGS += -D_GNU_SOURCE
LIBS = -lm
endif
OUT = build/stub

bin: $(OUT)/lisa
SERVE = $(filter-out ../lisa-serve/src/serve.c,$(wildcard ../lisa-serve/src/*.c))
$(OUT)/lisa: src/lisa.c src/util.c $(UI) $(CODE) ../lisa-code/src/main.c ../lisa-serve/src/serve.c $(SERVE) tests/run_main.c $(ENGINE) $(HDR) Makefile
	@mkdir -p $(OUT)/obj
	clang $(CFLAGS) -DMAIN=code_main -c ../lisa-code/src/main.c -o $(OUT)/obj/code.o
	clang $(CFLAGS) -I../lisa-serve/src -DMAIN=serve_main -c ../lisa-serve/src/serve.c -o $(OUT)/obj/serve.o
	clang $(CFLAGS) src/lisa.c src/util.c $(UI) $(CODE) $(OUT)/obj/code.o $(OUT)/obj/serve.o $(SERVE) tests/run_main.c $(ENGINE) $(LIBS) -o $@

$(OUT)/text-test: tests/text.c src/util.c $(UI) $(HDR) Makefile
	@mkdir -p $(OUT)
	clang $(CFLAGS) tests/text.c src/util.c $(UI) $(LIBS) -o $@

test: bin $(OUT)/text-test
	$(OUT)/text-test
	sh tests/run.sh

clean:
	rm -rf build

.PHONY: all bin test clean
