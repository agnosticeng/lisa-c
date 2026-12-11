# make        the `lisa` command against the stub engine (scripted replies, no model): build/stub/lisa
# make test   its checks: the terminal text helpers, the commands, `lisa models` and the launcher (in a pty)
# `lisa run` is a stand-in here (tests/run_main.c). The real `lisa`, on the lisa-core engine, is built by the
# Makefile at the repository root.
all: bin
UI = $(wildcard src/ui/*.c)
CODE = $(addprefix ../lisa-code/src/,agent.c tools.c store.c symbols.c flow.c)
HDR = $(wildcard src/*.h src/ui/*.h ../lisa-code/src/*.h) ../lisa-core/include/lisa.h
ENGINE = ../lisa-core/tests/stub.c ../lisa-core/src/chat.c
CFLAGS = -O2 -Wall -Wextra -Wno-unused-parameter -I../lisa-core/include -Isrc
OUT = build/stub

bin: $(OUT)/lisa
SERVE = ../lisa-serve/src/json.c ../lisa-serve/src/constrain.c
$(OUT)/lisa: src/lisa.c src/util.c $(UI) $(CODE) ../lisa-code/src/main.c ../lisa-serve/src/serve.c $(SERVE) tests/run_main.c $(ENGINE) $(HDR) Makefile
	@mkdir -p $(OUT)/obj
	clang $(CFLAGS) -DMAIN=code_main -c ../lisa-code/src/main.c -o $(OUT)/obj/code.o
	clang $(CFLAGS) -I../lisa-serve/src -DMAIN=serve_main -c ../lisa-serve/src/serve.c -o $(OUT)/obj/serve.o
	clang $(CFLAGS) src/lisa.c src/util.c $(UI) $(CODE) $(OUT)/obj/code.o $(OUT)/obj/serve.o $(SERVE) tests/run_main.c $(ENGINE) -lsqlite3 -o $@

$(OUT)/text-test: tests/text.c src/util.c $(UI) $(HDR) Makefile
	@mkdir -p $(OUT)
	clang $(CFLAGS) tests/text.c src/util.c $(UI) -o $@

test: bin $(OUT)/text-test
	$(OUT)/text-test
	sh tests/run.sh

clean:
	rm -rf build

.PHONY: all bin test clean
