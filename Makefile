# lisa: local inference on Apple Silicon. `make` builds build/lisa, the one command (code, serve, run), on the
# lisa-core engine; each project also builds and tests on its own (lisa-code and lisa-serve against a stub engine).
CODE = $(addprefix lisa-code/src/,main.c agent.c tools.c store.c symbols.c flow.c) $(wildcard lisa-cli/src/ui/*.c)
LIB = lisa-core/build/liblisa.a
CFLAGS = -O2 -Wall -Ilisa-core/include -Ilisa-cli/src

SERVE = lisa-serve/src/json.c lisa-serve/src/constrain.c

build/lisa: lisa-cli/src/lisa.c $(CODE) lisa-serve/src/serve.c $(SERVE) lisa-core/src/main.c lisa-cli/src/util.c $(LIB) $(wildcard */src/*.h lisa-cli/src/ui/*.h)
	@mkdir -p build/obj
	clang $(CFLAGS) -DMAIN=code_main -c lisa-code/src/main.c -o build/obj/code.o
	clang $(CFLAGS) -Ilisa-serve/src -DMAIN=serve_main -c lisa-serve/src/serve.c -o build/obj/serve.o
	clang $(CFLAGS) -Wno-unused-function -DMAIN=run_main -c lisa-core/src/main.c -o build/obj/run.o
	clang $(CFLAGS) lisa-cli/src/lisa.c build/obj/code.o build/obj/serve.o build/obj/run.o $(filter-out lisa-code/src/main.c,$(CODE)) $(SERVE) \
		lisa-cli/src/util.c $(LIB) -framework Metal -framework Foundation -lsqlite3 -o $@
$(LIB): FORCE
	$(MAKE) -C lisa-core lib

test:
	$(MAKE) -C lisa-cli test
	$(MAKE) -C lisa-code test
	$(MAKE) -C lisa-serve test
clean:
	rm -rf build
	$(MAKE) -C lisa-core clean
	$(MAKE) -C lisa-code clean
	$(MAKE) -C lisa-serve clean
	$(MAKE) -C lisa-cli clean
FORCE:
.PHONY: test clean FORCE
