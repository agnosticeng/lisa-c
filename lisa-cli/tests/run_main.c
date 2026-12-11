// `lisa run` in the stub build: the engine's generation command needs the engine's internals, so this stand-in
// prints the arguments it was given (the launcher test checks them).
#include <stdio.h>

int run_main(int argc, char **argv) {
    printf("run:");
    for (int i = 1; i < argc; i++) printf(" %s", argv[i]);
    printf("\n");
    return 0;
}
