// `lisa run` and `lisa image` in the stub build: they need the engine's internals, so these stand-ins print the
// arguments they were given (the tests check them).
#include <stdio.h>

static int print(const char *name, int argc, char **argv) {
    printf("%s:", name);
    for (int i = 1; i < argc; i++) printf(" %s", argv[i]);
    printf("\n");
    return 0;
}
int run_main(int argc, char **argv) { return print("run", argc, argv); }
int image_main(int argc, char **argv) { return print("image", argc, argv); }
