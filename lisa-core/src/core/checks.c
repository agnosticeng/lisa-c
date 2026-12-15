// lisa-core: the check switches of a checks build.
#include "checks.h"
#ifdef LISA_CHECKS
#include <stdlib.h>

struct Checks checks;
static int on(const char *name) { return getenv(name) != 0; }
void checks_read(void) {
    const char *rows = getenv("LISA_TREEN");
    checks = (struct Checks){
        .prof = on("LISA_PROF"), .stat = on("LISA_DSTAT"), .step = on("LISA_DSTEP"), .span = on("LISA_DSPAN"),
        .rows = rows ? atoi(rows) : 0, .notable = on("LISA_NOTABLE"), .nostepcache = on("LISA_NOSTEPCACHE"),
        .dlist = getenv("LISA_DLIST"), .vlog = getenv("LISA_VLOG"), .force = getenv("LISA_FORCE"),
    };
}
#endif
