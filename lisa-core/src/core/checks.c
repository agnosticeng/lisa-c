// lisa-core: the check switches.
#include "checks.h"
#include <stdlib.h>

struct Checks checks;
void checks_read(void) {
    const char *rows = getenv("LISA_TREEN");
    checks = (struct Checks){
        .stat = getenv("LISA_DSTAT") != NULL, .step = getenv("LISA_DSTEP") != NULL, .span = getenv("LISA_DSPAN") != NULL,
        .rows = rows ? atoi(rows) : 0,
        .notable = getenv("LISA_NOTABLE") != NULL, .nostepcache = getenv("LISA_NOSTEPCACHE") != NULL,
        .dlist = getenv("LISA_DLIST"), .vlog = getenv("LISA_VLOG"), .force = getenv("LISA_FORCE"),
    };
}
