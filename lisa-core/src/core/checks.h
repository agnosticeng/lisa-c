// lisa-core: the engine's check switches, for work on the engine itself. Only a checks build has them (make CHECKS=1),
// which reads them from the environment once (lisa_load); elsewhere they are constant zeros and their code compiles away.
#pragma once

struct Checks {
    int prof;           // LISA_PROF: every dispatch timed on its own; the time per kernel
    int stat;           // LISA_DSTAT: a run's draft statistics, at exit
    int step;           // LISA_DSTEP: a line a cycle: its rows, expected and kept tokens, times (Splash's --step-log)
    int span;           // LISA_DSPAN: where the GPU idles between a cycle's commands
    int rows;           // LISA_TREEN=N: every lane verifies N rows a cycle, whatever the costs say (0: off)
    int notable;        // LISA_NOTABLE: no step cost tables; a cycle takes a draft's block a lane
    int nostepcache;    // LISA_NOSTEPCACHE: the tables are measured at every start, and not kept
    int ram;            // LISA_RAM=GIB: the budget of a Mac of that much memory (its GPU limit taken as three quarters), to check what fits it
    const char *dlist;  // LISA_DLIST=FILE: every dispatch in order (Splash's --dispatch-list)
    const char *vlog;   // LISA_VLOG=FILE: every kept verify row's logits
    const char *force;  // LISA_FORCE=FILE: the token ids the walks follow, in place of the target's picks
};
#ifdef LISA_CHECKS
extern struct Checks checks;
void checks_read(void);
#else
static const struct Checks checks;
static inline void checks_read(void) {}
#endif
