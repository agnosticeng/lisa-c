// lisa-core: the engine's check switches, read from the environment once (lisa_load).
#pragma once

extern struct Checks {
    int stat;           // LISA_DSTAT: a run's draft statistics, at exit
    int step;           // LISA_DSTEP: a line a cycle: its rows, expected and kept tokens, times (Splash's --step-log)
    int span;           // LISA_DSPAN: where the GPU idles between a cycle's commands
    int rows;           // LISA_TREEN=N: every lane verifies N rows a cycle, whatever the costs say (0: off)
    int notable;        // LISA_NOTABLE: no step cost tables; a cycle takes a draft's block a lane
    int nostepcache;    // LISA_NOSTEPCACHE: the tables are measured at every start, and not kept
    const char *dlist;  // LISA_DLIST=FILE: every dispatch in order (Splash's --dispatch-list)
    const char *vlog;   // LISA_VLOG=FILE: every kept verify row's logits
    const char *force;  // LISA_FORCE=FILE: the token ids the walks follow, in place of the target's picks
} checks;
void checks_read(void);
