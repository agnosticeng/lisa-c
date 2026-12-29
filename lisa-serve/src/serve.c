// lisa serve: an OpenAI-compatible HTTP server on the lisa-text engine. POST /v1/chat/completions (streamed or not,
// with tools and reasoning), GET /v1/models, GET /health. One thread: each loop takes the requests that arrived
// (request.c, render.c), prefills one chunk of a waiting prompt, then every running completion decodes in the same
// lisa_decode step (steps.c) and streams what it wrote (reply.c). Prompts leave cached states at Splash's points
// (cache.c: its replay points, heads, rolling checkpoints and replies), so a later request only prefills what is new.
#include "serve.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// Every request that has arrived, before choosing what to run: prompts that wait together join.
// Waits at most ms for the first.
static void clients(int ls, int ms) {
    static Client cl[64]; static int ncl;
    for (int wait = ms;; wait = 0) {
        struct pollfd pf[65];
        pf[0] = (struct pollfd){ls, POLLIN, 0};
        for (int i = 0; i < ncl; i++) pf[i + 1] = (struct pollfd){cl[i].fd, POLLIN, 0};
        const int ready = poll(pf, ncl + 1, wait), polled = ncl;
        if (pf[0].revents & POLLIN) {
            int fd = accept(ls, NULL, NULL);
            if (fd >= 0) { int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); } // tokens go out at once
            if (fd >= 0 && ncl < 64) cl[ncl++] = (Client){fd, {0}, now()};
            else if (fd >= 0) close(fd);
        }
        // the polled ones only, from the last: a removal moves one already seen into its place
        for (int i = polled - 1; i >= 0; i--) {
            int gone = 0;
            if (pf[i + 1].revents & (POLLIN | POLLHUP)) {
                char tmp[65536];
                ssize_t r = read(cl[i].fd, tmp, sizeof tmp);
                if (r <= 0) { close(cl[i].fd); gone = 1; }
                else { bput(&cl[i].in, tmp, r); if (request(&cl[i])) gone = 1; }
            } else if (now() - cl[i].t > 60) { close(cl[i].fd); gone = 1; }
            if (gone) { bfree(&cl[i].in); cl[i] = cl[--ncl]; }
        }
        if (ready <= 0) break;
    }
}

// The command line; -1 for an unknown option.
static int parse(int argc, char **argv, lisa_config *cfg, const char **host, int *port) {
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-m") && v) cfg->model = argv[++i];
        else if (!strcmp(a, "--host") && v) *host = argv[++i];
        else if (!strcmp(a, "--port") && v) *port = atoi(argv[++i]);
        else if (!strcmp(a, "--ctx") && v) cfg->ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--sessions") && v) cfg->sessions = atoi(argv[++i]);
        else if (!strcmp(a, "--name") && v) model_id = argv[++i];
        else if (!strcmp(a, "--draft") && v) cfg->draft = argv[++i];
        else if (!strcmp(a, "--vision")) cfg->vision = 1;
        else if (!strcmp(a, "--disk-cache") && v) disk_max = (long)(atof(argv[++i]) * (1 << 30));
        else if (!strcmp(a, "--disk-cache-dir") && v) snprintf(disk_dir, sizeof disk_dir, "%s", argv[++i]);
        else if (!strcmp(a, "--cache-memory") && v) mem_max = (long)(atof(argv[++i]) * (1 << 30));
        else {
            fputs("usage: lisa serve [-m model] [--host addr] [--port n] [--ctx tokens] [--sessions n] [--name id]\n"
                  "                  [--vision] [--draft dflash2] [--cache-memory GiB] [--disk-cache GiB] [--disk-cache-dir dir]\n"
                  "  OpenAI-compatible: POST /v1/chat/completions, GET /v1/models, GET /health\n"
                  "  --sessions        engine sessions: requests that run at once (default 8, fewer where the memory is short)\n"
                  "  --vision          read images, with the mmproj*.gguf beside the model (off by default: it takes memory)\n"
                  "  --draft           a DFlash2 draft in place of MTP (a Hugging Face id such as\n"
                  "                    incoai/Qwen4-35B-A3B-DFlash2, or a directory): a lone request decodes faster\n"
                  "  --cache-memory    GiB of cached prompt states kept in memory (default 8, less where the memory is short; 0: none)\n"
                  "  --disk-cache      GiB of cached states kept on disk once they leave memory (default 32; 0: none)\n"
                  "  --disk-cache-dir  where they are (default ~/.lisa/cache)\n", stderr);
            return -1;
        }
    }
    if (!cfg->sessions) cfg->sessions = -8; // at most
    return 0;
}

static int listener(const char *host, int port) {
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons(port)};
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) die("--host must be an IPv4 address");
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 64)) die("cannot listen on %s:%d: %s", host, port, strerror(errno));
    return ls;
}

#ifndef MAIN
#define MAIN main
#endif

int MAIN(int argc, char **argv) {
    lisa_config cfg = {0};
    const char *host = "127.0.0.1";
    int port = 8080;
    if (parse(argc, argv, &cfg, &host, &port)) return 2;
    signal(SIGPIPE, SIG_IGN);
    if (lisa_load(&cfg)) die("cannot load the model: %s", lisa_error());
    if (mem_max < 0) mem_max = lisa_room() < (size_t)8 << 30 ? (long)lisa_room() : 8l << 30;
    lisa_cache_pages((size_t)mem_max, reclaim); // the cached states' pages, past the sessions', within the same budget
    chat = lisa_info();
    vocab_init();
    disk_init();
    { // the text of the turn-ending token: the first token of the user message's close
        int t[8], n = lisa_tokenize(chat->close[LISA_USER], strlen(chat->close[LISA_USER]), 1, t, 8);
        if (n > 0 && lisa_eog(t[0])) eog_text[lisa_piece(t[0], eog_text, sizeof eog_text - 1)] = 0;
    }
    const int ls = listener(host, port);
    fprintf(stderr, "lisa serve: %s on http://%s:%d/v1 (model id \"%s\", %d tokens per session, %d sessions)\n", chat->name,
            host, port, model_id, lisa_ctx(), lisa_sessions());
    srand((unsigned)time(NULL));
    const int sstat = getenv("LISA_SSTAT") != NULL; // a check: where the loop's time goes, a line a pass that runs the model
    for (;;) {
        int busy = 0;
        for (int i = 0; i < nslots; i++) busy |= !slots[i]->done; // decoding or prefilling
        const double s0 = now();
        clients(ls, busy ? 0 : 1000);
        const double s1 = now();
        const int rows = prompt_step();
        drop_gone();
        const double s2 = now();
        decode_step();
        const double s3 = pass_lanes ? pass_decoded : s2, s4 = now();
        retire();
        if (sstat && (pass_lanes || rows))
            fprintf(stderr, "loop: lanes %d prompt %d requests %.3f prompt %.3f decode %.3f replies %.3f end %.3f ms\n", pass_lanes, rows,
                    1e3 * (s1 - s0), 1e3 * (s2 - s1), 1e3 * (s3 - s2), 1e3 * (s4 - s3), 1e3 * (now() - s4));
    }
}
