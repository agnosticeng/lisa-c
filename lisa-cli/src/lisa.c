// lisa: one command for the lisa tools. `lisa code` runs the coding agent (the default), `lisa serve` the
// OpenAI-compatible server, `lisa run` the engine's own generation command line, `lisa image` draws. `lisa` alone on a
// terminal asks: the command, then a model from the Hugging Face cache, or for an image its prompt and size.
#include "ui.h"
#include "lisa.h"
#include <dirent.h>
#include <glob.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int code_main(int argc, char **argv);
int serve_main(int argc, char **argv);
int run_main(int argc, char **argv);
#ifdef LISA_NO_IMAGE // Linux: lisa-image has no kernels for AMD cards yet
#define IMAGE(...)
static int image_main(int argc, char **argv) { (void)argc; (void)argv; fputs("lisa image does not run on Linux yet\n", stderr); return 1; }
#else
#define IMAGE(...) __VA_ARGS__
int image_main(int argc, char **argv);
#endif

static const char *usage =
    "usage: lisa [command] [options]\n"
    "\n"
    "  code    a coding agent in the terminal (the default command)        lisa code --help\n"
    "  serve   an OpenAI-compatible HTTP server (/v1/chat/completions)     lisa serve --help\n"
    "  run     generate from prompts with the engine directly              lisa run -p 'Hello' -n 64\n"
    IMAGE("  image   an image from a prompt, or a picture edited by one          lisa image -p 'A red fox'\n")
    "  models  the supported models in the Hugging Face cache, for -m\n"
    "\n"
    "The first three load Qwen 4 35B-A3B (" LISA_DEFAULT_MODEL ") unless -m names another model: Qwen 4 or\n"
    "LFM3 1.7B (LiquidAI/LFM3-1.7B-GGUF:Q4_K_M).\n"
    "On a terminal, lisa alone lets you choose the command and the model.\n";

#define IMAGE_MODEL "Qwen/Qwen-Image-2.1-Turbo" // the one lisa image runs

// The architecture a GGUF file declares (general.architecture, its first key in practice), or "".
static void gguf_arch(const char *path, char *out, size_t cap) {
    out[0] = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    char magic[4];
    uint32_t ver, type;
    uint64_t nt, nkv, kl, vl;
    char key[64];
    if (fread(magic, 1, 4, f) == 4 && !memcmp(magic, "GGUF", 4) && fread(&ver, 4, 1, f) && fread(&nt, 8, 1, f) &&
        fread(&nkv, 8, 1, f) && nkv && fread(&kl, 8, 1, f) && kl < sizeof key && fread(key, 1, kl, f) == kl) {
        key[kl] = 0;
        if (!strcmp(key, "general.architecture") && fread(&type, 4, 1, f) && type == 8 && fread(&vl, 8, 1, f) && vl < cap)
            out[fread(out, 1, vl, f)] = 0;
    }
    fclose(f);
}

typedef struct { char id[256], label[160], desc[160]; int ok, tower, sees; } Model; // tower: its kind reads images; sees: its vision file is there

// The quant a GGUF file beside others is named for: its name after the repository's (LFM3-1.7B-Q4_K_M.gguf of
// LFM3-1.7B-GGUF), or after the last dash.
static void file_quant(const char *file, const char *repo, char *out, size_t cap) {
    const char *base = strrchr(repo, '/') + 1, *dash = strrchr(file, '-');
    size_t l = strlen(base);
    if (l > 5 && !strcmp(base + l - 5, "-GGUF")) l -= 5;
    const char *q = !strncmp(file, base, l) && file[l] == '-' ? file + l + 1 : dash ? dash + 1 : file;
    const char *part = strstr(q, "-00001-of-");
    snprintf(out, cap, "%.*s", (int)(part ? (size_t)(part - q) : strcspn(q, ".")), q);
}
static int supported(const char *arch) { return !strncmp(arch, "qwen4", 5) || !strcmp(arch, "lfm3"); }

// GGUF models in the Hugging Face cache, of each repository's main snapshot: one per quant directory, or per file beside others.
static int cached_models(Model *m, int max) {
    const char *home = getenv("HOME");
    char hub[1024];
    snprintf(hub, sizeof hub, "%s/.cache/huggingface/hub", home ? home : "");
    DIR *d = opendir(hub);
    if (!d) return 0;
    int n = 0;
    for (struct dirent *e; (e = readdir(d)) && n < max;) {
        if (strncmp(e->d_name, "models--", 8)) continue;
        char repo[256], path[2048], ref[128] = {0};
        snprintf(repo, sizeof repo, "%s", e->d_name + 8); // org--name -> org/name
        char *sep = strstr(repo, "--");
        if (!sep) continue;
        *sep = '/';
        memmove(sep + 1, sep + 2, strlen(sep + 2) + 1);
        snprintf(path, sizeof path, "%s/%s/refs/main", hub, e->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        if (!fgets(ref, sizeof ref, f)) ref[0] = 0;
        fclose(f);
        ref[strcspn(ref, "\n")] = 0;
        snprintf(path, sizeof path, "%s/%s/snapshots/%s/*/*.gguf", hub, e->d_name, ref);
        glob_t g;
        if (glob(path, 0, NULL, &g)) g.gl_pathc = 0;
        const size_t dirs = g.gl_pathc; // the files in quant directories, then those beside each other
        snprintf(path, sizeof path, "%s/%s/snapshots/%s/*.gguf", hub, e->d_name, ref);
        glob(path, GLOB_APPEND, NULL, &g);
        for (size_t i = 0; i < g.gl_pathc && n < max; i++) {
            char *file = g.gl_pathv[i], *slash = strrchr(file, '/');
            Model *x = &m[n];
            char quant[128];
            const char *of = strstr(slash, "-of-");
            if (of && of - slash > 5 && strncmp(of - 5, "00001", 5)) continue; // a part that is not the first
            *slash = 0;
            if (i < dirs && !strcmp(strrchr(file, '/'), "/ngram")) continue; // ISTA-DASLab's tables
            if (i < dirs) snprintf(quant, sizeof quant, "%s", strrchr(file, '/') + 1); else file_quant(slash + 1, repo, quant, sizeof quant);
            *slash = '/';
            snprintf(x->id, sizeof x->id, "%s:%s", repo, quant);
            int dup = 0;
            for (int k = 0; k < n; k++) dup |= !strcmp(m[k].id, x->id);
            if (dup) continue; // split parts of one quant
            // size: every file of the quant (split parts included)
            double gb = 0;
            char pat[2100];
            if (i < dirs) snprintf(pat, sizeof pat, "%.*s/*.gguf", (int)(slash - file), file); else snprintf(pat, sizeof pat, "%s", file);
            glob_t q;
            if (!glob(pat, 0, NULL, &q)) { for (size_t k = 0; k < q.gl_pathc; k++) { struct stat st; if (!stat(q.gl_pathv[k], &st)) gb += st.st_size / 1e9; } globfree(&q); }
            char arch[64];
            gguf_arch(file, arch, sizeof arch);
            x->ok = supported(arch);
            if (!x->ok) continue;
            x->tower = !strncmp(arch, "qwen4", 5); x->sees = 0;
            for (int up = 0; up < 2; up++) { // where the engine looks: beside the model, then above
                snprintf(pat, sizeof pat, "%.*s%s/mmproj*.gguf", (int)(slash - file), file, up ? "/.." : "");
                if (!glob(pat, 0, NULL, &q)) { x->sees |= q.gl_pathc > 0; globfree(&q); }
            }
            snprintf(x->label, sizeof x->label, "%s", x->id);
            snprintf(x->desc, sizeof x->desc, "%.1f GB · %s", gb, arch);
            n++;
        }
        globfree(&g);
    }
    closedir(d);
    return n;
}

static int cmp_model(const void *a, const void *b) {
    const Model *x = a, *y = b;
    if (x->ok != y->ok) return y->ok - x->ok;
    int dx = !strcmp(x->id, LISA_DEFAULT_MODEL), dy = !strcmp(y->id, LISA_DEFAULT_MODEL);
    if (dx != dy) return dy - dx;
    return strcmp(x->id, y->id);
}

// The image model's size in the Hugging Face cache, in GB; 0 when it is not there, or not whole.
static double image_model(void) {
    static const char *const files[] = {"text_encoder/model.safetensors", "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors", "vae/diffusion_pytorch_model.safetensors"};
    const char *home = getenv("HOME");
    char repo[1024], path[2048], ref[128] = {0};
    snprintf(repo, sizeof repo, "%s/.cache/huggingface/hub/models--Qwen--Qwen-Image-2.1-Turbo", home ? home : "");
    snprintf(path, sizeof path, "%s/refs/main", repo);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    if (!fgets(ref, sizeof ref, f)) ref[0] = 0;
    fclose(f);
    ref[strcspn(ref, "\n")] = 0;
    double gb = 0;
    for (int i = 0; i < 4; i++) {
        struct stat st;
        snprintf(path, sizeof path, "%s/snapshots/%s/%s", repo, ref, files[i]);
        if (stat(path, &st)) return 0;
        gb += st.st_size / 1e9;
    }
    return gb;
}

// The launcher's image: what to draw, how large, then lisa image.
static int launch_image(char *argv0) {
    if (!image_model()) {
        ui_end();
        fprintf(stderr, "lisa image needs %s in the Hugging Face cache (32.4 GB, for non-commercial use):\n  hf download %s\n", IMAGE_MODEL, IMAGE_MODEL);
        return 1;
    }
    static const char *sizes[] = {"1024", "768", "1536", "2048", NULL};
    static const char *about[] = {"1024 x 1024", "768 x 768, twice as fast, for trying a prompt", "1536 x 1536, three times as long",
                                  "2048 x 2048, the most detail, six times as long", NULL};
    const int k = ui_pick("How large?", sizes, about, 0);
    if (k < 0) { ui_end(); return 0; }
    ui_hint("Describe the image");
    char *prompt = ui_read();
    ui_end();
    if (!prompt || !*prompt) { free(prompt); return 0; }
    char *args[] = {argv0, "--size", (char *)sizes[k], "-p", prompt, NULL};
    const int r = image_main(5, args);
    free(prompt);
    return r;
}

// lisa alone on a terminal: choose, then run the command as if it had been typed.
static int launcher(char *argv0) {
    ui_init();
    ui_clear();
    static const char *cmds[] = {"code", "serve", "run", IMAGE("image",) NULL};
    static const char *cdesc[] = {"a coding agent in this terminal", "an OpenAI-compatible HTTP server",
                                  "chat with the engine directly", IMAGE("an image from a prompt",) NULL};
    int c = ui_pick("What do you want to run?", cmds, cdesc, 0);
    if (c < 0) { ui_end(); return 0; }

    if (c == 3) return launch_image(argv0);

    static Model m[64];
    int n = cached_models(m, 64);
    qsort(m, n, sizeof *m, cmp_model);
    const char *items[65], *descs[65];
    for (int i = 0; i < n; i++) { items[i] = m[i].label; descs[i] = m[i].desc; }
    items[n] = descs[n] = NULL;
    const char *model = LISA_DEFAULT_MODEL;
    int images = 0;
    if (n) {
        int k = ui_pick("Which model?", items, descs, 0);
        if (k < 0) { ui_end(); return 0; }
        model = m[k].id;
        if (c == 1 && m[k].tower) {
            static const char *yn[] = {"no", "yes", NULL}, *about[] = {"text only, all the memory for the model", "pictures in the requests, for about 1 GB of memory", NULL};
            if ((images = ui_pick("Read images?", yn, about, 0)) < 0) { ui_end(); return 0; }
            if (images && !m[k].sees) {
                ui_end();
                fprintf(stderr, "reading images needs the model's vision file (0.9 GB):\n  hf download %.*s --include 'mmproj*BF16.gguf'\n", (int)strcspn(model, ":"), model);
                return 1;
            }
        }
    } else ui_printf("  \033[38;5;246mno supported model in the Hugging Face cache; using %s\033[0m", LISA_DEFAULT_MODEL);

    char *args[8] = {argv0, "-m", (char *)model};
    int na = 3;
    if (c == 2) args[na++] = "-c";
    if (images) args[na++] = "--vision";
    args[na] = NULL;
    ui_end();
    return c == 0 ? code_main(na, args) : c == 1 ? serve_main(na, args) : run_main(na, args);
}

int main(int argc, char **argv) {
    if (argc == 1 && isatty(0) && isatty(1)) return launcher(argv[0]);
    const char *cmd = argc > 1 ? argv[1] : "code";
    if (!strcmp(cmd, "help") || !strcmp(cmd, "-h") || !strcmp(cmd, "--help")) { fputs(usage, stdout); return 0; }
    if (cmd[0] == '-') return code_main(argc, argv); // options alone: lisa code
    if (!strcmp(cmd, "models")) {
        static Model m[256];
        int n = cached_models(m, 256);
        qsort(m, n, sizeof *m, cmp_model);
        for (int i = 0; i < n; i++) printf("%s\t%s\n", m[i].id, m[i].desc);
        const double gb = image_model();
        if (gb) printf("%s\t%.1f GB · for lisa image\n", IMAGE_MODEL, gb);
        if (!n) fprintf(stderr, "lisa: no supported model in the Hugging Face cache (the default is %s)\n", LISA_DEFAULT_MODEL);
        return 0;
    }
    argv[1] = argv[0];
    if (!strcmp(cmd, "code")) return code_main(argc - 1, argv + 1);
    if (!strcmp(cmd, "serve")) return serve_main(argc - 1, argv + 1);
    if (!strcmp(cmd, "run")) return run_main(argc - 1, argv + 1);
    if (!strcmp(cmd, "image")) return image_main(argc - 1, argv + 1);
    fprintf(stderr, "lisa: unknown command %s\n\n%s", cmd, usage);
    return 2;
}
