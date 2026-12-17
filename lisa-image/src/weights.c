// lisa-image: a checkpoint's safetensors files. They stay mapped; tensors point into them.
#include "image.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void *weights_map[WEIGHT_FILES]; size_t weights_size[WEIGHT_FILES];
static uint64_t start[WEIGHT_FILES];
static Weight *list; static int count;
static char root[1024];

void weights_close(void) {
    for (int f = 0; f < WEIGHT_FILES; f++) {
        if (weights_map[f] && weights_map[f] != MAP_FAILED) munmap(weights_map[f], weights_size[f]);
        weights_map[f] = NULL; weights_size[f] = 0; start[f] = 0;
    }
    for (int i = 0; i < count; i++) free((char *)list[i].name);
    free(list); list = NULL; count = 0; *root = 0;
}
char *file_text(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) fatal("cannot open %s", path);
    fseek(f, 0, SEEK_END); const size_t size = (size_t)ftell(f); rewind(f);
    char *b = malloc(size + 1);
    if (!b || fread(b, 1, size, f) != size) fatal("cannot read %s", path);
    fclose(f); b[size] = 0;
    if (n) *n = size;
    return b;
}
const char *weights_path(const char *file) {
    static char path[1200];
    snprintf(path, sizeof path, "%s/%s", root, file);
    return path;
}
void weights_root(const char *model) {
    struct stat st; char repo[700], ref[128] = "";
    count = 0; // what an earlier failure opened
    snprintf(root, sizeof root, "%s", model);
    if (!stat(model, &st) && S_ISDIR(st.st_mode)) return;
    const char *slash = strchr(model, '/'), *home = getenv("HOME");
    if (!slash || strchr(slash + 1, '/')) fatal("%s is neither a directory nor a model of the Hugging Face cache", model);
    snprintf(repo, sizeof repo, "%s/.cache/huggingface/hub/models--%.*s--%s", home ? home : "", (int)(slash - model), model, slash + 1);
    snprintf(root, sizeof root, "%s/refs/main", repo);
    FILE *f = fopen(root, "r");
    if (!f || !fgets(ref, sizeof ref, f)) fatal("%s is not in the Hugging Face cache: run hf download %s", model, model);
    fclose(f); ref[strcspn(ref, "\n")] = 0;
    snprintf(root, sizeof root, "%s/snapshots/%s", repo, ref);
}
// The header: {"name":{"dtype":"BF16","shape":[..],"data_offsets":[from,to]},...}
static void tensors(int f, const char *path) {
    const uint64_t n = *(const uint64_t *)weights_map[f];
    if (n > weights_size[f] - 8) fatal("%s is not a safetensors file", path);
    start[f] = 8 + n;
    char *h = strndup((const char *)weights_map[f] + 8, n);
    for (char *p = h, *q, *e; (p = strchr(p, '"')) && (q = strchr(p + 1, '"')) && (e = strchr(q, '}')); p = e + 1) {
        *q = *e = 0;
        if (!strcmp(p + 1, "__metadata__")) continue;
        const char *type = strstr(q + 1, "\"dtype\""), *shape = strstr(q + 1, "\"shape\""), *at = strstr(q + 1, "\"data_offsets\"");
        if (!type || !shape || !at || !(shape = strchr(shape, '[')) || !(at = strchr(at, '['))) fatal("%s: cannot read tensor %s", path, p + 1);
        list = realloc(list, sizeof *list * (size_t)(count + 1));
        Weight *w = &list[count++];
        *w = (Weight){strdup(p + 1), f, strstr(type, "\"BF16\"") ? 30 : strstr(type, "\"F32\"") ? 0 : -1, {1, 1, 1, 1, 1}, strtoull(at + 1, NULL, 10)};
        int d = 0;
        for (char *c = (char *)shape + 1; d < 5 && *c && *c != ']'; d++) { w->shape[d] = strtoll(c, &c, 10); while (*c == ',' || *c == ' ') c++; }
    }
    free(h);
}
void weights_file(int f, const char *file, const char *model_name) {
    const char *path = weights_path(file); struct stat st;
    const int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) || st.st_size < 16) fatal("cannot open %s: it should be %s", path, model_name);
    weights_size[f] = ((size_t)st.st_size + 16383) & ~(size_t)16383;
    weights_map[f] = mmap(0, weights_size[f], PROT_READ, MAP_SHARED, fd, 0);
    if (weights_map[f] == MAP_FAILED) fatal("cannot map %s", path);
    close(fd);
    tensors(f, path);
}
static const Weight *find(const char *name) {
    for (int i = 0; i < count; i++) if (!strcmp(list[i].name, name)) return &list[i];
    fatal("the checkpoint has no tensor %s", name);
}
#define NAME char name[128]; va_list v; va_start(v, fmt); vsnprintf(name, sizeof name, fmt, v); va_end(v)
const Weight *weight(const char *fmt, ...) { NAME; return find(name); }
Gpu weight_gpu(const Weight *w) { return gpu_file(w->file) + start[w->file] + w->at; }
const uint16_t *weight_host(const Weight *w) {
    if (w->type != 30) fatal("%s is not bf16", w->name);
    return (const uint16_t *)((const char *)weights_map[w->file] + start[w->file] + w->at);
}
Gpu weight_of(int64_t values, const char *fmt, ...) {
    NAME;
    const Weight *w = find(name);
    if (w->type != 30 || w->shape[0] * w->shape[1] * w->shape[2] * w->shape[3] * w->shape[4] != values) fatal("%s is of another type or shape", name);
    return weight_gpu(w);
}
