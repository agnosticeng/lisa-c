// lisa-image: the template around a prompt and its pictures, as Qwen-Image's pipeline writes it.
#include "qwen.h"
#include "../../../lisa-core/src/tokenizer/tokenizer.h"

int picture_token(void) {
    static const char slot[] = "<|image_pad|>"; int t[sizeof slot];
    if (tokenize(slot, sizeof slot - 1, 1, t) != 1) fatal("the tokenizer has no %s", slot);
    return t[0];
}
int tokens_prompt(const char *prompt, const Picture *pictures, int count, int **tok, int *system) {
    static const char head[] = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n", user[] = "<|im_start|>", tail[] = "<|im_end|>\n<|im_start|>assistant\n",
        open[] = "<|vision_start|>", close[] = "<|vision_end|>";
    char *given = tokens_nfc(prompt), *text = malloc(strlen(given) + 8);
    if (!text) fatal("out of memory");
    strcpy(text, count ? "" : "user\n"); strcat(text, given); free(given);
    const int len = (int)strlen(text); int slots = 0;
    for (int i = 0; i < count; i++) slots += picture_rows(&pictures[i]);
    int *t = malloc(sizeof *t * (size_t)(len + 256 + count * 64 + slots));
    if (!t) fatal("out of memory");
    int n = *system = tokenize(head, sizeof head - 1, 1, t);
    n += tokenize(user, sizeof user - 1, 1, t + n);
    for (int i = 0; i < count; i++) { // the pictures come before the prompt, each with its name
        char name[32]; const int slot = picture_token();
        snprintf(name, sizeof name, "%s<image%d>", i ? " " : "user\n", i + 1);
        n += tokenize(name, (int)strlen(name), 0, t + n);
        n += tokenize(open, sizeof open - 1, 1, t + n);
        for (int r = picture_rows(&pictures[i]); r--;) t[n++] = slot;
        n += tokenize(close, sizeof close - 1, 1, t + n);
    }
    n += tokenize(text, len, 0, t + n); // control tokens written in a prompt are ordinary text
    n += tokenize(tail, sizeof tail - 1, 1, t + n);
    free(text);
    if (n - slots > IM_ROWS + 64) { free(t); fatal("the prompt is %d tokens long; the most is %d", n - slots, IM_ROWS + 64); }
    *tok = t;
    return n;
}
