// The parts of lisa-image that need neither the model nor the GPU. `check`: the noise against torch's, a PNG written.
// `check MODEL FILE`: the prompt in FILE as token ids, to compare with another tokenizer's.
#include "../src/image.h"

int main(int argc, char **argv) {
    if (argc == 3) {
        static int tok[1 << 16]; int skip;
        weights_open(argv[1]); tokens_open();
        const int n = tokens_prompt(file_text(argv[2], NULL), tok, 1 << 16, &skip);
        for (int i = 0; i < n; i++) printf("%d\n", tok[i]);
        return 0;
    }
    // torch.randn(32, generator=torch.Generator("cpu").manual_seed(42), dtype=torch.bfloat16)[:16]
    static const float want[16] = {1.9296875f, 1.484375f, 0.90234375f, -2.109375f, 0.6796875f, -1.234375f, -0.04296875f, -1.6015625f,
        -0.75390625f, 1.6484375f, -0.39257812f, -1.40625f, -0.7265625f, -0.55859375f, -0.76953125f, 0.76171875f};
    float v[40]; uint8_t p[32 * 32 * 4];
    noise(42, v, 32);
    for (int i = 0; i < 16; i++) if (fabsf(v[i] - want[i]) > 1e-6f) { printf("FAIL: noise %d is %g, not %g\n", i, v[i], want[i]); return 1; }
    noise(42, v, 40); // not whole blocks of 16: the last 16 are drawn again
    for (int i = 0; i < 40; i++) if (!(fabsf(v[i]) < 6)) { printf("FAIL: noise %d is %g\n", i, v[i]); return 1; }
    for (int i = 0; i < 32 * 32 * 4; i++) p[i] = i % 4 == 3 ? 255 : (uint8_t)i;
    if (argc != 2 || !png_write(argv[1], p, 32, 32)) { printf("FAIL: png\n"); return 1; }
    if (png_write("/nonexistent/x.png", p, 32, 32)) { printf("FAIL: png to nowhere\n"); return 1; }
    return 0;
}
