// lisa-image: the first latents, the same as torch.randn(n, generator=torch.Generator("cpu").manual_seed(seed),
// dtype=torch.bfloat16): MT19937, then Box-Muller over blocks of 16 values, in fp32 and rounded to bf16 at the end.
#include "image.h"

static uint32_t mt[624]; static int at;
static void seed_mt(uint32_t s) { mt[0] = s; for (int i = 1; i < 624; i++) mt[i] = 1812433253u * (mt[i - 1] ^ mt[i - 1] >> 30) + (uint32_t)i; at = 624; }
static uint32_t draw(void) {
    if (at == 624) {
        for (int i = 0; i < 624; i++) { const uint32_t y = (mt[i] & 0x80000000u) | (mt[(i + 1) % 624] & 0x7fffffffu); mt[i] = mt[(i + 397) % 624] ^ y >> 1 ^ (y & 1 ? 0x9908b0dfu : 0); }
        at = 0;
    }
    uint32_t y = mt[at++];
    y ^= y >> 11; y ^= y << 7 & 0x9d2c5680u; y ^= y << 15 & 0xefc60000u;
    return y ^ y >> 18;
}
static float round_bf(float v) { uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7fffu + (u >> 16 & 1u)) & 0xffff0000u; memcpy(&v, &u, 4); return v; }
static float uniform(void) { return (float)(draw() & 0xffffff) / (1 << 24); }
static void normal16(float *v) {
    for (int i = 0; i < 8; i++) {
        const float u1 = 1 - v[i], radius = sqrtf(-2 * logf(u1)), theta = 2 * 3.14159265358979323846f * v[i + 8];
        v[i] = radius * cosf(theta); v[i + 8] = radius * sinf(theta);
    }
}
void noise(uint64_t seed, float *out, size_t n) { // n: at least 16
    seed_mt((uint32_t)seed);
    for (size_t i = 0; i < n; i++) out[i] = uniform();
    for (size_t i = 0; i + 15 < n; i += 16) normal16(out + i);
    if (n % 16) { for (size_t i = n - 16; i < n; i++) out[i] = uniform(); normal16(out + n - 16); }
    for (size_t i = 0; i < n; i++) out[i] = round_bf(out[i]);
}
