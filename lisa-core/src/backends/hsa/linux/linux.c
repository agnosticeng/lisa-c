// lisa-core: Linux's side of linux.h, and pictures, which no library reads here yet.
#include "../../../image/image.h"
#include <pthread.h>
#include <unistd.h>

// A pool of threads that sleep between two calls; the caller works too. One call at a time.
static struct { pthread_mutex_t m; pthread_cond_t go, done; void (*fn)(void *, size_t); void *ctx; size_t n, next; int busy, turn, made; } P = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER};
static void work(void) { for (size_t i; (i = __atomic_fetch_add(&P.next, 1, __ATOMIC_RELAXED)) < P.n; ) P.fn(P.ctx, i); }
static void *worker(void *u) {
    (void)u;
    for (int seen = 0;;) {
        pthread_mutex_lock(&P.m);
        while (P.turn == seen) pthread_cond_wait(&P.go, &P.m);
        seen = P.turn; pthread_mutex_unlock(&P.m);
        work();
        pthread_mutex_lock(&P.m); if (!--P.busy) pthread_cond_signal(&P.done); pthread_mutex_unlock(&P.m);
    }
    return NULL;
}
void dispatch_apply_f(size_t n, dispatch_queue_t q, void *ctx, void (*fn)(void *, size_t)) {
    (void)q;
    if (n <= 1) { if (n) fn(ctx, 0); return; }
    if (!P.made) {
        const long c = sysconf(_SC_NPROCESSORS_ONLN) / 2 - 1; // a thread a core, the caller's among them
        for (long i = 0; i < c && i < 63; i++) { pthread_t t; if (!pthread_create(&t, NULL, worker, NULL)) P.made++, pthread_detach(t); }
    }
    pthread_mutex_lock(&P.m);
    P.fn = fn; P.ctx = ctx; P.n = n; P.next = 0; P.busy = P.made; P.turn++;
    pthread_cond_broadcast(&P.go); pthread_mutex_unlock(&P.m);
    work();
    pthread_mutex_lock(&P.m); while (P.busy) pthread_cond_wait(&P.done, &P.m); pthread_mutex_unlock(&P.m);
}

int msl_sysctl(const char *name, void *out, size_t *len) {
    if (strcmp(name, "hw.memsize") || *len != 8) return -1;
    const uint64_t n = (uint64_t)sysconf(_SC_PHYS_PAGES) * (uint64_t)sysconf(_SC_PAGESIZE) + ((uint64_t)16 << 30);
    memcpy(out, &n, 8);
    return 0;
}

// SHA-256 (FIPS 180-4)
static uint32_t rr(uint32_t x, int n) { return x >> n | x << (32 - n); }
static void block(uint32_t *h, const uint8_t *p) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64], v[8];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) w[i] = w[i - 16] + (rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ w[i - 2] >> 10);
    memcpy(v, h, 32);
    for (int i = 0; i < 64; i++) {
        const uint32_t a = v[0], e = v[4], t = v[7] + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & v[5]) ^ (~e & v[6])) + K[i] + w[i];
        const uint32_t u = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & v[1]) ^ (a & v[2]) ^ (v[1] & v[2]));
        memmove(v + 1, v, 28); v[4] += t; v[0] = t + u;
    }
    for (int i = 0; i < 8; i++) h[i] += v[i];
}
int CC_SHA256_Init(CC_SHA256_CTX *c) {
    static const uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(c->h, h, 32); c->n = 0;
    return 1;
}
int CC_SHA256_Update(CC_SHA256_CTX *c, const void *p, CC_LONG n) {
    for (const uint8_t *b = p; n; ) {
        const size_t at = c->n & 63, k = n < 64 - at ? n : 64 - at;
        memcpy(c->b + at, b, k); b += k; n -= (CC_LONG)k; c->n += k;
        if (!(c->n & 63)) block(c->h, c->b);
    }
    return 1;
}
int CC_SHA256_Final(unsigned char *out, CC_SHA256_CTX *c) {
    const uint64_t bits = c->n * 8; const uint8_t one = 0x80, zero = 0;
    CC_SHA256_Update(c, &one, 1);
    while ((c->n & 63) != 56) CC_SHA256_Update(c, &zero, 1);
    for (int i = 7; i >= 0; i--) { const uint8_t b = (uint8_t)(bits >> (8 * i)); CC_SHA256_Update(c, &b, 1); }
    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(c->h[i / 4] >> (24 - i % 4 * 8));
    return 1;
}

const char *picture_open(const void *data, size_t bytes, Picture *out) { (void)data; (void)bytes; (void)out; return "pictures are not read on Linux yet"; }
