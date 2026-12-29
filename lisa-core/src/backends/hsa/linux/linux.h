// lisa-core: what the engine takes from Apple's system libraries, on Linux (linux.c). Included before every source; the
// headers beside it stand for Apple's.
#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define __fp16 _Float16
#define TARGET_OS_IPHONE 0

// dispatch: fn(ctx, 0..n-1) over the processor's threads
typedef int dispatch_queue_t;
#define QOS_CLASS_USER_INITIATED 0
static inline dispatch_queue_t dispatch_get_global_queue(int c, int f) { return c + f; }
void dispatch_apply_f(size_t n, dispatch_queue_t q, void *ctx, void (*fn)(void *, size_t));

// sysctl: hw.memsize alone, the memory of the machine and of the card together, which gpu_room bounds
int msl_sysctl(const char *name, void *out, size_t *len);
#define sysctlbyname(name, out, len, a, b) msl_sysctl(name, out, len)

typedef struct { uint32_t h[8]; uint64_t n; uint8_t b[64]; } CC_SHA256_CTX;
typedef uint32_t CC_LONG;
int CC_SHA256_Init(CC_SHA256_CTX *c);
int CC_SHA256_Update(CC_SHA256_CTX *c, const void *p, CC_LONG n);
int CC_SHA256_Final(unsigned char *out, CC_SHA256_CTX *c);
