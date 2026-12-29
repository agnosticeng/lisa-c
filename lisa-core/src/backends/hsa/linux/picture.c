// lisa-core: pictures on Linux, decoded by stb_image (PNG, JPEG and GIF), upright and over white as image.c has them.
#include "../../../image/image.h"
#include <stdlib.h>
#include <string.h>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-value"
#pragma GCC diagnostic ignored "-Wreturn-local-addr" // its zlib tables, never returned
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_NO_FAILURE_STRINGS
#include "stb_image.h"
#pragma GCC diagnostic pop

// A JPEG's Exif orientation (tag 0x112 of its first directory), 1 to 8; 1 where it has none
static int orientation(const uint8_t *p, size_t n) {
    if (n < 4 || p[0] != 0xff || p[1] != 0xd8) return 1;
    for (size_t at = 2; at + 4 <= n && p[at] == 0xff && p[at + 1] != 0xda; ) {
        const size_t len = (size_t)p[at + 2] << 8 | p[at + 3];
        if (len < 2 || at + 2 + len > n) return 1;
        const uint8_t *t = p + at + 10; // the TIFF header, after the marker, the length and "Exif\0\0"
        if (p[at + 1] == 0xe1 && len >= 22 && !memcmp(p + at + 4, "Exif\0", 6)) {
            const size_t size = len - 8; const int le = t[0] == 'I';
#define U16(o) (uint32_t)(le ? t[o] | t[(o) + 1] << 8 : t[o] << 8 | t[(o) + 1])
#define U32(o) (le ? U16(o) | U16((o) + 2) << 16 : U16(o) << 16 | U16((o) + 2))
            const size_t dir = U32(4);
            if (dir > size - 2) return 1;
            for (size_t i = 0, count = U16(dir); i < count && dir + 14 + i * 12 <= size; i++)
                if (U16(dir + 2 + i * 12) == 0x112) { const uint32_t v = U16(dir + 10 + i * 12); return v >= 1 && v <= 8 ? (int)v : 1; }
            return 1;
        }
        at += 2 + len;
    }
    return 1;
}

const char *picture_open(const void *data, size_t bytes, Picture *out) {
    static const char bad[] = "could not process image (Linux reads PNG, JPEG and GIF)";
    int w, h, c;
    if (bytes > INT32_MAX || !stbi_info_from_memory(data, (int)bytes, &w, &h, &c) || w <= 0 || h <= 0) return bad;
    const char *refused = picture_refused(w, h);
    if (refused) return refused;
    uint8_t *p = stbi_load_from_memory(data, (int)bytes, &w, &h, &c, 0);
    if (!p) return bad;
    const int turn = orientation(data, bytes), W = turn > 4 ? h : w, H = turn > 4 ? w : h; // above 4 the sides change places
    uint8_t *rgb = malloc((size_t)w * h * 3);
    if (!rgb) { stbi_image_free(p); return "no memory for the image"; }
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const uint8_t *from = p + ((size_t)y * w + x) * c;
        const int a = c == 2 || c == 4 ? from[c - 1] : 255;
        const int fx = turn == 2 || turn == 3 || turn == 7 || turn == 8 ? w - 1 - x : x, fy = turn == 3 || turn == 4 || turn == 6 || turn == 7 ? h - 1 - y : y;
        uint8_t *to = rgb + (turn > 4 ? (size_t)fx * W + fy : (size_t)fy * W + fx) * 3;
        for (int k = 0; k < 3; k++) to[k] = (uint8_t)((from[c > 2 ? k : 0] * a + 255 * (255 - a) + 127) / 255);
    }
    stbi_image_free(p);
    picture_fit(rgb, W, H, out);
    return NULL;
}
