// lisa-image: the pictures an edit starts from: image files decoded by the system, upright and in sRGB, resized as the
// reference does (Pillow's Lanczos, in its fixed point, on premultiplied pixels).
#include "image.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

enum { SOURCE_MAX = 64 << 20, ASPECT_MAX = LISA_DRAW_SIDE_MAX / LISA_DRAW_SIDE_MIN }; // pixels before the resize; the longer side over the shorter

// About side x side pixels in the proportions of w x h: whole multiples of 32, every side within what can be drawn
void source_fit(int w, int h, int side, int *ow, int *oh) {
    const double U = LISA_DRAW_MULTIPLE, ratio = (double)w / h, wide = sqrt(ratio > 1 ? ratio : 1 / ratio);
    const double s = fmax(fmin(side, LISA_DRAW_SIDE_MAX / wide), LISA_DRAW_SIDE_MIN * wide), width = sqrt(s * s * ratio);
    *ow = (int)(rint(width / U) * U); *oh = (int)(rint(width / ratio / U) * U);
}

static double lanczos(double x) {
    x = fabs(x) * M_PI;
    return x >= 3 * M_PI ? 0 : x == 0 ? 1 : sin(x) / x * (sin(x / 3) / (x / 3));
}
// One axis: n lines of `in` pixels become n lines of `out`. A pixel is `step` bytes after the one before it in its line, a
// line `line` bytes after the line before, in x and in y.
static void resize(const uint8_t *x, int in, size_t xstep, size_t xline, uint8_t *y, int out, size_t ystep, size_t yline, int n) {
    const double scale = (double)in / out, wide = fmax(scale, 1), reach = 3 * wide;
    const size_t most = (size_t)ceil(reach) * 2 + 1;
    double *k = malloc(sizeof *k * most); int *q = malloc(sizeof *q * most);
    if (!k || !q) fatal("out of memory");
    for (int o = 0; o < out; o++) {
        const double center = (o + 0.5) * scale;
        int from = (int)(center - reach + 0.5), to = (int)(center + reach + 0.5);
        if (from < 0) from = 0;
        if (to > in) to = in;
        double sum = 0;
        for (int i = from; i < to; i++) sum += k[i - from] = lanczos((i - center + 0.5) * (1 / wide));
        for (int i = 0; i < to - from; i++) { const double v = k[i] * (1 / sum) * (1 << 22); q[i] = (int)(v < 0 ? v - 0.5 : v + 0.5); }
        for (int l = 0; l < n; l++) for (int c = 0; c < 4; c++) {
            const uint8_t *p = x + (size_t)l * xline + (size_t)from * xstep + c;
            int v = 1 << 21;
            for (int i = 0; i < to - from; i++, p += xstep) v += *p * q[i];
            v >>= 22;
            y[(size_t)l * yline + (size_t)o * ystep + c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }
    free(k); free(q);
}

static int number(CFDictionaryRef d, CFStringRef k) { int v = 0; CFNumberRef n = d ? CFDictionaryGetValue(d, k) : NULL; if (n) CFNumberGetValue(n, kCFNumberIntType, &v); return v; }
static const char *sides(CGImageSourceRef src, int *w, int *h, int *turn) { // as the picture is seen; turn: its orientation tag
    CFDictionaryRef d = src ? CGImageSourceCopyPropertiesAtIndex(src, 0, NULL) : NULL;
    const int a = number(d, kCGImagePropertyPixelWidth), b = number(d, kCGImagePropertyPixelHeight);
    *turn = number(d, kCGImagePropertyOrientation);
    if (d) CFRelease(d);
    *w = *turn > 4 ? b : a; *h = *turn > 4 ? a : b;
    if (a <= 0 || b <= 0) return "it is not an image file the system reads";
    if ((int64_t)a * b > SOURCE_MAX) return "it has more than 64 million pixels";
    if ((int64_t)a > (int64_t)ASPECT_MAX * b || (int64_t)b > (int64_t)ASPECT_MAX * a) return "one of its sides is more than 16 times the other";
    return NULL;
}
static CGImageSourceRef reader(const void *bytes, size_t size) {
    CFDataRef d = CFDataCreateWithBytesNoCopy(NULL, bytes, (CFIndex)size, kCFAllocatorNull);
    CGImageSourceRef src = d ? CGImageSourceCreateWithData(d, NULL) : NULL;
    if (d) CFRelease(d);
    return src;
}
const char *source_sides(const void *bytes, size_t size, int *w, int *h) {
    int turn; CGImageSourceRef src = reader(bytes, size);
    const char *why = sides(src, w, h, &turn);
    if (src) CFRelease(src);
    return why;
}

static uint8_t *decoded(CGImageRef image, int w, int h) { // premultiplied, in sRGB
    CGColorSpaceRef own = CGImageGetColorSpace(image), space;
    const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(image);
    const int grey = own && CGColorSpaceGetModel(own) == kCGColorSpaceModelMonochrome && (alpha == kCGImageAlphaNone || alpha == kCGImageAlphaNoneSkipLast || alpha == kCGImageAlphaNoneSkipFirst);
    const size_t n = (size_t)w * h;
    uint8_t *p = calloc(n, 4);
    if (!p) return NULL;
    space = grey ? CGColorSpaceRetain(own) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB); // grey values as stored, as Pillow takes them
    CGContextRef c = CGBitmapContextCreate(p, w, h, 8, (size_t)w * (grey ? 1 : 4), space, (CGBitmapInfo)(grey ? kCGImageAlphaNone : kCGImageAlphaPremultipliedLast));
    CGColorSpaceRelease(space);
    if (!c) { free(p); return NULL; }
    CGContextSetInterpolationQuality(c, kCGInterpolationNone);
    CGContextSetBlendMode(c, kCGBlendModeCopy);
    CGContextDrawImage(c, CGRectMake(0, 0, w, h), image);
    CGContextRelease(c);
    if (grey) for (size_t i = n; i--;) { const uint8_t v = p[i]; p[i * 4] = p[i * 4 + 1] = p[i * 4 + 2] = v; p[i * 4 + 3] = 255; }
    return p;
}
const char *source_open(const void *bytes, size_t size, int side, Picture *out) {
    static const char bad[] = "the system could not decode it";
    CGImageSourceRef src = reader(bytes, size); int w, h, turn;
    const char *why = sides(src, &w, &h, &turn);
    if (why) { if (src) CFRelease(src); return why; }
    CGImageRef image;
    if (turn > 1) { // a camera's orientation tag: the system turns it upright, at its own size
        const int longer = w > h ? w : h;
        const void *k[] = {kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform, kCGImageSourceThumbnailMaxPixelSize};
        CFNumberRef most = CFNumberCreate(NULL, kCFNumberIntType, &longer);
        const void *v[] = {kCFBooleanTrue, kCFBooleanTrue, most};
        CFDictionaryRef o = CFDictionaryCreate(NULL, k, v, 3, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        image = CGImageSourceCreateThumbnailAtIndex(src, 0, o);
        CFRelease(o); CFRelease(most);
    } else image = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    if (!image) return bad;
    w = (int)CGImageGetWidth(image); h = (int)CGImageGetHeight(image);
    uint8_t *p = decoded(image, w, h);
    CGImageRelease(image);
    if (!p) return bad;
    source_fit(w, h, side, &out->w, &out->h);
    if (out->w != w) { // the rows, then the columns
        uint8_t *y = malloc((size_t)out->w * h * 4);
        if (!y) fatal("out of memory");
        resize(p, w, 4, (size_t)w * 4, y, out->w, 4, (size_t)out->w * 4, h);
        free(p); p = y;
    }
    if (out->h != h) {
        uint8_t *y = malloc((size_t)out->w * out->h * 4);
        if (!y) fatal("out of memory");
        resize(p, h, (size_t)out->w * 4, 4, y, out->h, (size_t)out->w * 4, 4, out->w);
        free(p); p = y;
    }
    for (size_t i = 0, n = (size_t)out->w * out->h; i < n; i++) { // the colours without their alpha
        uint8_t *v = p + i * 4; const int a = v[3];
        if (a && a < 255) for (int c = 0; c < 3; c++) { const int u = 255 * v[c] / a; v[c] = (uint8_t)(u > 255 ? 255 : u); }
    }
    out->rgba = p;
    return NULL;
}
void source_over_white(const Picture *p, uint8_t *rgb) { // as Pillow pastes it
    for (size_t i = 0, n = (size_t)p->w * p->h; i < n; i++) {
        const uint8_t *v = p->rgba + i * 4;
        for (int c = 0; c < 3; c++) { const int t = 255 * (255 - v[3]) + v[c] * v[3] + 128; rgb[i * 3 + c] = (uint8_t)((t + (t >> 8)) >> 8); }
    }
}
