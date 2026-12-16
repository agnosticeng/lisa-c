// lisa-core: pictures decoded by the system and prepared as Splash's server/images.py prepares them for Qwen's tower.
#include "image.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <math.h>

enum { SOURCE_MAX = 64 << 20, ASPECT_MAX = 200 }; // pixels before the resize; the longer side over the shorter

// Qwen2-VL's smart resize: both sides whole units, the area within the bounds (the upper one first), halves to even
static void fit(int h, int w, int *oh, int *ow) {
    const double U = PICTURE_UNIT;
    double a = rint(h / U) * U, b = rint(w / U) * U;
    if (a * b > PICTURE_MAX) {
        const double s = sqrt((double)h * w / PICTURE_MAX);
        a = fmax(U, floor(h / s / U) * U); b = fmax(U, floor(w / s / U) * U);
    } else if (a * b < PICTURE_MIN) {
        const double s = sqrt(PICTURE_MIN / ((double)h * w));
        a = ceil(h * s / U) * U; b = ceil(w * s / U) * U;
    }
    while (a * b > PICTURE_MAX) if (a >= b && a > U) a -= U; else b -= U;
    *oh = (int)a; *ow = (int)b;
}

// One axis of Pillow's bicubic resize in its fixed point: n lines of `in` pixels become n lines of `out`. A pixel is
// `step` bytes after the one before it in its line, a line `line` bytes after the line before, in x and in y.
static double cubic(double x) {
    x = fabs(x);
    return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0;
}
static void resize(const uint8_t *x, int in, size_t xstep, size_t xline, uint8_t *y, int out, size_t ystep, size_t yline, int n) {
    const double scale = (double)in / out, wide = fmax(scale, 1), reach = 2 * wide;
    const int most = (int)ceil(reach) * 2 + 1;
    double *k = malloc(sizeof *k * (size_t)most); int *q = malloc(sizeof *q * (size_t)most);
    for (int o = 0; o < out; o++) {
        const double center = (o + 0.5) * scale;
        int from = (int)(center - reach + 0.5), to = (int)(center + reach + 0.5);
        if (from < 0) from = 0;
        if (to > in) to = in;
        double sum = 0;
        for (int i = from; i < to; i++) sum += k[i - from] = cubic((i - center + 0.5) * (1 / wide));
        for (int i = 0; i < to - from; i++) { const double v = k[i] / sum * (1 << 22); q[i] = (int)(v < 0 ? v - 0.5 : v + 0.5); }
        for (int l = 0; l < n; l++) for (int c = 0; c < 3; c++) {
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
// The picture's values as stored, with no colour conversion where its space is RGB or grey, over white: w x h pixels of
// *step bytes
static uint8_t *pixels(CGImageRef image, int w, int h, int *step) {
    CGColorSpaceRef own = CGImageGetColorSpace(image), space;
    const CGColorSpaceModel model = own ? CGColorSpaceGetModel(own) : kCGColorSpaceModelUnknown;
    *step = model == kCGColorSpaceModelMonochrome ? 1 : 4;
    const CGBitmapInfo info = *step == 1 ? (CGBitmapInfo)kCGImageAlphaNone : (CGBitmapInfo)kCGImageAlphaNoneSkipLast;
    space = model == kCGColorSpaceModelMonochrome || model == kCGColorSpaceModelRGB ? CGColorSpaceRetain(own) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    const size_t bytes = (size_t)w * h * *step;
    uint8_t *p = malloc(bytes);
    CGContextRef c = p ? CGBitmapContextCreate(p, w, h, 8, (size_t)w * *step, space, info) : NULL;
    if (!c && p && *step == 4) { // a space no context draws in
        CGColorSpaceRelease(space); space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        c = CGBitmapContextCreate(p, w, h, 8, (size_t)w * 4, space, info);
    }
    CGColorSpaceRelease(space);
    if (!c) { free(p); return NULL; }
    memset(p, 255, bytes);
    CGContextSetInterpolationQuality(c, kCGInterpolationNone);
    CGContextDrawImage(c, CGRectMake(0, 0, w, h), image);
    CGContextRelease(c);
    return p;
}
static const char *prepare(CGImageSourceRef src, Picture *out) {
    static const char bad[] = "could not process image"; // Splash's words
    CFDictionaryRef d = src ? CGImageSourceCopyPropertiesAtIndex(src, 0, NULL) : NULL;
    int w = number(d, kCGImagePropertyPixelWidth), h = number(d, kCGImagePropertyPixelHeight);
    const int turned = number(d, kCGImagePropertyOrientation) > 1;
    if (d) CFRelease(d);
    if (w <= 0 || h <= 0) return bad;
    if ((int64_t)w * h > SOURCE_MAX) return "the image has more than 64 million pixels";
    const int longer = w > h ? w : h, shorter = w > h ? h : w;
    if (longer > ASPECT_MAX * (int64_t)shorter) return "the image's sides differ by more than 200 times";
    CGImageRef image;
    if (turned) { // a camera's orientation tag: the system turns it upright, at its own size
        const void *k[] = {kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform, kCGImageSourceThumbnailMaxPixelSize};
        CFNumberRef most = CFNumberCreate(NULL, kCFNumberIntType, &longer);
        const void *v[] = {kCFBooleanTrue, kCFBooleanTrue, most};
        CFDictionaryRef o = CFDictionaryCreate(NULL, k, v, 3, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        image = CGImageSourceCreateThumbnailAtIndex(src, 0, o);
        CFRelease(o); CFRelease(most);
    } else image = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    if (!image) return bad;
    int step;
    w = (int)CGImageGetWidth(image); h = (int)CGImageGetHeight(image);
    uint8_t *p = pixels(image, w, h, &step);
    CGImageRelease(image);
    if (!p) return bad;
    uint8_t *rgb = malloc((size_t)w * h * 3);
    for (size_t i = 0, n = (size_t)w * h; i < n; i++) for (int c = 0; c < 3; c++) rgb[i * 3 + c] = p[i * step + (step == 4 ? c : 0)];
    free(p);
    fit(h, w, &out->h, &out->w);
    if (out->w != w) { // the rows, then the columns
        uint8_t *y = malloc((size_t)out->w * h * 3);
        resize(rgb, w, 3, (size_t)w * 3, y, out->w, 3, (size_t)out->w * 3, h);
        free(rgb); rgb = y;
    }
    if (out->h != h) {
        uint8_t *y = malloc((size_t)out->w * out->h * 3);
        resize(rgb, h, (size_t)out->w * 3, 3, y, out->h, (size_t)out->w * 3, 3, out->w);
        free(rgb); rgb = y;
    }
    out->rgb = rgb;
    return NULL;
}
const char *picture_open(const void *data, size_t bytes, Picture *out) {
    CFDataRef d = CFDataCreateWithBytesNoCopy(NULL, data, (CFIndex)bytes, kCFAllocatorNull);
    CGImageSourceRef src = CGImageSourceCreateWithData(d, NULL);
    const char *err = prepare(src, out);
    if (src) CFRelease(src);
    CFRelease(d);
    return err;
}
