// lisa-core: pictures decoded by the system and prepared as Splash's server/images.py prepares them for Qwen's tower.
#include "image.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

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
    const char *refused = picture_refused(w, h);
    if (refused) return refused;
    const int longer = w > h ? w : h;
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
    picture_fit(rgb, w, h, out);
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
