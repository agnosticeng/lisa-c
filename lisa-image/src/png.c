// lisa-image: the pixels as a PNG file, through the system's encoder; without the alpha channel when all of it is opaque.
#include "image.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

int png_write(const char *path, const uint8_t *b, int h, int w) {
    const size_t n = (size_t)h * w;
    int opaque = 1;
    for (size_t i = 0; i < n && opaque; i++) opaque = b[i * 4 + 3] == 255;
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const uint8_t *)path, (CFIndex)strlen(path), 0);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef data = CGDataProviderCreateWithData(NULL, b, n * 4, NULL);
    CGImageRef image = CGImageCreate((size_t)w, (size_t)h, 8, 32, (size_t)w * 4, space, (CGBitmapInfo)(opaque ? kCGImageAlphaNoneSkipLast : kCGImageAlphaLast), data, NULL, 0, kCGRenderingIntentDefault);
    CGImageDestinationRef to = url ? CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, NULL) : NULL;
    int ok = image && to;
    if (ok) { CGImageDestinationAddImage(to, image, NULL); ok = CGImageDestinationFinalize(to); }
    if (to) CFRelease(to);
    if (url) CFRelease(url);
    CGImageRelease(image); CGDataProviderRelease(data); CGColorSpaceRelease(space);
    return ok;
}
