// The parts of lisa-image that need neither the model nor the GPU. `check FILE`: the noise against torch's, a PNG written
// to FILE, pictures read and resized.
// `check MODEL FILE`: the prompt in FILE as token ids, to compare with another tokenizer's.
#include "../src/image.h"
#include "../src/qwen/qwen.h"
#include <ImageIO/ImageIO.h>

#define CHECK(what, ...) do { if (!(what)) { printf("FAIL: " __VA_ARGS__); printf("\n"); return 1; } } while (0)
static CFMutableDataRef turned(const char *png, int turn) { // the same pixels with a camera's orientation tag
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const uint8_t *)png, (CFIndex)strlen(png), 0);
    CGImageSourceRef from = CGImageSourceCreateWithURL(url, NULL);
    CFMutableDataRef d = CFDataCreateMutable(NULL, 0);
    CGImageDestinationRef to = CGImageDestinationCreateWithData(d, CFSTR("public.tiff"), 1, NULL);
    CFNumberRef n = CFNumberCreate(NULL, kCFNumberIntType, &turn); const void *k = kCGImagePropertyOrientation, *v = n;
    CFDictionaryRef o = CFDictionaryCreate(NULL, &k, &v, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CGImageDestinationAddImageFromSource(to, from, 0, o); CGImageDestinationFinalize(to);
    CFRelease(url); CFRelease(from); CFRelease(to); CFRelease(n); CFRelease(o);
    return d;
}
static int pictures(const char *path) {
    static const struct { int w, h, side, to_w, to_h; } fits[] = { // as the reference rounds them
        {768, 512, 1024, 1248, 832}, {440, 340, 1024, 1152, 896}, {1280, 736, 1024, 1344, 768}, {512, 512, 2048, 2048, 2048}, {1600, 100, 1024, 4096, 256}, {100, 1600, 256, 256, 4096}};
    int w, h;
    for (int i = 0; i < 6; i++) {
        source_fit(fits[i].w, fits[i].h, fits[i].side, &w, &h);
        CHECK(w == fits[i].to_w && h == fits[i].to_h, "%d x %d at %d is %d x %d", fits[i].w, fits[i].h, fits[i].side, w, h);
    }
    // left half opaque red, right half clear green: the clear half is white to the text encoder, and bleeds nowhere
    uint8_t *p = malloc(512 * 256 * 4);
    for (int i = 0; i < 512 * 256; i++) { const int left = i % 512 < 256; p[i * 4] = left ? 255 : 0; p[i * 4 + 1] = left ? 0 : 255; p[i * 4 + 2] = 0; p[i * 4 + 3] = left ? 255 : 0; }
    CHECK(png_write(path, p, 256, 512), "png");
    free(p);
    size_t n; char *png = file_text(path, &n); Picture a, b;
    CHECK(!source_open(png, n, 1024, &a), "a png picture");
    CHECK(a.w == 1440 && a.h == 736, "the picture is %d x %d", a.w, a.h);
    for (int x = 0; x < a.w; x += 10) {
        const uint8_t *v = a.rgba + (size_t)(a.h / 2 * a.w + x) * 4;
        CHECK((x < 700 ? v[3] == 255 : x > 740 ? v[3] == 0 : 1) && (!v[3] || (v[0] >= 254 && v[1] == 0)), "pixel %d is %d %d %d %d", x, v[0], v[1], v[2], v[3]);
    }
    uint8_t *rgb = malloc((size_t)a.w * a.h * 3); source_over_white(&a, rgb);
    CHECK(rgb[1] == 0 && rgb[a.w * 3 - 2] == 255 && rgb[a.w * 3 - 3] == 255, "over white");
    CFMutableDataRef t = turned(path, 6); // a quarter turn clockwise: the left half is on top
    CHECK(!source_sides(CFDataGetBytePtr(t), (size_t)CFDataGetLength(t), &w, &h) && w == 256 && h == 512, "a turned picture is %d x %d", w, h);
    CHECK(!source_open(CFDataGetBytePtr(t), (size_t)CFDataGetLength(t), 1024, &b) && b.w == 736 && b.h == 1440, "a turned picture");
    CHECK(b.rgba[3] == 255 && b.rgba[((size_t)b.w * b.h - 1) * 4 + 3] == 0, "a turned picture's top");
    CHECK(source_open("not an image", 12, 1024, &b), "a picture of text");
    CHECK(source_open(png, 60, 1024, &b), "a cut picture");
    CFRelease(t); free(rgb); free(a.rgba); free(png);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3) {
        int *tok, skip;
        weights_root(argv[1]); tokens_open("processor/tokenizer.json");
        const int n = tokens_prompt(file_text(argv[2], NULL), NULL, 0, &tok, &skip);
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
    char path[1100]; snprintf(path, sizeof path, "%s.picture.png", argv[1]);
    return pictures(path);
}
