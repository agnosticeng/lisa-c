// lisa-core: an encoded picture (on a Mac PNG, JPEG, WebP, GIF, HEIC...; on Linux PNG, JPEG and GIF) as the RGB rows a
// vision tower reads. image.c decodes with the Mac's system, backends/hsa/linux/picture.c with stb_image; prepare.c is both's.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { PICTURE_UNIT = 32, PICTURE_MIN = 65536 }; // sides are multiples of UNIT; least and most pixels
#ifndef PICTURE_MAX
#ifdef __linux__
#define PICTURE_MAX 1048576 // larger ones are made smaller: the tower's time grows with the square of the pixels
#else
#define PICTURE_MAX 4194304
#endif
#endif
typedef struct { uint8_t *rgb; int h, w; } Picture; // h x w x 3 bytes, malloc'd
// NULL, or why the picture cannot be read. Upright, transparent parts over white, its first frame, resized within the
// pixel bounds with its proportions kept.
const char *picture_open(const void *data, size_t bytes, Picture *out);
// For a decoder: why w x h pixels are not taken, or NULL; then its w x h x 3 bytes (malloc'd, freed here) as `out`
const char *picture_refused(int w, int h);
void picture_fit(uint8_t *rgb, int w, int h, Picture *out);
