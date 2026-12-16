// lisa-core: an encoded picture (PNG, JPEG, WebP, GIF, HEIC...) as the RGB rows a vision tower reads.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { PICTURE_UNIT = 32, PICTURE_MIN = 65536, PICTURE_MAX = 4194304 }; // sides are multiples of UNIT; least and most pixels
typedef struct { uint8_t *rgb; int h, w; } Picture; // h x w x 3 bytes, malloc'd
// NULL, or why the picture cannot be read. Upright, transparent parts over white, its first frame, resized within the
// pixel bounds with its proportions kept.
const char *picture_open(const void *data, size_t bytes, Picture *out);
