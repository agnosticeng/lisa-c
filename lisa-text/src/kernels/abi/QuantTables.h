#pragma once

// Decode-only value tables of the GGUF formats (kernels/abi/QuantFormat.h),
// shared by the GEMM kernels, the token gathers and the host reference decoder
// of the tests.
// Modified for lisa: trimmed to the kernels lisa dispatches (see NOTICE).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define QUANT_CONSTANT constant constexpr
#else
#include <stdint.h>
#define QUANT_CONSTANT inline constexpr
#endif

// The IQ4_NL and IQ4_XS values by 4-bit index: llama.cpp's kvalues_iq4nl,
// whose MIT notice is in THIRD_PARTY_NOTICES.
QUANT_CONSTANT int8_t kIQ4NLValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

#undef QUANT_CONSTANT
