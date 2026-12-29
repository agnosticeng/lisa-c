#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "kernels/amd/abi/ExecutionGeometry.h"
#include "kernels/amd/common/opencl.h"

struct DraftMaskRowsParams {
  uint32_t width;
};

static_assert(sizeof(DraftMaskRowsParams) == 4,
              "Draft mask row parameters are 4 bytes on both sides");
