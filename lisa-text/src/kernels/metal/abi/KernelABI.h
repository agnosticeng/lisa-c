#pragma once

// Shader prelude. The ABI headers below also compile as host C++; their
// shared parameter layouts use fixed-width scalars and explicit padding.

#include "kernels/metal/abi/AneFfn.h"
#include "kernels/metal/abi/DraftAttention.h"
#include "kernels/metal/abi/Embedding.h"
#include "kernels/metal/abi/ExecutionGeometry.h"
#include "kernels/metal/abi/GDN.h"
#include "kernels/metal/abi/MoE.h"
#include "kernels/metal/abi/PagedAttention.h"
#include "kernels/metal/abi/RoPE.h"
#include "kernels/metal/abi/RowCopy.h"
#include "kernels/metal/abi/StateCodec.h"
#include "kernels/metal/abi/Sampling.h"
#include "kernels/metal/abi/VerifyTree.h"
#include "kernels/metal/abi/Vision.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;
