#pragma once

// Shader prelude. The ABI headers below also compile as host C++; their
// shared parameter layouts use fixed-width scalars and explicit padding.

#include "kernels/abi/AneFfn.h"
#include "kernels/abi/DraftAttention.h"
#include "kernels/abi/Embedding.h"
#include "kernels/abi/ExecutionGeometry.h"
#include "kernels/abi/GDN.h"
#include "kernels/abi/MoE.h"
#include "kernels/abi/PagedAttention.h"
#include "kernels/abi/RoPE.h"
#include "kernels/abi/RowCopy.h"
#include "kernels/abi/StateCodec.h"
#include "kernels/abi/Sampling.h"
#include "kernels/abi/VerifyTree.h"
#include "kernels/abi/Vision.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;
