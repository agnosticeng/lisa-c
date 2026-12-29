#pragma once

// Shader prelude. The ABI headers below also compile as host C++; their
// shared parameter layouts use fixed-width scalars and explicit padding.

#include "kernels/amd/abi/AneFfn.h"
#include "kernels/amd/abi/DraftAttention.h"
#include "kernels/amd/abi/Embedding.h"
#include "kernels/amd/abi/ExecutionGeometry.h"
#include "kernels/amd/abi/GDN.h"
#include "kernels/amd/abi/MoE.h"
#include "kernels/amd/abi/PagedAttention.h"
#include "kernels/amd/abi/RoPE.h"
#include "kernels/amd/abi/RowCopy.h"
#include "kernels/amd/abi/StateCodec.h"
#include "kernels/amd/abi/Sampling.h"
#include "kernels/amd/abi/VerifyTree.h"
#include "kernels/amd/abi/Vision.h"
#include "kernels/amd/common/opencl.h"
