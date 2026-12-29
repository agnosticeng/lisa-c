// Modified for lisa: trimmed to the kernels lisa dispatches (see NOTICE).
#include "kernels/metal/common/attention_sequence.h"
#include "kernels/metal/common/kv_extent.h"
#include "kernels/metal/common/kv_path_commit.h"
#include "kernels/metal/common/lane_bindings.h"

// The path commit (kernels/common/kv_path_commit.h) of the q8 pages with
// token-major values the paged attention stores.
PAGED_ATTENTION_PATH_COMMIT(attention_q8_commit_kv2_vt, 2, 256, int8_t, true)
#undef PAGED_ATTENTION_PATH_COMMIT
