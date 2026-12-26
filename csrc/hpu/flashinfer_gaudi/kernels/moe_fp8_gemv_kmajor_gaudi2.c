// SPDX-License-Identifier: Apache-2.0
// Experts stored [K, E, N] (the gate/up projection: one [K, E * N] matrix for the all-experts prefill GEMM).
#define WEIGHT_COORD(n, k, e) {(n), (e), (k), 0, 0}
#define X_FIRST(k) (k)
#define X_STEP 1
#include "moe_fp8_gemv_gaudi2.h"
