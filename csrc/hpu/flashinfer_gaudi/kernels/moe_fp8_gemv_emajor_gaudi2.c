// SPDX-License-Identifier: Apache-2.0
// Experts stored [E * N / weight_n, K, weight_n] (the down projection, transposed from the checkpoint's [E, N, K], N in
// blocks); its input (moe_fp8_act_gaudi2.c's output) is in natural order.
#define WEIGHT_COORD(n, k, e) {(n) % weight_n, (k), (e) * weight_blocks + (n) / weight_n, 0, 0}
#define X_FIRST(k) (k)
#define X_STEP 1
#include "moe_fp8_gemv_gaudi2.h"
