// SPDX-License-Identifier: Apache-2.0
// MiniMax-H3's TPC kernel library: its own GUIDs (minimax_h3_*), every other GUID forwarded to the stock
// libtpc_kernels.so. GC_KERNEL_PATH names one library when the recipe cache is on, and naming a custom one hides
// Synapse's stock database, so this library chains to it (dlopen by soname: the copy next to the libSynapse the
// process loaded, through LD_LIBRARY_PATH).
#include <dlfcn.h>

#include <cstring>

#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_o_start;
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_o_end;
// The row kernel with its row maxima, and the one-pass row kernel against a given shift (attention_seed /
// attention_shift recipes).
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_max_o_start;
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_max_o_end;
extern unsigned char _binary_h3_exp2_rows_shift_f16_gaudi2_o_start;
extern unsigned char _binary_h3_exp2_rows_shift_f16_gaudi2_o_end;
extern unsigned char _binary_h3_exp2_cols_f16_gaudi2_o_start;
extern unsigned char _binary_h3_exp2_cols_f16_gaudi2_o_end;
extern unsigned char _binary_h3_exp2_cols_lin_f16_gaudi2_o_start;
extern unsigned char _binary_h3_exp2_cols_lin_f16_gaudi2_o_end;
#ifdef H3_EXPERIMENTAL_KERNELS
// Timing-only variants (CMakeLists.txt H3_EXPERIMENTAL_KERNELS): the same glue, another ELF.
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_v1_o_start;
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_v1_o_end;
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_v2_o_start;
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_v2_o_end;
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_v4_o_start;
extern unsigned char _binary_h3_exp2_rows_f16_gaudi2_v4_o_end;
extern unsigned char _binary_h3_exp2_shift_f16_gaudi2_o_start;
extern unsigned char _binary_h3_exp2_shift_f16_gaudi2_o_end;
#endif

namespace tpc_lib_api {
struct _TensorManipulationSuggestion;
}

namespace {
using namespace tpc_lib_api;

constexpr char kExp2Rows[] = "minimax_h3_exp2_rows_f16";
// Arbitrary bound: rows past the kernel's MAX_TILES tiles (38912 keys) re-read their tail from HBM, so the kernel
// has no structural limit; checked on the card against eager attention at 47936 and 73408 keys
// (devtools/hpu/minimax_h3_aot_tp_check.py).
constexpr uint64_t kMaxKeys = 1024 * 128;

void* stock_library() {
    static void* handle = dlopen("libtpc_kernels.so", RTLD_NOW | RTLD_LOCAL);
    return handle;
}

template <typename Function>
Function stock_symbol(const char* name) {
    void* handle = stock_library();
    return handle ? reinterpret_cast<Function>(dlsym(handle, name)) : nullptr;
}

bool custom_guid(const char* name) {
    constexpr char prefix[] = "minimax_h3_";
    return std::strncmp(name, prefix, sizeof(prefix) - 1) == 0;
}

// Tensor dim `dim` whole at every index point.
void whole(DimIndexSpaceMapping& mapping, uint64_t size) {
    mapping.indexSpaceDim = 0;
    mapping.a = 0;
    mapping.start_b = 0;
    mapping.end_b = static_cast<float>(size - 1);
}

// Tensor dim `dim` one element per index point of index dim `index`.
void per_point(DimIndexSpaceMapping& mapping, uint32_t index) {
    mapping.indexSpaceDim = index;
    mapping.a = 1;
    mapping.start_b = 0;
    mapping.end_b = 0;
}

// scores [B, H, R, L] FP16, live [1] I32 -> probs [B, H, R, L] BF16, sums [B, H, R, 1] F32 (Synapse order: L
// innermost). Index space [R, H, B]: one row a point.
// with_max: a third output, the row maxima F32 [B, H, R, 1] (minimax_h3_exp2_rows_max_f16).
GlueCodeReturn exp2_rows(HabanaKernelParams* params, HabanaKernelInstantiation* instance,
                         const unsigned char* elf_start, const unsigned char* elf_end, bool with_max = false) {
    if (params->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (params->outputTensorNr != (with_max ? 3u : 2u)) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!params->inputTensors || !params->outputTensors || !instance->inputTensorAccessPattern ||
        !instance->outputTensorAccessPattern)
        return GLUE_FAILED;
    const auto& scores = params->inputTensors[0].geometry;
    const auto& live = params->inputTensors[1].geometry;
    const auto& probs = params->outputTensors[0].geometry;
    const auto& sums = params->outputTensors[1].geometry;
    if (scores.dataType != DATA_F16 || live.dataType != DATA_I32 ||
        probs.dataType != DATA_BF16 || sums.dataType != DATA_F32)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (scores.dims != 4 || probs.dims != 4 || sums.dims != 4 || live.dims != 1 ||
        live.maxSizes[0] != 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t keys = scores.maxSizes[0];
    if (keys == 0 || keys % 128 || keys > kMaxKeys)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    for (int d = 0; d < 4; ++d) {
        if (probs.maxSizes[d] != scores.maxSizes[d]) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        const uint64_t row_size = d == 0 ? 1 : scores.maxSizes[d];
        if (sums.maxSizes[d] != row_size) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    instance->indexSpaceRank = 3;
    instance->indexSpaceGeometry[0] = scores.maxSizes[1];
    instance->indexSpaceGeometry[1] = scores.maxSizes[2];
    instance->indexSpaceGeometry[2] = scores.maxSizes[3];
    auto rows = [](TensorAccessPattern& pattern, uint64_t width) {
        std::memset(&pattern, 0, sizeof(pattern));
        whole(pattern.mapping[0], width);
        per_point(pattern.mapping[1], 0);
        per_point(pattern.mapping[2], 1);
        per_point(pattern.mapping[3], 2);
    };
    rows(instance->inputTensorAccessPattern[0], keys);
    std::memset(&instance->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern));
    whole(instance->inputTensorAccessPattern[1].mapping[0], 1);
    rows(instance->outputTensorAccessPattern[0], keys);
    rows(instance->outputTensorAccessPattern[1], 1);
    if (with_max) {
        const auto& maxima = params->outputTensors[2].geometry;
        if (maxima.dataType != DATA_F32 || maxima.dims != 4) return GLUE_INCOMPATIBLE_DATA_TYPE;
        for (int d = 0; d < 4; ++d)
            if (maxima.maxSizes[d] != sums.maxSizes[d]) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        rows(instance->outputTensorAccessPattern[2], 1);
    }
    instance->kernel.paramsNr = 0;
    const unsigned size = elf_end - elf_start;
    const unsigned capacity = instance->kernel.elfSize;
    instance->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!instance->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(instance->kernel.kernelElf, elf_start, size);
    return GLUE_SUCCESS;
}
constexpr char kExp2RowsMax[] = "minimax_h3_exp2_rows_max_f16";
constexpr char kExp2Cols[] = "minimax_h3_exp2_cols_f16";
constexpr char kExp2ColsLin[] = "minimax_h3_exp2_cols_lin_f16";

// scores_t [K, Q] FP16 (Q innermost, a multiple of 128), live [1] I32 -> probs_t [K, Q] BF16, sums and maxima
// [Q / 128, 2, 64] F32. Index space [Q / 128]: a point is 128 queries over every key.
// linear: minimax_h3_exp2_cols_lin_f16 (2^x linear in the mantissa), same tensors.
GlueCodeReturn exp2_cols(HabanaKernelParams* params, HabanaKernelInstantiation* instance, bool linear = false) {
    constexpr uint32_t outputs = 3;
    if (params->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (params->outputTensorNr != outputs) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!params->inputTensors || !params->outputTensors || !instance->inputTensorAccessPattern ||
        !instance->outputTensorAccessPattern)
        return GLUE_FAILED;
    const auto& scores = params->inputTensors[0].geometry;
    const auto& live = params->inputTensors[1].geometry;
    const auto& probs = params->outputTensors[0].geometry;
    if (scores.dataType != DATA_F16 || live.dataType != DATA_I32 || probs.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    for (uint32_t o = 1; o < outputs; ++o)
        if (params->outputTensors[o].geometry.dataType != DATA_F32) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (scores.dims != 2 || probs.dims != 2 || live.dims != 1 || live.maxSizes[0] != 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t queries = scores.maxSizes[0];
    const uint64_t keys = scores.maxSizes[1];
    if (queries == 0 || queries % 128 || keys == 0 || keys > kMaxKeys) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (probs.maxSizes[0] != queries || probs.maxSizes[1] != keys) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    for (uint32_t o = 1; o < outputs; ++o) {
        const auto& g = params->outputTensors[o].geometry;
        if (g.dims != 3 || g.maxSizes[0] != 64 || g.maxSizes[1] != 2 || g.maxSizes[2] != queries / 128)
            return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    instance->indexSpaceRank = 1;
    instance->indexSpaceGeometry[0] = queries / 128;
    auto columns = [](TensorAccessPattern& pattern, uint64_t keys) {
        std::memset(&pattern, 0, sizeof(pattern));
        pattern.mapping[0].indexSpaceDim = 0;
        pattern.mapping[0].a = 128;
        pattern.mapping[0].start_b = 0;
        pattern.mapping[0].end_b = 127;
        whole(pattern.mapping[1], keys);
    };
    auto groups = [](TensorAccessPattern& pattern) {
        std::memset(&pattern, 0, sizeof(pattern));
        whole(pattern.mapping[0], 64);
        whole(pattern.mapping[1], 2);
        per_point(pattern.mapping[2], 0);
    };
    columns(instance->inputTensorAccessPattern[0], keys);
    std::memset(&instance->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern));
    whole(instance->inputTensorAccessPattern[1].mapping[0], 1);
    columns(instance->outputTensorAccessPattern[0], keys);
    for (uint32_t o = 1; o < outputs; ++o) groups(instance->outputTensorAccessPattern[o]);
    instance->kernel.paramsNr = 0;
    const unsigned char* elf = linear ? &_binary_h3_exp2_cols_lin_f16_gaudi2_o_start
                                      : &_binary_h3_exp2_cols_f16_gaudi2_o_start;
    const unsigned char* elf_end = linear ? &_binary_h3_exp2_cols_lin_f16_gaudi2_o_end
                                          : &_binary_h3_exp2_cols_f16_gaudi2_o_end;
    const unsigned size = elf_end - elf;
    const unsigned capacity = instance->kernel.elfSize;
    instance->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!instance->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(instance->kernel.kernelElf, elf, size);
    return GLUE_SUCCESS;
}
constexpr char kExp2RowsShift[] = "minimax_h3_exp2_rows_shift_f16";

// scores [B, H, R, L] FP16, live [1] I32, shift [B, H, R, 1] F32 -> probs [B, H, R, L] BF16, sums and maxima
// [B, H, R, 1] F32. Index space [R, H, B]: one row a point, as exp2_rows.
GlueCodeReturn exp2_rows_shift(HabanaKernelParams* params, HabanaKernelInstantiation* instance) {
    if (params->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (params->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!params->inputTensors || !params->outputTensors || !instance->inputTensorAccessPattern ||
        !instance->outputTensorAccessPattern)
        return GLUE_FAILED;
    const auto& scores = params->inputTensors[0].geometry;
    const auto& live = params->inputTensors[1].geometry;
    const auto& shift = params->inputTensors[2].geometry;
    if (scores.dataType != DATA_F16 || live.dataType != DATA_I32 || shift.dataType != DATA_F32 ||
        params->outputTensors[0].geometry.dataType != DATA_BF16 ||
        params->outputTensors[1].geometry.dataType != DATA_F32 ||
        params->outputTensors[2].geometry.dataType != DATA_F32)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (scores.dims != 4 || shift.dims != 4 || live.dims != 1 || live.maxSizes[0] != 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t keys = scores.maxSizes[0];
    if (keys == 0 || keys % 128 || keys > kMaxKeys) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    for (int d = 0; d < 4; ++d) {
        const uint64_t row_size = d == 0 ? 1 : scores.maxSizes[d];
        if (shift.maxSizes[d] != row_size) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (params->outputTensors[0].geometry.maxSizes[d] != scores.maxSizes[d]) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        for (int o = 1; o < 3; ++o)
            if (params->outputTensors[o].geometry.maxSizes[d] != row_size) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    instance->indexSpaceRank = 3;
    instance->indexSpaceGeometry[0] = scores.maxSizes[1];
    instance->indexSpaceGeometry[1] = scores.maxSizes[2];
    instance->indexSpaceGeometry[2] = scores.maxSizes[3];
    auto rows = [](TensorAccessPattern& pattern, uint64_t width) {
        std::memset(&pattern, 0, sizeof(pattern));
        whole(pattern.mapping[0], width);
        per_point(pattern.mapping[1], 0);
        per_point(pattern.mapping[2], 1);
        per_point(pattern.mapping[3], 2);
    };
    rows(instance->inputTensorAccessPattern[0], keys);
    std::memset(&instance->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern));
    whole(instance->inputTensorAccessPattern[1].mapping[0], 1);
    rows(instance->inputTensorAccessPattern[2], 1);
    rows(instance->outputTensorAccessPattern[0], keys);
    rows(instance->outputTensorAccessPattern[1], 1);
    rows(instance->outputTensorAccessPattern[2], 1);
    instance->kernel.paramsNr = 0;
    const unsigned size = &_binary_h3_exp2_rows_shift_f16_gaudi2_o_end - &_binary_h3_exp2_rows_shift_f16_gaudi2_o_start;
    const unsigned capacity = instance->kernel.elfSize;
    instance->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!instance->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(instance->kernel.kernelElf, &_binary_h3_exp2_rows_shift_f16_gaudi2_o_start, size);
    return GLUE_SUCCESS;
}

#ifdef H3_EXPERIMENTAL_KERNELS
constexpr char kExp2Shift[] = "minimax_h3_exp2_shift_f16";
// Keys an index point takes (the kernel's GROUP_TILES x 128): every H3 row bucket is a multiple of it.
constexpr uint64_t kShiftGroup = 640;

// scores [B, H, R, L] FP16, shift [B, H, R, 1] F32, live [1] I32 -> probs [B, H, R, L] BF16, group_max
// [B, H, R, L / 640] F32. Index space [L / 640, R, H, B]: a point is one row's 640 keys, so the keys can be sliced.
GlueCodeReturn exp2_shift(HabanaKernelParams* params, HabanaKernelInstantiation* instance) {
    if (params->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (params->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!params->inputTensors || !params->outputTensors || !instance->inputTensorAccessPattern ||
        !instance->outputTensorAccessPattern)
        return GLUE_FAILED;
    const auto& scores = params->inputTensors[0].geometry;
    const auto& shift = params->inputTensors[1].geometry;
    const auto& live = params->inputTensors[2].geometry;
    const auto& probs = params->outputTensors[0].geometry;
    const auto& group_max = params->outputTensors[1].geometry;
    if (scores.dataType != DATA_F16 || shift.dataType != DATA_F32 || live.dataType != DATA_I32 ||
        probs.dataType != DATA_BF16 || group_max.dataType != DATA_F32)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (scores.dims != 4 || shift.dims != 4 || probs.dims != 4 || group_max.dims != 4 || live.dims != 1 ||
        live.maxSizes[0] != 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t keys = scores.maxSizes[0];
    if (keys == 0 || keys % kShiftGroup || keys > kMaxKeys) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    for (int d = 0; d < 4; ++d) {
        if (probs.maxSizes[d] != scores.maxSizes[d]) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        if (shift.maxSizes[d] != (d == 0 ? 1 : scores.maxSizes[d])) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (group_max.maxSizes[d] != (d == 0 ? keys / kShiftGroup : scores.maxSizes[d]))
            return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    instance->indexSpaceRank = 4;
    instance->indexSpaceGeometry[0] = keys / kShiftGroup;
    instance->indexSpaceGeometry[1] = scores.maxSizes[1];
    instance->indexSpaceGeometry[2] = scores.maxSizes[2];
    instance->indexSpaceGeometry[3] = scores.maxSizes[3];
    auto rows = [](TensorAccessPattern& pattern) {
        std::memset(&pattern, 0, sizeof(pattern));
        per_point(pattern.mapping[1], 1);
        per_point(pattern.mapping[2], 2);
        per_point(pattern.mapping[3], 3);
    };
    auto keyed = [&](TensorAccessPattern& pattern, uint64_t per_point_keys) {
        rows(pattern);
        pattern.mapping[0].indexSpaceDim = 0;
        pattern.mapping[0].a = static_cast<float>(per_point_keys);
        pattern.mapping[0].start_b = 0;
        pattern.mapping[0].end_b = static_cast<float>(per_point_keys - 1);
    };
    keyed(instance->inputTensorAccessPattern[0], kShiftGroup);
    rows(instance->inputTensorAccessPattern[1]);
    whole(instance->inputTensorAccessPattern[1].mapping[0], 1);
    std::memset(&instance->inputTensorAccessPattern[2], 0, sizeof(TensorAccessPattern));
    whole(instance->inputTensorAccessPattern[2].mapping[0], 1);
    keyed(instance->outputTensorAccessPattern[0], kShiftGroup);
    keyed(instance->outputTensorAccessPattern[1], 1);
    instance->kernel.paramsNr = 0;
    const unsigned size = &_binary_h3_exp2_shift_f16_gaudi2_o_end - &_binary_h3_exp2_shift_f16_gaudi2_o_start;
    const unsigned capacity = instance->kernel.elfSize;
    instance->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!instance->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(instance->kernel.kernelElf, &_binary_h3_exp2_shift_f16_gaudi2_o_start, size);
    return GLUE_SUCCESS;
}
#endif
}  // namespace

extern "C" {

uint64_t GetLibVersion() {
    auto stock = stock_symbol<pfnGetLibVersion>("GetLibVersion");
    return stock ? stock() : 0;
}

GlueCodeReturn GetSuggestedManipulation(const HabanaKernelParams* params, _TensorManipulationSuggestion* suggestion) {
    if (!params || !suggestion) return GLUE_FAILED;
    if (custom_guid(params->guid.name)) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
    auto stock = stock_symbol<decltype(&GetSuggestedManipulation)>("GetSuggestedManipulation");
    return stock ? stock(params, suggestion) : GLUE_FAILED;
}

GlueCodeReturn GetSupportedDataLayouts(const HabanaKernelParams* params, NodeDataLayouts* layouts, uint32_t* count) {
    if (!params || !count) return GLUE_FAILED;
    if (custom_guid(params->guid.name)) {
        // One don't-care layout: zero layouts fails the compilation.
        *count = 1;
        if (layouts) {
            for (uint32_t i = 0; i < layouts->inputTensorNr; ++i)
                std::memset(layouts->inputs[i].layout, 'x', sizeof(layouts->inputs[i].layout));
            for (uint32_t i = 0; i < layouts->outputTensorNr; ++i)
                std::memset(layouts->outputs[i].layout, 'x', sizeof(layouts->outputs[i].layout));
            for (uint32_t i = 0; i < layouts->shapeTensorNr; ++i)
                std::memset(layouts->shapeTensors[i].layout, 'x', sizeof(layouts->shapeTensors[i].layout));
        }
        return GLUE_SUCCESS;
    }
    auto stock = stock_symbol<pfnGetSupportedDataLayout>("GetSupportedDataLayouts");
    return stock ? stock(params, layouts, count) : GLUE_FAILED;
}

GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    if (!count) return GLUE_FAILED;
    auto stock = stock_symbol<decltype(&GetKernelGuids)>("GetKernelGuids");
    if (!stock) return GLUE_FAILED;
    if (device != DEVICE_ID_GAUDI2) return stock(device, count, guids);
#ifdef H3_EXPERIMENTAL_KERNELS
    constexpr uint32_t custom = 9;
#else
    constexpr uint32_t custom = 5;
#endif
    uint32_t stock_count = 0;
    const auto status = stock(device, &stock_count, nullptr);
    if (status != GLUE_SUCCESS) return status;
    const uint32_t capacity = *count;
    *count = custom + stock_count;
    if (!guids || capacity == 0) return GLUE_SUCCESS;
    if (capacity < *count) return GLUE_FAILED;
    std::memset(guids, 0, custom * sizeof(GuidInfo));
    std::strcpy(guids[0].name, kExp2Rows);
    std::strcpy(guids[1].name, kExp2RowsMax);
    std::strcpy(guids[2].name, kExp2RowsShift);
    std::strcpy(guids[3].name, kExp2Cols);
    std::strcpy(guids[4].name, kExp2ColsLin);
#ifdef H3_EXPERIMENTAL_KERNELS
    std::strcpy(guids[5].name, "minimax_h3_exp2_rows_f16_v1");
    std::strcpy(guids[6].name, "minimax_h3_exp2_rows_f16_v2");
    std::strcpy(guids[7].name, "minimax_h3_exp2_rows_f16_v4");
    std::strcpy(guids[8].name, kExp2Shift);
#endif
    return stock(device, &stock_count, guids + custom);
}

GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* params, HabanaKernelInstantiation* instance) {
    if (!params || !instance) return GLUE_FAILED;
    if (custom_guid(params->guid.name)) {
        if (params->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
        if (std::strcmp(params->guid.name, kExp2Rows) == 0)
            return exp2_rows(params, instance, &_binary_h3_exp2_rows_f16_gaudi2_o_start,
                             &_binary_h3_exp2_rows_f16_gaudi2_o_end);
        if (std::strcmp(params->guid.name, kExp2RowsMax) == 0)
            return exp2_rows(params, instance, &_binary_h3_exp2_rows_f16_gaudi2_max_o_start,
                             &_binary_h3_exp2_rows_f16_gaudi2_max_o_end, true);
        if (std::strcmp(params->guid.name, kExp2RowsShift) == 0) return exp2_rows_shift(params, instance);
        if (std::strcmp(params->guid.name, kExp2Cols) == 0) return exp2_cols(params, instance);
        if (std::strcmp(params->guid.name, kExp2ColsLin) == 0) return exp2_cols(params, instance, true);
#ifdef H3_EXPERIMENTAL_KERNELS
        if (std::strcmp(params->guid.name, "minimax_h3_exp2_rows_f16_v1") == 0)
            return exp2_rows(params, instance, &_binary_h3_exp2_rows_f16_gaudi2_v1_o_start,
                             &_binary_h3_exp2_rows_f16_gaudi2_v1_o_end);
        if (std::strcmp(params->guid.name, "minimax_h3_exp2_rows_f16_v2") == 0)
            return exp2_rows(params, instance, &_binary_h3_exp2_rows_f16_gaudi2_v2_o_start,
                             &_binary_h3_exp2_rows_f16_gaudi2_v2_o_end);
        if (std::strcmp(params->guid.name, kExp2Shift) == 0) return exp2_shift(params, instance);
        if (std::strcmp(params->guid.name, "minimax_h3_exp2_rows_f16_v4") == 0)
            return exp2_rows(params, instance, &_binary_h3_exp2_rows_f16_gaudi2_v4_o_start,
                             &_binary_h3_exp2_rows_f16_gaudi2_v4_o_end);
#endif
        return GLUE_NODE_NOT_FOUND;
    }
    auto stock = stock_symbol<decltype(&InstantiateTpcKernel)>("InstantiateTpcKernel");
    return stock ? stock(params, instance) : GLUE_NODE_NOT_FOUND;
}

GlueCodeReturn GetShapeInference(DeviceId device, ShapeInferenceParams* params, ShapeInferenceOutput* output) {
    if (!params || !output) return GLUE_FAILED;
    const auto* guid = params->pGuid ? params->pGuid : &params->guid;
    if (custom_guid(guid->name)) return GLUE_SUCCESS;
    auto stock = stock_symbol<decltype(&GetShapeInference)>("GetShapeInference");
    return stock ? stock(device, params, output) : GLUE_SUCCESS;
}

}  // extern "C"
