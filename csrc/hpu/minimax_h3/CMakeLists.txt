# SPDX-License-Identifier: Apache-2.0
# MiniMax-H3's TPC kernel library (libminimax_h3_tpc_kernels.so), chaining to the stock libtpc_kernels.so; built by
# devtools/hpu/minimax_h3_aot.sh --kernels. H3's recipes are compiled and served with it as GC_KERNEL_PATH.
cmake_minimum_required(VERSION 3.18)
project(minimax_h3_tpc_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_program(TPC_COMPILER tpc-clang REQUIRED)
find_program(ELF_OBJCOPY objcopy REQUIRED)
set(TPC_INCLUDE_DIR "/usr/lib/habanatools/include" CACHE PATH "TPC compiler include directory")
set(HABANA_INCLUDE_DIR "/usr/include/habanalabs" CACHE PATH "Gaudi host API include directory")

set(TPC_EMBEDDED_OBJECTS)
foreach(KERNEL h3_exp2_rows_f16_gaudi2)
    set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
    set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
    add_custom_command(
        OUTPUT "${TPC_OBJECT}"
        COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I"${TPC_INCLUDE_DIR}"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c" -c -o "${TPC_OBJECT}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c"
        VERBATIM)
    add_custom_command(
        OUTPUT "${TPC_EMBEDDED_OBJECT}"
        COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "${KERNEL}.o" "${KERNEL}_embedded.o"
        DEPENDS "${TPC_OBJECT}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        VERBATIM)
    set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")
endforeach()

# The transposed-tile kernel (flash attention's key blocks): lanes are queries.
set(KERNEL h3_exp2_cols_f16_gaudi2)
set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
add_custom_command(
    OUTPUT "${TPC_OBJECT}"
    COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I"${TPC_INCLUDE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c" -c -o "${TPC_OBJECT}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c"
    VERBATIM)
add_custom_command(
    OUTPUT "${TPC_EMBEDDED_OBJECT}"
    COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "${KERNEL}.o" "${KERNEL}_embedded.o"
    DEPENDS "${TPC_OBJECT}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    VERBATIM)
set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")

# The same with 2^x linear in the mantissa (one multiply-add and a conversion a vector).
set(KERNEL h3_exp2_cols_lin_f16_gaudi2)
set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
add_custom_command(
    OUTPUT "${TPC_OBJECT}"
    COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I"${TPC_INCLUDE_DIR}" -DH3_COLS_LINEAR
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_exp2_cols_f16_gaudi2.c" -c -o "${TPC_OBJECT}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_exp2_cols_f16_gaudi2.c"
    VERBATIM)
add_custom_command(
    OUTPUT "${TPC_EMBEDDED_OBJECT}"
    COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "${KERNEL}.o" "${KERNEL}_embedded.o"
    DEPENDS "${TPC_OBJECT}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    VERBATIM)
set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")

# One-pass row kernel against a given per-row shift (the previous forward's maxima); H3_ROWSHIFT_GROUP tiles
# are loaded ahead.
set(H3_ROWSHIFT_GROUP 4 CACHE STRING "Tiles the one-pass shift kernel loads ahead")
set(KERNEL h3_exp2_rows_shift_f16_gaudi2)
set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
add_custom_command(
    OUTPUT "${TPC_OBJECT}"
    COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I"${TPC_INCLUDE_DIR}" -DGROUP=${H3_ROWSHIFT_GROUP}
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c" -c -o "${TPC_OBJECT}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c"
    VERBATIM)
add_custom_command(
    OUTPUT "${TPC_EMBEDDED_OBJECT}"
    COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "${KERNEL}.o" "${KERNEL}_embedded.o"
    DEPENDS "${TPC_OBJECT}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    VERBATIM)
set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")
# The row kernel with its row maxima (tiled attention): same source, H3_WITH_MAX.
set(KERNEL h3_exp2_rows_f16_gaudi2_max)
set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
add_custom_command(
    OUTPUT "${TPC_OBJECT}"
    COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I"${TPC_INCLUDE_DIR}" -DH3_WITH_MAX
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_exp2_rows_f16_gaudi2.c" -c -o "${TPC_OBJECT}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_exp2_rows_f16_gaudi2.c"
    VERBATIM)
add_custom_command(
    OUTPUT "${TPC_EMBEDDED_OBJECT}"
    COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "${KERNEL}.o" "${KERNEL}_embedded.o"
    DEPENDS "${TPC_OBJECT}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    VERBATIM)
set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")

# Timing-only variants of the attention kernel (kernels/h3_exp2_rows_f16_gaudi2.c, H3_VARIANT): GUIDs
# minimax_h3_exp2_rows_f16_v<N>. Never in a served library: the recipes' library identity would change.
option(H3_EXPERIMENTAL_KERNELS "Build the experimental exp2 kernel variants" OFF)
set(H3_VARIANTS 1 2 4)
if(H3_EXPERIMENTAL_KERNELS)
    foreach(VARIANT ${H3_VARIANTS})
        set(KERNEL h3_exp2_rows_f16_gaudi2_v${VARIANT})
        set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
        set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
        add_custom_command(
            OUTPUT "${TPC_OBJECT}"
            COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I"${TPC_INCLUDE_DIR}" -DH3_VARIANT=${VARIANT}
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_exp2_rows_f16_gaudi2.c" -c -o "${TPC_OBJECT}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_exp2_rows_f16_gaudi2.c"
            VERBATIM)
        add_custom_command(
            OUTPUT "${TPC_EMBEDDED_OBJECT}"
            COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "${KERNEL}.o" "${KERNEL}_embedded.o"
            DEPENDS "${TPC_OBJECT}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
            VERBATIM)
        set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")
    endforeach()
    # The known-shift, key-sliceable softmax kernel (H3_SHIFT_NO_MAX: timing without the group maximum).
    option(H3_SHIFT_NO_MAX "Experimental shift kernel without its group maximum" OFF)
    set(SHIFT_DEFINES)
    option(H3_SHIFT_COPY "Experimental shift kernel as a plain convert (graph-structure floor)" OFF)
    if(H3_SHIFT_NO_MAX)
        list(APPEND SHIFT_DEFINES -DH3_SHIFT_NO_MAX)
    endif()
    if(H3_SHIFT_COPY)
        list(APPEND SHIFT_DEFINES -DH3_SHIFT_NO_MAX -DH3_SHIFT_COPY)
    endif()
    set(KERNEL h3_exp2_shift_f16_gaudi2)
    set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
    set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
    add_custom_command(
        OUTPUT "${TPC_OBJECT}"
        COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I"${TPC_INCLUDE_DIR}" ${SHIFT_DEFINES}
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c" -c -o "${TPC_OBJECT}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c"
        VERBATIM)
    add_custom_command(
        OUTPUT "${TPC_EMBEDDED_OBJECT}"
        COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "${KERNEL}.o" "${KERNEL}_embedded.o"
        DEPENDS "${TPC_OBJECT}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        VERBATIM)
    set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")
endif()

add_library(minimax_h3_tpc_kernels SHARED host/entry_points.cpp ${TPC_EMBEDDED_OBJECTS})
if(H3_EXPERIMENTAL_KERNELS)
    target_compile_definitions(minimax_h3_tpc_kernels PRIVATE H3_EXPERIMENTAL_KERNELS=1)
endif()
target_include_directories(minimax_h3_tpc_kernels PRIVATE "${TPC_INCLUDE_DIR}" "${HABANA_INCLUDE_DIR}")
target_compile_options(minimax_h3_tpc_kernels PRIVATE -Wall -Wextra -Werror -fno-strict-aliasing)
target_link_options(minimax_h3_tpc_kernels PRIVATE -Wl,-z,noexecstack)
target_link_libraries(minimax_h3_tpc_kernels PRIVATE dl)

# The LD_PRELOAD shim that lets a launch bind attention_flash's rings in SRAM (csrc/hpu/sram_launch).
add_library(sram_launch_shim SHARED "${CMAKE_CURRENT_SOURCE_DIR}/../sram_launch/sram_launch_shim.cpp")
target_compile_options(sram_launch_shim PRIVATE -Wall -Wextra -Werror)
