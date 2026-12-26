# SPDX-License-Identifier: Apache-2.0
# Probe: can a TPC kernel spin on host-mapped memory until the host writes it? A kernel library of its own,
# loaded with GC_KERNEL_PATH=<build>/libdsv41_host_poll_probe.so; it forwards every other GUID to the stock library.
cmake_minimum_required(VERSION 3.18)
project(dsv41_host_poll_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_program(TPC_COMPILER tpc-clang REQUIRED)
find_program(ELF_OBJCOPY objcopy REQUIRED)
set(TPC_INCLUDE_DIR "/usr/lib/habanatools/include" CACHE PATH "TPC headers")
set(NAME deepseek_v41_host_poll_i32_gaudi2)
add_custom_command(OUTPUT "${NAME}.o"
    COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 -I${TPC_INCLUDE_DIR}
        "${CMAKE_CURRENT_SOURCE_DIR}/${NAME}.c" -c -o "${NAME}.o"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${NAME}.c" VERBATIM)
add_custom_command(OUTPUT "${NAME}_embedded.o"
    COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64 "./${NAME}.o" "${NAME}_embedded.o"
    DEPENDS "${NAME}.o" VERBATIM)
set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/${NAME}_embedded.o" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(dsv41_host_poll_probe SHARED entry_points.cpp "${CMAKE_CURRENT_BINARY_DIR}/${NAME}_embedded.o")
target_include_directories(dsv41_host_poll_probe PRIVATE "${TPC_INCLUDE_DIR}")
target_link_options(dsv41_host_poll_probe PRIVATE -Wl,-z,noexecstack -Wl,--no-undefined)
target_link_libraries(dsv41_host_poll_probe PRIVATE ${CMAKE_DL_LIBS})
