cmake_minimum_required(VERSION 3.24)

if(WIN32)
    set(CMAKE_CXX_COMPILER "icx-cl" CACHE STRING "Intel oneAPI DPC++/C++ compiler")
    set(CMAKE_C_COMPILER "icx-cl" CACHE STRING "Intel oneAPI C compiler")
else()
    set(CMAKE_CXX_COMPILER "icpx" CACHE STRING "Intel oneAPI DPC++/C++ compiler")
    set(CMAKE_C_COMPILER "icx" CACHE STRING "Intel oneAPI C compiler")
endif()

if(NOT DEFINED CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "")
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
project(Aurex VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "Aurex requires the Intel oneAPI DPC++/C++ Compiler (IntelLLVM)")
endif()

option(AUREX_BUILD_TESTS "Build Aurex GPU verification tests" ${PROJECT_IS_TOP_LEVEL})
option(AUREX_ENABLE_COMPILER_CACHE "Enable sccache/ccache compiler launcher if available" OFF)
if(AUREX_ENABLE_COMPILER_CACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(AUREX_CCACHE_PROGRAM NAMES sccache ccache)
    if(AUREX_CCACHE_PROGRAM)
        message(STATUS "Aurex: enabling compiler cache via ${AUREX_CCACHE_PROGRAM}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${AUREX_CCACHE_PROGRAM}")
        set(CMAKE_C_COMPILER_LAUNCHER "${AUREX_CCACHE_PROGRAM}")
    endif()
endif()
option(AUREX_BUILD_BENCH "Build Aurex GPU benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(AUREX_BUILD_ONEDNN_BENCH "Build Aurex vs oneDNN head-to-head benchmark (if oneDNN is found)" ${PROJECT_IS_TOP_LEVEL})
option(AUREX_ENABLE_WARNINGS "Enable compiler warnings for Aurex targets" ON)
option(AUREX_ENABLE_INSTALL "Generate install and CMake package export rules for Aurex" ${PROJECT_IS_TOP_LEVEL})
option(AUREX_SYCL_AOT_DG2 "Compile Aurex SYCL/ESIMD kernels AOT for Intel Arc DG2 (A770)" OFF)
option(AUREX_SYCL_NO_RDC "Disable SYCL relocatable device code (-fno-sycl-rdc) for fast AOT compilation/linking" ON)
set(AUREX_SYCL_DEVICE_CODE_SPLIT "per_kernel" CACHE STRING
    "SYCL device code split mode (per_kernel, per_source, auto, off)")
set(AUREX_SYCL_MAX_PARALLEL_LINK_JOBS "16" CACHE STRING
    "Max parallel device-code link jobs passed to -fsycl-max-parallel-link-jobs (0 = compiler default)")

# --- Level Zero SDK discovery ---
set(AUREX_LEVEL_ZERO_ROOT "" CACHE PATH "Level Zero SDK root directory")
if(WIN32)
    file(GLOB AUREX_L0_CANDIDATES LIST_DIRECTORIES true
        "C:/Program Files/LevelZeroSDK/*")
    list(SORT AUREX_L0_CANDIDATES COMPARE NATURAL ORDER DESCENDING)
endif()

find_path(AUREX_L0_INCLUDE_DIR
    NAMES level_zero/ze_api.h
    HINTS
        "${AUREX_LEVEL_ZERO_ROOT}"
        "$ENV{LEVEL_ZERO_ROOT}"
        "$ENV{ZE_ROOT}"
        ${AUREX_L0_CANDIDATES}
    PATH_SUFFIXES include
)
find_library(AUREX_L0_LOADER_LIB
    NAMES ze_loader
    HINTS
        "${AUREX_LEVEL_ZERO_ROOT}"
        "$ENV{LEVEL_ZERO_ROOT}"
        "$ENV{ZE_ROOT}"
        ${AUREX_L0_CANDIDATES}
    PATH_SUFFIXES lib
)

if(NOT AUREX_L0_INCLUDE_DIR OR NOT AUREX_L0_LOADER_LIB)
    message(FATAL_ERROR
        "Level Zero SDK not found (need level_zero/ze_api.h and ze_loader). "
        "Set -DAUREX_LEVEL_ZERO_ROOT=<path>.")
endif()
message(STATUS "Aurex Level Zero include: ${AUREX_L0_INCLUDE_DIR}")
message(STATUS "Aurex Level Zero loader : ${AUREX_L0_LOADER_LIB}")

# --- Aurex Core Static Library ---
add_library(aurex STATIC
    src/runtime/context.cpp
    src/runtime/memory.cpp
    src/runtime/tier3_fusion.cpp
    src/runtime/graph_builder.cpp
    src/runtime/graph_compile.cpp
    src/runtime/graph_lower.cpp
    src/kernels/gemm_bf16.cpp
    src/kernels/gemm_bf16_grf256.cpp
    src/kernels/gemm_ext_bf16.cpp
    src/kernels/gemm_int8.cpp
    src/kernels/domain1_ops.cpp
    src/kernels/domain1_bf16_ops.cpp
    src/kernels/eltwise_ext_ops.cpp
    src/kernels/norm_tensor_ops.cpp
    src/kernels/norm_unit_offset_ops.cpp
    src/kernels/conv_pool_ops.cpp
    src/kernels/pool_resample_ops.cpp
    src/kernels/ops_fp16.cpp
    src/kernels/ops_fp16_gemm.cpp
    src/kernels/moe_quant_ops.cpp
    src/kernels/qsa_gdn_xmx_ops.cpp
    src/kernels/sdpa_bf16.cpp
    src/kernels/quant_int4_nf4.cpp
    src/kernels/quant_nf4_gemm.cpp
    src/kernels/quant_w4a8_gemm.cpp
    src/kernels/quant_mlx_affine.cpp
    src/kernels/quant_mlx_hc_moe.cpp
    src/kernels/quant_mxfp4.cpp
    src/kernels/hybrid_decode_ops.cpp
    src/kernels/hc_moe_decode_ops.cpp
    src/kernels/qsa_indexer_ops.cpp
    src/kernels/llm_ext_ops.cpp
)
add_library(Aurex::aurex ALIAS aurex)

target_include_directories(aurex
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_include_directories(aurex SYSTEM PUBLIC "${AUREX_L0_INCLUDE_DIR}")

# Official IGC ESIMD VC finalizer flags for Xe-HPG (DG2):
#   -SBIDBundle        : allow RAW/WAW dpasw macros to share SBIDs, preventing UGM SBID thrashing
#   -SWSBDepReduction  : global token dependency pruning (eliminates sync.allrd stalls)
#   -nopresched        : preserve hand-scheduled ESIMD latency-hiding order before RA
#   -twoSrcBundleBCR   : bank-conflict reduction across dual-source bundles
set(AUREX_SYCL_BACKEND_OPTS
    "-Xfinalizer -SBIDBundle -Xfinalizer -SWSBDepReduction -Xfinalizer -nopresched -Xfinalizer -twoSrcBundleBCR")

if(AUREX_SYCL_AOT_DG2)
    set(AUREX_SYCL_TARGET_OPTS -fsycl-targets=spir64_gen)
    # icx-cl's spir64_gen AOT pipeline does not forward per-kernel grf_size<256>
    # properties to ocloc, causing ESIMD dpasw GEMM kernels to fall back to 128 GRF
    # with 4-5 KB scratch spills. Auto-large-GRF restores 256 GRF for XMX GEMMs
    # while keeping 128 GRF (8 threads/EU) for bandwidth-bound streaming kernels.
    set(AUREX_SYCL_XS_ARG
        "SHELL:-Xs \"-device dg2 -options \\\"-ze-intel-enable-auto-large-GRF-mode ${AUREX_SYCL_BACKEND_OPTS}\\\"\"")
else()
    set(AUREX_SYCL_TARGET_OPTS)
    set(AUREX_SYCL_XS_ARG
        "SHELL:-Xs \"${AUREX_SYCL_BACKEND_OPTS}\"")
endif()

set(AUREX_SYCL_RDC_COMPILE_OPTS)
set(AUREX_SYCL_LINK_OPTS -fsycl)
if(AUREX_SYCL_NO_RDC AND AUREX_SYCL_AOT_DG2)
    # With -fno-sycl-rdc under DG2 AOT, ocloc runs per-TU during compilation (-c), producing
    # final device binaries inside each .obj. Passing -fsycl-targets=spir64_gen at link time
    # triggers a redundant empty-table device link failure on Windows icx-cl 2026.2;
    # plain -fsycl at link time links host + pre-compiled fat objects directly (~1-2 s).
    list(APPEND AUREX_SYCL_RDC_COMPILE_OPTS -fno-sycl-rdc "${AUREX_SYCL_XS_ARG}")
else()
    # Under JIT (AUREX_SYCL_AOT_DG2=OFF), sycl-post-link and clang-offload-wrapper run at link
    # time, and icx-cl ignores -Xs during -c (-Wunused-command-line-argument). Always forward
    # target/backend options on the link line unless per-TU AOT already ran ocloc at -c.
    list(APPEND AUREX_SYCL_LINK_OPTS ${AUREX_SYCL_TARGET_OPTS} "${AUREX_SYCL_XS_ARG}")
    if(AUREX_SYCL_MAX_PARALLEL_LINK_JOBS GREATER 0)
        list(APPEND AUREX_SYCL_LINK_OPTS
            "-fsycl-max-parallel-link-jobs=${AUREX_SYCL_MAX_PARALLEL_LINK_JOBS}")
    endif()
    list(APPEND AUREX_SYCL_LINK_OPTS "-fsycl-device-code-split=${AUREX_SYCL_DEVICE_CODE_SPLIT}")
endif()

set(AUREX_SYCL_SPLIT_OPT "-fsycl-device-code-split=${AUREX_SYCL_DEVICE_CODE_SPLIT}")

target_compile_features(aurex PRIVATE cxx_std_20 INTERFACE cxx_std_17)
set_target_properties(aurex PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(AUREX_WARNING_OPTS)
if(AUREX_ENABLE_WARNINGS)
    if(MSVC)
        list(APPEND AUREX_WARNING_OPTS /W3 -Wno-unused-command-line-argument -Wno-unknown-pragmas -Wno-unneeded-internal-declaration)
    else()
        list(APPEND AUREX_WARNING_OPTS -Wall -Wextra -Wno-unused-command-line-argument -Wno-unknown-pragmas)
    endif()
endif()

if(MSVC)
    target_compile_options(aurex PUBLIC
        -fsycl
        /EHsc
    )
    target_compile_options(aurex PRIVATE
        -O2
        /fp:precise
        ${AUREX_SYCL_TARGET_OPTS}
        ${AUREX_SYCL_RDC_COMPILE_OPTS}
        ${AUREX_SYCL_SPLIT_OPT}
        ${AUREX_WARNING_OPTS}
    )
    target_link_options(aurex PUBLIC
        ${AUREX_SYCL_LINK_OPTS}
    )
else()
    target_compile_options(aurex PUBLIC
        -fsycl
    )
    target_compile_options(aurex PRIVATE
        -O2
        -fno-fast-math
        ${AUREX_SYCL_TARGET_OPTS}
        ${AUREX_SYCL_RDC_COMPILE_OPTS}
        ${AUREX_SYCL_SPLIT_OPT}
        ${AUREX_WARNING_OPTS}
    )
    target_link_options(aurex PUBLIC
        ${AUREX_SYCL_LINK_OPTS}
    )
endif()

target_link_libraries(aurex PUBLIC "${AUREX_L0_LOADER_LIB}")

if(AUREX_BUILD_TESTS)
    enable_testing()
    add_library(aurex_test_common INTERFACE)
    target_compile_features(aurex_test_common INTERFACE cxx_std_20)
    if(MSVC)
        target_compile_options(aurex_test_common INTERFACE /fp:precise ${AUREX_WARNING_OPTS})
    else()
        target_compile_options(aurex_test_common INTERFACE -fno-fast-math ${AUREX_WARNING_OPTS})
    endif()
    add_executable(test_aurex_mvp tests/test_aurex_mvp.cpp)
    target_link_libraries(test_aurex_mvp PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME aurex_mvp_tests COMMAND test_aurex_mvp)

    add_executable(test_aurex_v02 tests/test_aurex_v02.cpp)
    target_link_libraries(test_aurex_v02 PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME aurex_v02_tests COMMAND test_aurex_v02)

    add_executable(test_gemm_ext tests/test_gemm_ext.cpp)
    target_link_libraries(test_gemm_ext PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME aurex_gemm_ext_tests COMMAND test_gemm_ext)

    add_executable(test_norm_tensor tests/test_norm_tensor.cpp)
    target_link_libraries(test_norm_tensor PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME norm_tensor_tests COMMAND test_norm_tensor)

    add_executable(test_conv_pool tests/test_conv_pool.cpp)
    target_link_libraries(test_conv_pool PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME aurex_conv_pool_tests COMMAND test_conv_pool)

    add_executable(test_fp16 tests/test_fp16.cpp)
    target_link_libraries(test_fp16 PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME aurex_fp16_tests COMMAND test_fp16)

    add_executable(test_moe_quant tests/test_moe_quant.cpp)
    target_link_libraries(test_moe_quant PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME moe_quant_tests COMMAND test_moe_quant)

    add_executable(test_mlx_quant tests/test_mlx_quant.cpp)
    target_link_libraries(test_mlx_quant PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME mlx_quant_tests COMMAND test_mlx_quant)

    add_executable(test_mxfp4 tests/test_mxfp4.cpp)
    target_link_libraries(test_mxfp4 PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME mxfp4_tests COMMAND test_mxfp4)

    add_executable(test_tier3_eltwise tests/test_tier3_eltwise.cpp)
    target_link_libraries(test_tier3_eltwise PRIVATE Aurex::aurex aurex_test_common)
    add_test(NAME tier3_eltwise_tests COMMAND test_tier3_eltwise)

    set_tests_properties(aurex_mvp_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(aurex_v02_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(aurex_gemm_ext_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(norm_tensor_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(aurex_conv_pool_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(aurex_fp16_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(moe_quant_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(mlx_quant_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(mxfp4_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
    set_tests_properties(tier3_eltwise_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)
endif()

if(AUREX_BUILD_BENCH)
    add_executable(bench_aurex_mvp bench/bench_aurex_mvp.cpp)
    target_link_libraries(bench_aurex_mvp PRIVATE Aurex::aurex)

    add_executable(bench_aurex_v02 bench/bench_aurex_v02.cpp)
    target_link_libraries(bench_aurex_v02 PRIVATE Aurex::aurex)

    if(AUREX_BUILD_ONEDNN_BENCH)
        find_path(AUREX_DNNL_INCLUDE_DIR
            NAMES dnnl.hpp
            HINTS
                "$ENV{DNNLROOT}"
                "C:/Program Files (x86)/Intel/oneAPI/2026.2"
                "C:/Program Files (x86)/Intel/oneAPI/dnnl/latest"
            PATH_SUFFIXES include
        )
        find_library(AUREX_DNNL_LIB
            NAMES dnnl
            HINTS
                "$ENV{DNNLROOT}"
                "C:/Program Files (x86)/Intel/oneAPI/2026.2"
                "C:/Program Files (x86)/Intel/oneAPI/dnnl/latest"
            PATH_SUFFIXES lib
        )
        if(AUREX_DNNL_INCLUDE_DIR AND AUREX_DNNL_LIB)
            message(STATUS "Aurex oneDNN bench enabled: ${AUREX_DNNL_LIB}")
            add_executable(bench_vs_onednn bench/bench_vs_onednn.cpp)
            target_include_directories(bench_vs_onednn SYSTEM PRIVATE "${AUREX_DNNL_INCLUDE_DIR}")
            target_link_libraries(bench_vs_onednn PRIVATE Aurex::aurex "${AUREX_DNNL_LIB}")

            add_executable(bench_gemm_ext_vs_onednn bench/bench_gemm_ext_vs_onednn.cpp)
            target_include_directories(bench_gemm_ext_vs_onednn SYSTEM PRIVATE "${AUREX_DNNL_INCLUDE_DIR}")
            target_link_libraries(bench_gemm_ext_vs_onednn PRIVATE Aurex::aurex "${AUREX_DNNL_LIB}")

            add_executable(bench_norm_tensor_vs_onednn bench/bench_norm_tensor_vs_onednn.cpp)
            target_include_directories(bench_norm_tensor_vs_onednn SYSTEM PRIVATE "${AUREX_DNNL_INCLUDE_DIR}")
            target_link_libraries(bench_norm_tensor_vs_onednn PRIVATE Aurex::aurex "${AUREX_DNNL_LIB}")

            add_executable(bench_conv_pool_vs_onednn bench/bench_conv_pool_vs_onednn.cpp)
            target_include_directories(bench_conv_pool_vs_onednn SYSTEM PRIVATE "${AUREX_DNNL_INCLUDE_DIR}")
            target_link_libraries(bench_conv_pool_vs_onednn PRIVATE Aurex::aurex "${AUREX_DNNL_LIB}")

            add_executable(bench_fp16_vs_onednn bench/bench_fp16_vs_onednn.cpp)
            target_include_directories(bench_fp16_vs_onednn SYSTEM PRIVATE "${AUREX_DNNL_INCLUDE_DIR}")
            target_link_libraries(bench_fp16_vs_onednn PRIVATE Aurex::aurex "${AUREX_DNNL_LIB}")

            add_executable(bench_moe_quant_vs_onednn bench/bench_moe_quant_vs_onednn.cpp)
            target_include_directories(bench_moe_quant_vs_onednn SYSTEM PRIVATE "${AUREX_DNNL_INCLUDE_DIR}")
            target_link_libraries(bench_moe_quant_vs_onednn PRIVATE Aurex::aurex "${AUREX_DNNL_LIB}")

            add_executable(bench_eltwise_vs_onednn bench/bench_eltwise_vs_onednn.cpp)
            target_include_directories(bench_eltwise_vs_onednn PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
            target_include_directories(bench_eltwise_vs_onednn SYSTEM PRIVATE "${AUREX_DNNL_INCLUDE_DIR}")
            target_link_libraries(bench_eltwise_vs_onednn PRIVATE Aurex::aurex "${AUREX_DNNL_LIB}")
        else()
            message(STATUS "oneDNN not found; skipping bench_vs_onednn")
        endif()
    endif()
endif()

if(AUREX_ENABLE_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS aurex
        EXPORT AurexTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(DIRECTORY include/aurex
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(EXPORT AurexTargets
        FILE AurexTargets.cmake
        NAMESPACE Aurex::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Aurex
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AurexConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/AurexConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Aurex
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/AurexConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/AurexConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/AurexConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Aurex
    )
endif()
