# Static CMake script-mode invariant check (run via: cmake -P tests/cmake/CheckRepoInvariants.cmake)
cmake_minimum_required(VERSION 3.24)

get_filename_component(AUREX_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(PRESETS_FILE "${AUREX_ROOT}/CMakePresets.json")
set(CMAKELISTS_FILE "${AUREX_ROOT}/CMakeLists.txt")

if(NOT EXISTS "${PRESETS_FILE}")
    message(FATAL_ERROR "Missing ${PRESETS_FILE}")
endif()
if(NOT EXISTS "${CMAKELISTS_FILE}")
    message(FATAL_ERROR "Missing ${CMAKELISTS_FILE}")
endif()

file(READ "${PRESETS_FILE}" PRESETS_JSON)
string(JSON PRESETS_VERSION ERROR_VARIABLE JSON_ERR GET "${PRESETS_JSON}" version)
if(JSON_ERR)
    message(FATAL_ERROR "CMakePresets.json is invalid JSON: ${JSON_ERR}")
endif()
if(PRESETS_VERSION LESS 6)
    message(FATAL_ERROR "CMakePresets.json version must be >= 6, got ${PRESETS_VERSION}")
endif()

set(REQUIRED_PRESETS win-jit win-aot-dg2 linux-aot-dg2)
foreach(SECTION IN ITEMS configurePresets buildPresets testPresets)
    string(JSON SECTION_LEN ERROR_VARIABLE SEC_ERR LENGTH "${PRESETS_JSON}" "${SECTION}")
    if(SEC_ERR)
        message(FATAL_ERROR "CMakePresets.json missing array ${SECTION}: ${SEC_ERR}")
    endif()
    set(FOUND_NAMES "")
    if(SECTION_LEN GREATER 0)
        math(EXPR LAST_IDX "${SECTION_LEN} - 1")
        foreach(IDX RANGE 0 ${LAST_IDX})
            string(JSON PNAME ERROR_VARIABLE NAME_ERR GET "${PRESETS_JSON}" "${SECTION}" ${IDX} name)
            if(NAME_ERR)
                message(FATAL_ERROR "CMakePresets.json ${SECTION}[${IDX}] missing name: ${NAME_ERR}")
            endif()
            list(APPEND FOUND_NAMES "${PNAME}")
        endforeach()
    endif()
    foreach(REQ IN LISTS REQUIRED_PRESETS)
        if(NOT REQ IN_LIST FOUND_NAMES)
            message(FATAL_ERROR "CMakePresets.json ${SECTION} missing required preset '${REQ}'")
        endif()
    endforeach()
endforeach()

file(READ "${CMAKELISTS_FILE}" CMAKELISTS_TEXT)
set(EXPECTED_GPU_TESTS
    aurex_mvp_tests
    aurex_v02_tests
    aurex_gemm_ext_tests
    norm_tensor_tests
    aurex_conv_pool_tests
    aurex_fp16_tests
    moe_quant_tests
    mlx_quant_tests
    mxfp4_tests
    tier3_eltwise_tests
)

foreach(TEST_NAME IN LISTS EXPECTED_GPU_TESTS)
    if(NOT CMAKELISTS_TEXT MATCHES "add_test\\([ \t\r\n]*NAME[ \t]+${TEST_NAME}[ \t]+COMMAND")
        message(FATAL_ERROR "CMakeLists.txt missing add_test registration for '${TEST_NAME}'")
    endif()
    if(NOT CMAKELISTS_TEXT MATCHES "set_tests_properties\\([ \t\r\n]*${TEST_NAME}[ \t]+PROPERTIES[^)]*LABELS[ \t]+\"gpu;aurex\"[^)]*RESOURCE_LOCK[ \t]+aila_gpu")
        message(FATAL_ERROR "CMakeLists.txt target '${TEST_NAME}' must preserve LABELS \"gpu;aurex\" and RESOURCE_LOCK aila_gpu")
    endif()
endforeach()

message(STATUS "Aurex static CMake invariants PASSED (CMakePresets.json + 10 GPU CTest targets).")
