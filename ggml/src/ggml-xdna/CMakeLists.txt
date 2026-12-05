ggml_add_backend_library(ggml-xdna
    ggml-xdna.cpp
    ggml-xdna-ffn-dispatch.cpp
    ggml-xdna-sha256.c
    ggml-xdna-sha256.h
    ggml-xdna-rotate-bits.h
    ../../include/ggml-xdna.h
)

target_compile_features(
    ggml-xdna
    PRIVATE
    cxx_std_17
)


if(DEFINED ENV{XRT_ROOT} AND NOT "$ENV{XRT_ROOT}" STREQUAL "")
    set(_XRT_DEFAULT "$ENV{XRT_ROOT}")
else()
    set(_XRT_DEFAULT "C:/Xilinx/XRT")
endif()

set(
    XRT_ROOT
    "${_XRT_DEFAULT}"
    CACHE PATH
    "XRT Windows SDK installation root"
)

unset(_XRT_DEFAULT)

set(XRT_INCLUDE_DIR "${XRT_ROOT}/include")
set(XRT_COREUTIL_LIB "${XRT_ROOT}/lib/xrt_coreutil.lib")

if(NOT EXISTS "${XRT_INCLUDE_DIR}/xrt/xrt_device.h")
    message(FATAL_ERROR
        "XRT device header not found: ${XRT_INCLUDE_DIR}/xrt/xrt_device.h\n"
        "Install the XRT Windows SDK or configure -DXRT_ROOT=<path>."
    )
endif()

if(NOT EXISTS "${XRT_COREUTIL_LIB}")
    message(FATAL_ERROR
        "XRT core utility library not found: ${XRT_COREUTIL_LIB}\n"
        "Install the XRT Windows SDK or configure -DXRT_ROOT=<path>."
    )
endif()

target_include_directories(
    ggml-xdna
    PRIVATE
    "${XRT_INCLUDE_DIR}"
)

target_link_libraries(
    ggml-xdna
    PRIVATE
    "${XRT_COREUTIL_LIB}"
)


if(MSVC)
    target_compile_options(
        ggml-xdna
        PRIVATE
        /Zc:__cplusplus
        /EHsc
    )
endif()

message(STATUS "XDNA XRT_ROOT: ${XRT_ROOT}")
message(STATUS "XDNA XRT include: ${XRT_INCLUDE_DIR}")

add_executable(xdna-gate-up-variant-selftest
    ggml-xdna-gate-up-variant-selftest.cpp
    ggml-xdna-sha256.c)
target_compile_features(xdna-gate-up-variant-selftest PRIVATE cxx_std_17)
target_include_directories(xdna-gate-up-variant-selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(xdna-gate-up-variant-selftest PRIVATE "${XRT_INCLUDE_DIR}")
target_link_libraries(xdna-gate-up-variant-selftest PRIVATE "${XRT_COREUTIL_LIB}")
message(STATUS "XDNA XRT library: ${XRT_COREUTIL_LIB}")

find_package(Threads REQUIRED)
foreach(_budget_target xdna-submission-budget-selftest xdna-submission-budget-ordinary-selftest)
    add_executable(${_budget_target}
        ggml-xdna-submission-budget-selftest.cpp
        ggml-xdna-submission-budget-selftest-peer.cpp)
    target_compile_features(${_budget_target} PRIVATE cxx_std_17)
    target_link_libraries(${_budget_target} PRIVATE Threads::Threads)
endforeach()
target_compile_definitions(xdna-submission-budget-selftest PRIVATE GGML_XDNA_TASK352_ONE_SHOT)
foreach(_budget_case sequential throwing concurrent)
    add_test(NAME xdna-submission-budget-${_budget_case}
        COMMAND xdna-submission-budget-selftest ${_budget_case})
endforeach()
add_test(NAME xdna-submission-budget-ordinary
    COMMAND xdna-submission-budget-ordinary-selftest ordinary)

add_executable(xdna-ffn-dispatch-selftest
    ggml-xdna-ffn-dispatch-selftest.cpp
    ggml-xdna-ffn-dispatch.cpp
    ggml-xdna-sha256.c)
target_compile_features(xdna-ffn-dispatch-selftest PRIVATE cxx_std_17)
target_include_directories(xdna-ffn-dispatch-selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(xdna-ffn-dispatch-selftest PRIVATE ggml-base)
target_link_libraries(xdna-ffn-dispatch-selftest PRIVATE Threads::Threads)
target_compile_definitions(xdna-ffn-dispatch-selftest PRIVATE GGML_XDNA_FFN_TEST_ALLOC_FAILURE)
add_executable(task406-pack-bench
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../experiments/xdna-unified-kernels-406/task406_pack_bench.cpp"
    ggml-xdna-sha256.c)
target_compile_features(task406-pack-bench PRIVATE cxx_std_17)
target_include_directories(task406-pack-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../include)
target_link_libraries(task406-pack-bench PRIVATE ggml-base)
add_executable(xdna-ffn-timing-selftest ggml-xdna-ffn-timing-selftest.cpp)
target_compile_features(xdna-ffn-timing-selftest PRIVATE cxx_std_17)
target_include_directories(xdna-ffn-timing-selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME xdna-ffn-timing-selftest COMMAND xdna-ffn-timing-selftest)
