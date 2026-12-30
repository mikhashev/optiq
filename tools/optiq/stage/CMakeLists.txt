# SPDX-FileCopyrightText: 2026 Ivan K
# SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
# See the repository LICENSING.md for mathematical and third-party material.

# the OptiQ engine (CUDA, cuBLAS) and the per-layer driver; built only with GGML_CUDA
if (GGML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # the engine is one library of several translation units (engine/common.cuh says which file holds what)
    add_library(optiq-engine STATIC
        engine/run.cu engine/group.cu engine/memory.cu
        engine/descent.cu engine/grid.cu engine/tail.cu engine/objective.cu engine/pull.cu engine/taps.cu engine/factor.cu engine/curvature.cu engine/router.cu engine/util.cu
        format/optiq-iqtables.cpp)
    set_target_properties(optiq-engine PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" POSITION_INDEPENDENT_CODE ON)
    target_include_directories(optiq-engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_include_directories(optiq-engine PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)      # ggml-common.h: the grids of the I-quants
    target_compile_features(optiq-engine PRIVATE cxx_std_17)
    # every host thread has its own default stream: workers driving one device overlap
    target_compile_options(optiq-engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:--resource-usage> "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:--default-stream per-thread>")
    # the kernel templates of grid.cu, factor.cu and objective.cu are instantiated in their own files and launched from others (run.cu);
    # CUDA 13 makes the host stubs of __global__ templates static by default, so their launches would not link: keep the linkage of CUDA 12
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        target_compile_options(optiq-engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-static-global-template-stub=false>)
    endif()
    target_link_libraries(optiq-engine PUBLIC CUDA::cudart CUDA::cublas)
    target_link_libraries(optiq-engine PRIVATE ${CMAKE_DL_LIBS})                     # dlopen of NVML for the failure report

    # the stage driver (the code behind optiq_run_stage_buffered), one file per topic; driver/stage.cpp also holds the tool's main
    set(OPTIQ_DRIVER_SOURCES
        driver/config.cpp driver/weights.cpp driver/dumps.cpp driver/prefetch.cpp driver/drift.cpp driver/quantize.cpp
        driver/slice.cpp driver/router.cpp driver/plain.cpp driver/group.cpp driver/gdp.cpp driver/stage.cpp)

    set(TARGET optiq-stage)
    add_executable(${TARGET} ${OPTIQ_DRIVER_SOURCES} ../arch/registry.cpp)
    target_link_libraries(${TARGET} PRIVATE optiq-licenses optiq-engine llama-common ggml ggml-base ${CMAKE_THREAD_LIBS_INIT})
    target_compile_features(${TARGET} PRIVATE cxx_std_17)

    add_executable(optiq-engine-test EXCLUDE_FROM_ALL ../tests/engine-streaming-test.cpp)
    target_link_libraries(optiq-engine-test PRIVATE optiq-engine ggml ggml-base CUDA::cudart)
    target_compile_features(optiq-engine-test PRIVATE cxx_std_17)

    add_executable(optiq-engine-tap-test EXCLUDE_FROM_ALL ../tests/engine-tap-test.cpp)
    target_link_libraries(optiq-engine-tap-test PRIVATE optiq-engine ggml ggml-base CUDA::cudart)
    target_compile_features(optiq-engine-tap-test PRIVATE cxx_std_17)

    add_executable(optiq-engine-factor-test EXCLUDE_FROM_ALL ../tests/engine-factor-test.cpp)
    target_link_libraries(optiq-engine-factor-test PRIVATE optiq-engine ggml ggml-base CUDA::cudart)
    target_compile_features(optiq-engine-factor-test PRIVATE cxx_std_17)

    add_executable(optiq-capture-test EXCLUDE_FROM_ALL ../tests/capture-test.cpp)
    target_link_libraries(optiq-capture-test PRIVATE CUDA::cudart Threads::Threads)
    target_compile_features(optiq-capture-test PRIVATE cxx_std_17)

    set(TARGET optiq-layer)
    set(OPTIQ_LAYER_SOURCES
        ../layer/main.cpp ../layer/sweep.cpp ../layer/options.cpp ../layer/samples.cpp ../layer/capture.cpp ../layer/dump.cpp
        ../layer/observer.cpp ../layer/residency.cpp)
    add_executable(${TARGET} ${OPTIQ_LAYER_SOURCES} ${OPTIQ_DRIVER_SOURCES} ../arch/registry.cpp)
    target_compile_definitions(${TARGET} PRIVATE OPTIQ_STAGE_NO_MAIN)
    target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${TARGET} PRIVATE optiq-licenses optiq-engine llama-common llama ggml ggml-base ${CMAKE_THREAD_LIBS_INIT})
    target_compile_features(${TARGET} PRIVATE cxx_std_17)
endif()

# host check of the block layouts of optiq-fmt.h against ggml
add_executable(optiq-fmt-test format/optiq-fmt-test.cpp format/optiq-iqtables.cpp)
target_include_directories(optiq-fmt-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/ggml/src)
target_link_libraries(optiq-fmt-test PRIVATE ggml ggml-base)
target_compile_features(optiq-fmt-test PRIVATE cxx_std_17)

add_executable(optiq-storage-test EXCLUDE_FROM_ALL ../tests/storage-test.cpp)
target_compile_features(optiq-storage-test PRIVATE cxx_std_17)
target_link_libraries(optiq-storage-test PRIVATE Threads::Threads)

add_executable(optiq-copy-test EXCLUDE_FROM_ALL ../tests/copy-test.cpp)
target_compile_features(optiq-copy-test PRIVATE cxx_std_17)
target_link_libraries(optiq-copy-test PRIVATE Threads::Threads)

add_executable(optiq-reference-test EXCLUDE_FROM_ALL ../tests/reference-test.cpp)
target_compile_features(optiq-reference-test PRIVATE cxx_std_17)
target_link_libraries(optiq-reference-test PRIVATE Threads::Threads)

add_executable(optiq-drift-test EXCLUDE_FROM_ALL ../tests/drift-test.cpp)
target_compile_features(optiq-drift-test PRIVATE cxx_std_17)

add_executable(optiq-conv-fold-test EXCLUDE_FROM_ALL ../tests/conv-fold-test.cpp)
target_compile_features(optiq-conv-fold-test PRIVATE cxx_std_17)
target_include_directories(optiq-conv-fold-test PRIVATE ${CMAKE_SOURCE_DIR}/ggml/include)
target_link_libraries(optiq-conv-fold-test PRIVATE ggml ggml-base ggml-cpu)

add_executable(optiq-hc-graph-test EXCLUDE_FROM_ALL ../tests/hc-graph-test.cpp)
target_include_directories(optiq-hc-graph-test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
target_compile_features(optiq-hc-graph-test PRIVATE cxx_std_17)
target_link_libraries(optiq-hc-graph-test PRIVATE ggml ggml-base ggml-cpu)

add_executable(optiq-gdp-gamma-test EXCLUDE_FROM_ALL ../tests/gdp-gamma-test.cpp)
target_include_directories(optiq-gdp-gamma-test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/ggml/include)
target_compile_features(optiq-gdp-gamma-test PRIVATE cxx_std_17)
target_link_libraries(optiq-gdp-gamma-test PRIVATE ggml ggml-base ggml-cpu)

add_executable(optiq-env-test EXCLUDE_FROM_ALL ../tests/env-test.cpp)
target_compile_features(optiq-env-test PRIVATE cxx_std_17)

add_executable(optiq-tap-stack-test EXCLUDE_FROM_ALL ../tests/tap-stack-test.cpp)
target_compile_features(optiq-tap-stack-test PRIVATE cxx_std_17)

add_executable(optiq-capture-layout-test EXCLUDE_FROM_ALL ../tests/capture-layout-test.cpp)
target_link_libraries(optiq-capture-layout-test PRIVATE ggml-base)
target_compile_features(optiq-capture-layout-test PRIVATE cxx_std_17)

if (GGML_CUDA)
    add_executable(optiq-matrix-bank-test EXCLUDE_FROM_ALL ../tests/matrix-bank-test.cpp ${OPTIQ_DRIVER_SOURCES} ../arch/registry.cpp)
    target_compile_definitions(optiq-matrix-bank-test PRIVATE OPTIQ_STAGE_NO_MAIN)
    target_include_directories(optiq-matrix-bank-test PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_compile_features(optiq-matrix-bank-test PRIVATE cxx_std_17)
    target_link_libraries(optiq-matrix-bank-test PRIVATE optiq-engine llama-common ggml ggml-base Threads::Threads)

    add_executable(optiq-router-test EXCLUDE_FROM_ALL ../tests/router-test.cpp ${OPTIQ_DRIVER_SOURCES} ../arch/registry.cpp)
    target_compile_definitions(optiq-router-test PRIVATE OPTIQ_STAGE_NO_MAIN)
    target_include_directories(optiq-router-test PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_compile_features(optiq-router-test PRIVATE cxx_std_17)
    target_link_libraries(optiq-router-test PRIVATE optiq-engine llama-common ggml ggml-base Threads::Threads)
endif()

set(OPTIQ_TEST_TARGETS optiq-reference-test optiq-drift-test optiq-conv-fold-test optiq-capture-layout-test
    optiq-storage-test optiq-copy-test optiq-fmt-test optiq-hc-graph-test optiq-gdp-gamma-test optiq-tap-stack-test optiq-env-test)
if (GGML_CUDA)
    list(APPEND OPTIQ_TEST_TARGETS optiq-engine-test optiq-engine-tap-test optiq-engine-factor-test optiq-capture-test optiq-matrix-bank-test optiq-router-test)
endif()
add_custom_target(optiq-tests DEPENDS ${OPTIQ_TEST_TARGETS})

if (LLAMA_OPTIQ_TESTS)
    foreach(name reference drift conv-fold capture-layout storage copy fmt hc-graph gdp-gamma tap-stack env)
        add_test(NAME optiq-${name} COMMAND optiq-${name}-test)
    endforeach()
    add_test(NAME optiq-storage-ram-only COMMAND optiq-storage-test ram-only)   # a looped sweep never spills to a scratch file
    if (GGML_CUDA)
        add_test(NAME optiq-engine COMMAND optiq-engine-test)
        add_test(NAME optiq-engine-tap COMMAND optiq-engine-tap-test)
        add_test(NAME optiq-engine-factor COMMAND optiq-engine-factor-test)
        add_test(NAME optiq-capture COMMAND optiq-capture-test)
        add_test(NAME optiq-matrix-bank COMMAND optiq-matrix-bank-test)
        add_test(NAME optiq-router COMMAND optiq-router-test)
    endif()
endif()
