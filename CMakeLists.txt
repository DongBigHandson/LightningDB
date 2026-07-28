cmake_minimum_required(VERSION 3.20)

project(LightningDB LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# Language standards
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Blackwell (RTX 5060 Ti) = SM 12.0
set(CMAKE_CUDA_ARCHITECTURES 120)

# ---------------------------------------------------------------------------
# Host compiler optimization flags
# ---------------------------------------------------------------------------
if(MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /EHsc")
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
    # Use UTF-8 source/execution charset to avoid Chinese-comment warnings.
    # CXX: pass /utf-8 directly to MSVC.
    # CUDA: pass via -Xcompiler so MSVC host compiler also treats source as UTF-8.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
    add_compile_options(-O3)
endif()

# CUDA 13.0's host_config.h only recognizes MSVC 2019/2022. Visual Studio 2026
# (MSVC v14.51) is newer, so nvcc refuses it by default. The flag below lets
# nvcc proceed with the unsupported host compiler; runtime behavior is fine for
# this project because we only use standard C++17 + CUDA runtime APIs.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler>)

# ---------------------------------------------------------------------------
# Output directories (unify exe/lib output so we know where to find them)
# ---------------------------------------------------------------------------
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# ---------------------------------------------------------------------------
# Third-party: Google Test + Google Benchmark (FetchContent)
# ---------------------------------------------------------------------------
include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)
# On Windows / MSVC we need to force shared CRT to match gtest.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.8.3
)
# Benchmark only needs the library itself, skip its own tests.
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googlebenchmark)

# ---------------------------------------------------------------------------
# GPU support option (M5: self-written CUDA kernels, no cuDF dependency)
# 默认 OFF 以保持 M4 CPU 测试不回归；ON 时编译 GpuScan/GpuFilter 算子。
# ---------------------------------------------------------------------------
option(USE_GPU "Enable GPU operators (self-written CUDA kernels)" OFF)

# M7 V2 shared memory 优化开关：仅在 USE_GPU=ON 时生效。
# ON 时 GpuHashJoin 使用 V2（shared memory 优化），OFF 时使用 V1（global memory）。
option(USE_V2_SHARED_MEM "Enable V2 shared memory optimization for GPU Hash Join" OFF)

# ---------------------------------------------------------------------------
# Storage library (M2: columnar storage)
# ---------------------------------------------------------------------------
add_subdirectory(storage)

# ---------------------------------------------------------------------------
# SQL library (M3: self-developed recursive descent parser + LogicalPlan)
# ---------------------------------------------------------------------------
add_subdirectory(sql)

# ---------------------------------------------------------------------------
# GPU library (M5: GpuBuffer/GpuColumn + CUDA kernels, only when USE_GPU=ON)
# ---------------------------------------------------------------------------
if(USE_GPU)
    add_subdirectory(gpu)
endif()

# ---------------------------------------------------------------------------
# Executor library (M4: Volcano execution engine + Scan/Filter/Project)
# M5: USE_GPU=ON 时额外编译 GpuScan/GpuFilter 算子
# ---------------------------------------------------------------------------
add_subdirectory(executor)

# ---------------------------------------------------------------------------
# M10 TPC-H 工具（数据生成器 + 加载器）
# ---------------------------------------------------------------------------
add_subdirectory(tools)

# ---------------------------------------------------------------------------
# CLI（交互式 SQL 控制台）
# ---------------------------------------------------------------------------
add_subdirectory(cli)

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------
enable_testing()

add_subdirectory(tests)
add_subdirectory(bench)
