# M1 hello world 测试（CUDA 编译单元，单独成可执行文件）
add_executable(lightningdb_test test_hello.cu)
target_link_libraries(lightningdb_test PRIVATE gtest_main)
include(GoogleTest)
gtest_discover_tests(lightningdb_test)

# M2 列式存储测试（纯 C++，链接 lightningdb_storage）
add_executable(lightningdb_storage_test
    test_column.cpp
    test_table.cpp
    test_catalog.cpp
    test_m2_integration.cpp
)
target_link_libraries(lightningdb_storage_test PRIVATE
    gtest_main
    lightningdb_storage
)
gtest_discover_tests(lightningdb_storage_test)

# M3 SQL 解析器测试（纯 C++，链接 lightningdb_sql）
add_executable(lightningdb_sql_test
    test_sql_parser.cpp
)
target_link_libraries(lightningdb_sql_test PRIVATE
    gtest_main
    lightningdb_sql
)
gtest_discover_tests(lightningdb_sql_test)

# Task 2: CREATE TABLE DDL 测试（解析 + catalog + Executor 集成）
add_executable(lightningdb_sql_ddl_test
    test_sql_ddl.cpp
)
target_link_libraries(lightningdb_sql_ddl_test PRIVATE
    gtest_main
    lightningdb_executor
)
gtest_discover_tests(lightningdb_sql_ddl_test)

# Task 3: 批量 INSERT DML 测试（解析 + table.insert_rows + Executor 集成）
add_executable(lightningdb_sql_dml_test
    test_sql_dml.cpp
)
target_link_libraries(lightningdb_sql_dml_test PRIVATE
    gtest_main
    lightningdb_executor
)
gtest_discover_tests(lightningdb_sql_dml_test)

# M4 执行引擎测试（链接 lightningdb_executor）
add_executable(lightningdb_executor_test
    test_executor.cpp
)
target_link_libraries(lightningdb_executor_test PRIVATE
    gtest_main
    lightningdb_executor
)
gtest_discover_tests(lightningdb_executor_test)

# M5 GPU 执行引擎测试（仅 USE_GPU=ON 时编译）
if(USE_GPU)
    add_executable(lightningdb_gpu_test
        test_gpu_executor.cpp
    )
    target_link_libraries(lightningdb_gpu_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_test)

    # M7 GPU Hash Join 测试
    add_executable(lightningdb_gpu_join_test
        test_gpu_join.cpp
    )
    target_link_libraries(lightningdb_gpu_join_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_join_test)

    # Task 1 (gpu-comprehensive-expansion): Radix Partition Hash Join 测试
    # .cpp 文件，验证 Radix Partition 路径正确性 + V1/V2 性能对比
    add_executable(lightningdb_gpu_radix_join_test
        test_gpu_radix_join.cpp
    )
    target_link_libraries(lightningdb_gpu_radix_join_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_radix_join_test)

    # Task 1: GPU Perfect Hash Aggregation 测试
    add_executable(lightningdb_gpu_perfect_agg_test
        test_gpu_perfect_agg.cpp
    )
    target_link_libraries(lightningdb_gpu_perfect_agg_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_perfect_agg_test)

    # Task 2: GPU Fused Filter+Agg 测试
    add_executable(lightningdb_gpu_fused_filter_agg_test
        test_gpu_fused_filter_agg.cpp
    )
    target_link_libraries(lightningdb_gpu_fused_filter_agg_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_fused_filter_agg_test)

    # Task 2 (gpu-mempool-pipeline): GpuStreamManager 单元测试
    # .cu 文件因为包含 __global__ kernel 定义，需用 nvcc 编译
    add_executable(lightningdb_gpu_stream_manager_test
        test_gpu_stream_manager.cu
    )
    target_link_libraries(lightningdb_gpu_stream_manager_test PRIVATE
        gtest_main
        lightningdb_gpu
    )
    gtest_discover_tests(lightningdb_gpu_stream_manager_test)

    # Task 3 (gpu-mempool-pipeline): 分批流水线单元测试
    # .cpp 文件，通过 Executor API 触发 GpuAggOperator 的流水线路径
    add_executable(lightningdb_gpu_pipeline_test
        test_gpu_pipeline.cpp
    )
    target_link_libraries(lightningdb_gpu_pipeline_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_pipeline_test)

    # Task 1 (gpu-chunk-pipeline): PinnedHostBuffer 单元测试
    # .cpp 文件，header-only 模板测试，链接 lightningdb_gpu 引入 CUDA runtime
    add_executable(lightningdb_pinned_host_buffer_test
        test_pinned_host_buffer.cpp
    )
    target_link_libraries(lightningdb_pinned_host_buffer_test PRIVATE
        gtest_main
        lightningdb_gpu
    )
    gtest_discover_tests(lightningdb_pinned_host_buffer_test)

    # Task 1.3 (gpu-chunk-pipeline): pinned vs pageable 带宽对比 benchmark（临时，验证后可删）
    add_executable(lightningdb_bench_pinned_vs_pageable
        bench_pinned_vs_pageable.cpp
    )
    target_link_libraries(lightningdb_bench_pinned_vs_pageable PRIVATE
        lightningdb_gpu
    )

    # Task 2 (gpu-chunk-pipeline): chunk 级流式聚合单元测试
    # .cpp 文件，通过 Executor API 触发 GpuAggOperator 的 chunk 流水线路径
    add_executable(lightningdb_gpu_chunk_pipeline_test
        test_gpu_chunk_pipeline.cpp
    )
    target_link_libraries(lightningdb_gpu_chunk_pipeline_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_chunk_pipeline_test)

    # Task 2 (gpu-kernel-warp-optimize): Q1 标量聚合走 CUB 原语单元测试
    # .cpp 文件，通过 Executor API 触发 GpuAggOperator 的 CUB reduction 路径
    add_executable(lightningdb_gpu_cub_reduce_test
        test_gpu_cub_reduce.cpp
    )
    target_link_libraries(lightningdb_gpu_cub_reduce_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_cub_reduce_test)

    # Task 1 (gpu-kernel-warp-optimize): Warp 级归约单元测试
    # .cpp 文件，通过 Executor API 触发 perfect_hash_agg_kernel / fused_filter_agg_kernel 的 warp 归约路径
    add_executable(lightningdb_gpu_warp_reduce_test
        test_gpu_warp_reduce.cpp
    )
    target_link_libraries(lightningdb_gpu_warp_reduce_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_warp_reduce_test)

    # Task 1+2 (gpu-data-residency): GpuBufferPool + GpuScanOperator 驻留单元测试
    # .cpp 文件，测试 load/get/evict/pin + LRU 淘汰 + 数据正确性
    # Task 2 追加：GpuScanOperator 驻留命中/未命中/向后兼容
    # 链接 lightningdb_executor 引入 GpuScanOperator（GPU 路径自动启用）
    add_executable(lightningdb_gpu_buffer_pool_test
        test_gpu_buffer_pool.cpp
    )
    target_link_libraries(lightningdb_gpu_buffer_pool_test PRIVATE
        gtest_main
        lightningdb_gpu
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_gpu_buffer_pool_test)

    # Task 4 (多查询并发): 多查询并发执行单元测试
    # .cpp 文件，测试 4 个 Q1 并发 + 4 个不同查询并发 + stream 池 API
    add_executable(lightningdb_concurrent_test
        test_concurrent.cpp
    )
    target_link_libraries(lightningdb_concurrent_test PRIVATE
        gtest_main
        lightningdb_executor
    )
    gtest_discover_tests(lightningdb_concurrent_test)
endif()

# M6 CPU Hash Join 测试（链接 lightningdb_executor）
add_executable(lightningdb_join_test
    test_join.cpp
)
target_link_libraries(lightningdb_join_test PRIVATE
    gtest_main
    lightningdb_executor
)
gtest_discover_tests(lightningdb_join_test)

# M8 Aggregation 测试（链接 lightningdb_executor）
add_executable(lightningdb_agg_test
    test_agg.cpp
)
target_link_libraries(lightningdb_agg_test PRIVATE
    gtest_main
    lightningdb_executor
)
gtest_discover_tests(lightningdb_agg_test)

# M9 查询优化器测试（链接 lightningdb_executor，含 cost model + join swap）
add_executable(lightningdb_optimizer_test
    test_optimizer.cpp
)
target_link_libraries(lightningdb_optimizer_test PRIVATE
    gtest_main
    lightningdb_executor
)
gtest_discover_tests(lightningdb_optimizer_test)
