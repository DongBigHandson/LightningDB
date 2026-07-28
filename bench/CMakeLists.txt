add_executable(lightningdb_bench demo_bench.cpp)
target_link_libraries(lightningdb_bench PRIVATE benchmark::benchmark)

# M5 GPU Filter benchmark（仅 USE_GPU=ON 时编译）
if(USE_GPU)
    add_executable(gpu_filter_bench gpu_filter_bench.cpp)
    target_link_libraries(gpu_filter_bench PRIVATE
        benchmark::benchmark
        lightningdb_executor
    )

    # M7 GPU Hash Join benchmark
    add_executable(gpu_join_bench gpu_join_bench.cpp)
    target_link_libraries(gpu_join_bench PRIVATE
        benchmark::benchmark
        lightningdb_executor
    )
endif()

# M10 TPC-H benchmark（CPU + GPU 对比，总是编译）
# USE_GPU=ON 时跑 CPU vs GPU 对比；USE_GPU=OFF 时只跑 CPU
add_executable(tpch_bench tpch_bench.cpp)
target_link_libraries(tpch_bench PRIVATE lightningdb_executor)
target_include_directories(tpch_bench PRIVATE ${PROJECT_SOURCE_DIR})

# M11 对比测试 benchmark（与 MySQL/DuckDB 对比，总是编译）
add_executable(comparison_bench comparison_bench.cpp)
target_link_libraries(comparison_bench PRIVATE lightningdb_executor)
target_include_directories(comparison_bench PRIVATE ${PROJECT_SOURCE_DIR})

