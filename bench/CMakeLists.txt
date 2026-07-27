add_executable(lightningdb_bench demo_bench.cpp)
target_link_libraries(lightningdb_bench PRIVATE benchmark::benchmark)

# M5 GPU Filter benchmark（仅 USE_GPU=ON 时编译）
if(USE_GPU)
    add_executable(gpu_filter_bench gpu_filter_bench.cpp)
    target_link_libraries(gpu_filter_bench PRIVATE
        benchmark::benchmark
        lightningdb_executor
    )
endif()
