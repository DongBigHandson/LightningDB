# 执行引擎模块：Volcano 执行框架 + Scan/Filter/Project/HashJoin 算子 + 表达式求值
# M5: USE_GPU=ON 时额外编译 GpuScan/GpuFilter CUDA 算子
# M6: 新增 HashJoin 算子（CPU 版，build/probe 两阶段）
# 源文件路径相对于本 CMakeLists.txt 所在的 executor/ 目录

set(EXECUTOR_SOURCES
    pipeline/pipeline.cpp
    scan/scan_operator.cpp
    filter/filter_operator.cpp
    project/project_operator.cpp
    join/hash_join_operator.cpp
    agg/agg_operator.cpp
    expr/expr.cpp
)

if(USE_GPU)
    list(APPEND EXECUTOR_SOURCES
        scan/gpu_scan_operator.cu
        filter/gpu_filter_operator.cu
        join/gpu_hash_join_v1.cu
        join/gpu_hash_join_v2.cu
        agg/gpu_agg_operator.cu
    )
endif()

add_library(lightningdb_executor STATIC ${EXECUTOR_SOURCES})

# 头文件包含路径设为项目根目录
target_include_directories(lightningdb_executor PUBLIC
    ${PROJECT_SOURCE_DIR}
)

# 依赖存储层和 SQL 层
target_link_libraries(lightningdb_executor PUBLIC
    lightningdb_storage
    lightningdb_sql
)

# USE_GPU=ON 时链接 GPU 库并定义编译宏
if(USE_GPU)
    target_link_libraries(lightningdb_executor PUBLIC lightningdb_gpu)
    target_compile_definitions(lightningdb_executor PUBLIC LIGHTNINGDB_USE_GPU)
    # M7: V2 shared memory 优化
    if(USE_V2_SHARED_MEM)
        target_compile_definitions(lightningdb_executor PUBLIC LIGHTNINGDB_USE_V2_SHARED_MEM)
    endif()
endif()

target_compile_features(lightningdb_executor PUBLIC cxx_std_17)
