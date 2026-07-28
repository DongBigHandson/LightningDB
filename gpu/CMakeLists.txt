# GPU 模块：自写 CUDA kernel（替代 cuDF + RMM）
# 包含 GPU 内存管理（GpuBuffer/GpuColumn）和 CUDA kernel
# 源文件路径相对于本 CMakeLists.txt 所在的 gpu/ 目录

add_library(lightningdb_gpu STATIC
    memory/gpu_column.cu
    memory/gpu_buffer_pool.cpp
    kernels/hash_join_common.cu
)

# 头文件包含路径设为项目根目录
target_include_directories(lightningdb_gpu PUBLIC
    ${PROJECT_SOURCE_DIR}
)

# 依赖存储层（GpuColumn 需要 Column/Schema）
target_link_libraries(lightningdb_gpu PUBLIC
    lightningdb_storage
)

# CUDA 标准和架构继承自根 CMakeLists.txt
target_compile_features(lightningdb_gpu PUBLIC cuda_std_17)
