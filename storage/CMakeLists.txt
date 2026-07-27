# 列式存储模块：Column / Chunk / Table / Schema / Catalog
# 源文件路径相对于本 CMakeLists.txt 所在的 storage/ 目录
add_library(lightningdb_storage STATIC
    column/column.cpp
    chunk/chunk.cpp
    table/table.cpp
    catalog/catalog.cpp
)

# 头文件包含路径设为项目根目录，这样测试可以用 #include "storage/column/column.h"
target_include_directories(lightningdb_storage PUBLIC
    ${PROJECT_SOURCE_DIR}
)

# 需要 C++17
target_compile_features(lightningdb_storage PUBLIC cxx_std_17)
