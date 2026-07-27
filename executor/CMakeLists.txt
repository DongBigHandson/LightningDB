# 执行引擎模块：Volcano 执行框架 + Scan/Filter/Project 算子 + 表达式求值
# 源文件路径相对于本 CMakeLists.txt 所在的 executor/ 目录
add_library(lightningdb_executor STATIC
    pipeline/pipeline.cpp
    scan/scan_operator.cpp
    filter/filter_operator.cpp
    project/project_operator.cpp
    expr/expr.cpp
)

# 头文件包含路径设为项目根目录
target_include_directories(lightningdb_executor PUBLIC
    ${PROJECT_SOURCE_DIR}
)

# 依赖存储层和 SQL 层
target_link_libraries(lightningdb_executor PUBLIC
    lightningdb_storage
    lightningdb_sql
)

target_compile_features(lightningdb_executor PUBLIC cxx_std_17)
