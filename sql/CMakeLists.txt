# SQL 解析模块：自研递归下降 parser + LogicalPlan 数据结构
# 源文件路径相对于本 CMakeLists.txt 所在的 sql/ 目录
add_library(lightningdb_sql STATIC
    plan/logical_plan.cpp
    parser/sql_parser.cpp
)

# 头文件包含路径设为项目根目录，这样可以用 #include "sql/parser/sql_parser.h"
target_include_directories(lightningdb_sql PUBLIC
    ${PROJECT_SOURCE_DIR}
)

# 需要 C++17
target_compile_features(lightningdb_sql PUBLIC cxx_std_17)
