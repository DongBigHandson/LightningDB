# M10 TPC-H 工具：数据生成器 + 数据加载器
# 源文件路径相对于本 CMakeLists.txt 所在的 tools/ 目录

# TPC-H 数据生成器：生成 CSV 文件到磁盘
add_executable(gen_tpch_data gen_tpch_data.cpp)
target_link_libraries(gen_tpch_data PRIVATE lightningdb_storage)
target_include_directories(gen_tpch_data PRIVATE ${PROJECT_SOURCE_DIR})

# TPC-H 数据加载器：内存生成数据并加载到 Catalog，打印统计信息
add_executable(load_tpch load_tpch.cpp)
target_link_libraries(load_tpch PRIVATE lightningdb_storage)
target_include_directories(load_tpch PRIVATE ${PROJECT_SOURCE_DIR})
