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
