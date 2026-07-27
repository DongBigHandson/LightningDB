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
