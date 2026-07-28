# LightningDB 交互式 SQL 控制台
add_executable(lightningdb_cli lightningdb_cli.cpp)
target_link_libraries(lightningdb_cli PRIVATE lightningdb_executor)
target_include_directories(lightningdb_cli PRIVATE ${PROJECT_SOURCE_DIR})
