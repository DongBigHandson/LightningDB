#include <gtest/gtest.h>
#include <chrono>
#include <iostream>
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

// M2 集成测试：customer 表 100 万行插入 + 按列读取 + 内存验证
// 对应 spec.md 中 M2 验证 Scenario
TEST(M2Integration, CustomerTableOneMillionRows) {
    Catalog catalog;

    // 创建 customer 表（id INT64, name STRING, age INT32）
    Schema schema({{"id", TypeId::INT64}, {"name", TypeId::STRING}, {"age", TypeId::INT32}});
    auto table = std::make_unique<Table>("customer", std::move(schema));

    // 插入 100 万行
    const int N = 1'000'000;
    auto t_start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i);                              // id
        chunk->append_string(1, "name_" + std::to_string(i));   // name
        chunk->append_int32(2, 20 + i % 50);                    // age
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    auto insert_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "Insert 1M rows: " << insert_ms << " ms" << std::endl;

    EXPECT_EQ(table->row_count(), static_cast<size_t>(N));
    // 100 万行 / 65536 ≈ 16 个 chunk
    EXPECT_GE(table->chunk_count(), static_cast<size_t>(N) / 65536);

    // 按列读出 id 列并验证
    auto t_read = std::chrono::high_resolution_clock::now();
    auto id_col = table->get_column(0);
    auto t_read_end = std::chrono::high_resolution_clock::now();
    std::cout << "Read id column: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t_read_end - t_read).count()
              << " ms" << std::endl;

    EXPECT_EQ(id_col->size(), static_cast<size_t>(N));
    auto* id_typed = static_cast<Int64Column*>(id_col.get());
    EXPECT_EQ(id_typed->get(0), 0);
    EXPECT_EQ(id_typed->get(999999), 999999);

    // 按列读出 name 列并验证
    auto name_col = table->get_column(1);
    EXPECT_EQ(name_col->size(), static_cast<size_t>(N));
    auto* name_typed = static_cast<StringColumn*>(name_col.get());
    EXPECT_EQ(name_typed->get_value(0), "name_0");
    EXPECT_EQ(name_typed->get_value(999999), "name_999999");

    // 按列读出 age 列并验证
    auto age_col = table->get_column(2);
    EXPECT_EQ(age_col->size(), static_cast<size_t>(N));
    auto* age_typed = static_cast<Int32Column*>(age_col.get());
    EXPECT_EQ(age_typed->get(0), 20);
    EXPECT_EQ(age_typed->get(999999), 20 + 999999 % 50);

    // 内存占用统计（跨所有 chunk 的列内存）
    size_t mem = 0;
    for (auto& chunk : table->chunks()) {
        for (size_t c = 0; c < chunk->column_count(); c++) {
            mem += chunk->column(c)->memory_usage();
        }
    }
    std::cout << "Memory usage: " << (mem / 1024.0 / 1024.0) << " MB" << std::endl;
    EXPECT_LT(mem, 50ULL * 1024 * 1024);  // < 50 MB（字典编码生效）

    // 注册到 catalog
    catalog.add_table(std::move(table));
    EXPECT_TRUE(catalog.has_table("customer"));
    EXPECT_EQ(catalog.table_count(), 1u);
}

// M2 集成测试：验证字典编码对重复字符串的去重效果
TEST(M2Integration, DictionaryEncodingDeduplication) {
    Schema schema({{"category", TypeId::STRING}});
    Table table("t", schema);

    // 插入 10000 行，但只有 5 个不同的 category 值
    const int N = 10000;
    const char* cats[] = {"electronics", "books", "clothing", "food", "toys"};
    for (int i = 0; i < N; i++) {
        Chunk* chunk = table.current_chunk();
        chunk->append_string(0, cats[i % 5]);
    }

    EXPECT_EQ(table.row_count(), static_cast<size_t>(N));

    // 每个_chunk 的字典应该只有 5 个条目
    for (auto& chunk : table.chunks()) {
        auto* str_col = static_cast<StringColumn*>(chunk->column(0));
        EXPECT_EQ(str_col->dictionary().size(), 5u);
    }

    // 内存占用应该远小于朴素存储
    // 朴素存储：10000 * (~11 bytes avg) ≈ 110KB
    // 字典编码：5 * ~11 + 10000 * 4 = 40KB
    size_t mem = 0;
    for (auto& chunk : table.chunks()) {
        mem += chunk->column(0)->memory_usage();
    }
    std::cout << "Dict-encoded 10K rows (5 unique): " << (mem / 1024.0) << " KB" << std::endl;
    EXPECT_LT(mem, 60u * 1024);  // < 60 KB
}

}  // namespace lightningdb
