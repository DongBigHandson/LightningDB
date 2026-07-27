#include <gtest/gtest.h>
#include <string>
#include <vector>
#include "executor/pipeline/pipeline.h"
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

// 辅助：创建 customer 表（id INT64, name STRING, age INT32）并插入 n 行
// id=i, name="name_i", age=20+i%50
static std::unique_ptr<Table> make_customer_table(int n) {
    Schema schema({{"id", TypeId::INT64}, {"name", TypeId::STRING}, {"age", TypeId::INT32}});
    auto table = std::make_unique<Table>("customer", std::move(schema));
    for (int i = 0; i < n; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i);
        chunk->append_string(1, "name_" + std::to_string(i));
        chunk->append_int32(2, 20 + i % 50);
    }
    return table;
}

// 辅助：统计所有 batch 的总行数
static size_t total_rows(const std::vector<Batch>& batches) {
    size_t n = 0;
    for (const auto& b : batches) n += b.num_rows;
    return n;
}

// M4 Task 11 验证：SELECT * 只走 SCAN 算子，返回所有列
TEST(Executor, SelectStar) {
    Catalog catalog;
    catalog.add_table(make_customer_table(100));

    Executor executor(&catalog);
    auto batches = executor.execute_sql("SELECT * FROM customer");

    // 100 行 / 65536 = 1 个 chunk → 1 个 batch
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].num_rows, 100u);
    EXPECT_EQ(batches[0].columns.size(), 3u);  // id, name, age 全部列

    // 验证 id 列值
    auto* id_col = static_cast<Int64Column*>(batches[0].columns[0]);
    EXPECT_EQ(id_col->get(0), 0);
    EXPECT_EQ(id_col->get(99), 99);
    // 验证 name 列值
    auto* name_col = static_cast<StringColumn*>(batches[0].columns[1]);
    EXPECT_EQ(name_col->get_value(0), "name_0");
    EXPECT_EQ(name_col->get_value(99), "name_99");
    // 验证 age 列值
    auto* age_col = static_cast<Int32Column*>(batches[0].columns[2]);
    EXPECT_EQ(age_col->get(0), 20);
    EXPECT_EQ(age_col->get(99), 20 + 99 % 50);
}

// 验证 Executor 对未支持的算子抛 "not supported in M4"
TEST(Executor, UnsupportedThrows) {
    Catalog catalog;
    catalog.add_table(make_customer_table(10));

    Executor executor(&catalog);
    // GROUP BY → AGGREGATE，M4 不支持
    EXPECT_THROW(executor.execute_sql("SELECT id, COUNT(*) FROM customer GROUP BY id"),
                 std::runtime_error);
    // JOIN，M4 不支持
    EXPECT_THROW(executor.execute_sql("SELECT * FROM customer JOIN customer ON id = id"),
                 std::runtime_error);
}

// M4 Task 12 验证：SELECT id 单列投影
TEST(Executor, SimpleScan) {
    Catalog catalog;
    catalog.add_table(make_customer_table(100));

    Executor executor(&catalog);
    auto batches = executor.execute_sql("SELECT id FROM customer");

    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].num_rows, 100u);
    EXPECT_EQ(batches[0].columns.size(), 1u);  // 只投影 id 列
    EXPECT_EQ(batches[0].schema.column(0).name, "id");
    EXPECT_EQ(batches[0].schema.column(0).type, TypeId::INT64);

    auto* id_col = static_cast<Int64Column*>(batches[0].columns[0]);
    EXPECT_EQ(id_col->get(0), 0);
    EXPECT_EQ(id_col->get(99), 99);
}

// M4 Task 12 验证：SELECT id, name 多列投影
TEST(Executor, ScanWithProject) {
    Catalog catalog;
    catalog.add_table(make_customer_table(100));

    Executor executor(&catalog);
    auto batches = executor.execute_sql("SELECT id, name FROM customer");

    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].num_rows, 100u);
    EXPECT_EQ(batches[0].columns.size(), 2u);
    EXPECT_EQ(batches[0].schema.column(0).name, "id");
    EXPECT_EQ(batches[0].schema.column(1).name, "name");

    auto* id_col = static_cast<Int64Column*>(batches[0].columns[0]);
    auto* name_col = static_cast<StringColumn*>(batches[0].columns[1]);
    EXPECT_EQ(id_col->get(50), 50);
    EXPECT_EQ(name_col->get_value(50), "name_50");
}

// M4 Task 12 验证：WHERE 过滤
// 1000 行，age = 20 + i%50，age > 30 → i%50 in [11,49] = 39 个值 × 20 次 = 780 行
TEST(Executor, ScanWithFilter) {
    Catalog catalog;
    catalog.add_table(make_customer_table(1000));

    Executor executor(&catalog);
    auto batches = executor.execute_sql("SELECT id FROM customer WHERE age > 30");

    // age > 30 → age in [31,69]，对应 i%50 in [11,49] 共 39 个值，每个出现 20 次
    EXPECT_EQ(total_rows(batches), 780u);
    ASSERT_GE(batches.size(), 1u);
    EXPECT_EQ(batches[0].columns.size(), 1u);  // 只投影 id
    EXPECT_EQ(batches[0].schema.column(0).name, "id");

    // 所有返回的 id 对应的 age 都应 > 30
    for (const auto& b : batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        for (size_t i = 0; i < b.num_rows; i++) {
            int64_t id = id_col->get(i);
            int32_t age = 20 + static_cast<int>(id % 50);
            EXPECT_GT(age, 30);
        }
    }
}

// M4 Task 12 验证：WHERE + 投影组合
// SELECT name FROM customer WHERE id > 500 → id in [501,999] = 499 行
TEST(Executor, FilterAndProject) {
    Catalog catalog;
    catalog.add_table(make_customer_table(1000));

    Executor executor(&catalog);
    auto batches = executor.execute_sql("SELECT name FROM customer WHERE id > 500");

    EXPECT_EQ(total_rows(batches), 499u);
    ASSERT_GE(batches.size(), 1u);
    EXPECT_EQ(batches[0].columns.size(), 1u);
    EXPECT_EQ(batches[0].schema.column(0).name, "name");

    // 验证首行 name（id=501）和末行 name（id=999）
    // 结果跨多个 batch，按顺序拼接验证
    std::vector<std::string> names;
    for (const auto& b : batches) {
        auto* name_col = static_cast<StringColumn*>(b.columns[0]);
        for (size_t i = 0; i < b.num_rows; i++) {
            names.push_back(name_col->get_value(i));
        }
    }
    ASSERT_EQ(names.size(), 499u);
    EXPECT_EQ(names.front(), "name_501");
    EXPECT_EQ(names.back(), "name_999");
}

}  // namespace lightningdb
