#include <gtest/gtest.h>
#include <string>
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

}  // namespace lightningdb
