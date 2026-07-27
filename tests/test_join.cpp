#include <gtest/gtest.h>
#include <chrono>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "executor/expr/expr.h"
#include "executor/pipeline/pipeline.h"
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

// ===================== 辅助函数 =====================

// 统计所有 batch 的总行数
static size_t total_rows(const std::vector<Batch>& batches) {
    size_t n = 0;
    for (const auto& b : batches) n += b.num_rows;
    return n;
}

// 创建 orders 表：order_id INT64, customer_id INT64, amount FLOAT
// 数据由调用方通过 rows 参数指定
static std::unique_ptr<Table> make_orders_table(
    const std::vector<std::tuple<int64_t, int64_t, float>>& rows) {
    Schema schema({{"order_id", TypeId::INT64},
                   {"customer_id", TypeId::INT64},
                   {"amount", TypeId::FLOAT}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    for (const auto& [oid, cid, amt] : rows) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, oid);
        chunk->append_int64(1, cid);
        chunk->append_float(2, amt);
    }
    return table;
}

// 创建 customers 表：customer_id INT64, name STRING
static std::unique_ptr<Table> make_customers_table(
    const std::vector<std::pair<int64_t, std::string>>& rows) {
    Schema schema({{"customer_id", TypeId::INT64}, {"name", TypeId::STRING}});
    auto table = std::make_unique<Table>("customers", std::move(schema));
    for (const auto& [cid, name] : rows) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, cid);
        chunk->append_string(1, name);
    }
    return table;
}

// 创建 big 表（用于 1M join 测试）：id INT64, key INT64
static std::unique_ptr<Table> make_big_table(int n) {
    Schema schema({{"id", TypeId::INT64}, {"key", TypeId::INT64}});
    auto table = std::make_unique<Table>("big", std::move(schema));
    for (int i = 0; i < n; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i);
        chunk->append_int64(1, i % 1000);
    }
    return table;
}

// 创建 small 表（用于 1M join 测试）：key INT64, name STRING
static std::unique_ptr<Table> make_small_table(int n) {
    Schema schema({{"key", TypeId::INT64}, {"name", TypeId::STRING}});
    auto table = std::make_unique<Table>("small", std::move(schema));
    for (int i = 0; i < n; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i);
        chunk->append_string(1, "name_" + std::to_string(i));
    }
    return table;
}

// ===================== 测试用例 =====================

// 测试 1：简单 INNER JOIN
// orders JOIN customers ON orders.customer_id = customers.customer_id
TEST(HashJoin, SimpleInnerJoin) {
    Catalog catalog;
    catalog.add_table(make_orders_table({
        {1, 100, 50.0f},
        {2, 100, 30.0f},
        {3, 200, 20.0f},
    }));
    catalog.add_table(make_customers_table({
        {100, "Alice"},
        {200, "Bob"},
        {300, "Charlie"},
    }));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT * FROM orders JOIN customers ON orders.customer_id = customers.customer_id");

    // 期望 3 行：order 1 和 2 匹配 Alice(100)，order 3 匹配 Bob(200)
    EXPECT_EQ(total_rows(batches), 3u);
    ASSERT_GE(batches.size(), 1u);

    // 输出列：order_id, customer_id, amount, customer_id_right, name
    auto& b = batches[0];
    EXPECT_EQ(b.columns.size(), 5u);

    // 收集所有行（可能跨多个 batch，但 3 行应该在 1 个 batch）
    auto* order_id_col = static_cast<Int64Column*>(b.columns[0]);
    auto* cust_id_col = static_cast<Int64Column*>(b.columns[1]);
    auto* amount_col = static_cast<FloatColumn*>(b.columns[2]);
    auto* name_col = static_cast<StringColumn*>(b.columns[4]);

    ASSERT_EQ(b.num_rows, 3u);
    // 第 1 行：order_id=1, customer_id=100, amount=50.0, name=Alice
    EXPECT_EQ(order_id_col->get(0), 1);
    EXPECT_EQ(cust_id_col->get(0), 100);
    EXPECT_FLOAT_EQ(amount_col->get(0), 50.0f);
    EXPECT_EQ(name_col->get_value(0), "Alice");
    // 第 2 行：order_id=2, customer_id=100, amount=30.0, name=Alice
    EXPECT_EQ(order_id_col->get(1), 2);
    EXPECT_EQ(cust_id_col->get(1), 100);
    EXPECT_FLOAT_EQ(amount_col->get(1), 30.0f);
    EXPECT_EQ(name_col->get_value(1), "Alice");
    // 第 3 行：order_id=3, customer_id=200, amount=20.0, name=Bob
    EXPECT_EQ(order_id_col->get(2), 3);
    EXPECT_EQ(cust_id_col->get(2), 200);
    EXPECT_FLOAT_EQ(amount_col->get(2), 20.0f);
    EXPECT_EQ(name_col->get_value(2), "Bob");
}

// 测试 2：100 万行 join 1000 行性能测试
// big: 1M 行 (id=0..999999, key=id%1000)
// small: 1000 行 (key=0..999, name="name_X")
// JOIN ON big.key = small.key → 期望 100 万行
TEST(HashJoin, OneMillionRowsJoin) {
    Catalog catalog;
    catalog.add_table(make_big_table(1'000'000));
    catalog.add_table(make_small_table(1000));

    Executor executor(&catalog);

    auto t_start = std::chrono::high_resolution_clock::now();
    auto batches = executor.execute_sql(
        "SELECT * FROM big JOIN small ON big.key = small.key");
    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "HashJoin 1M x 1K rows: " << ms << " ms" << std::endl;

    // 每个 left 行匹配 1 个 right 行 → 100 万输出行
    EXPECT_EQ(total_rows(batches), 1'000'000u);
    // 性能要求：< 10 秒
    EXPECT_LT(ms, 10000);

    // 顺序无关的一致性检查（GPU Join 输出顺序非确定，不能抽查首行）
    // big: key=id%1000，所以 key=0 的行有 1000 个（id=0,1000,...,999000）
    // small: key=0 → name="name_0"
    // 验证：1) join 条件成立：big.key == small.key（columns[1] == columns[2]）
    //       2) key=0 的行恰好 1000 个
    //       3) key=0 的行 name 都是 "name_0"
    ASSERT_GE(batches.size(), 1u);
    size_t key_zero_count = 0;
    size_t join_cond_violations = 0;
    size_t name_mismatch = 0;
    for (const auto& b : batches) {
        ASSERT_EQ(b.columns.size(), 4u);
        auto* key_col = static_cast<Int64Column*>(b.columns[1]);
        auto* key_right_col = static_cast<Int64Column*>(b.columns[2]);
        auto* name_col = static_cast<StringColumn*>(b.columns[3]);
        for (size_t i = 0; i < b.num_rows; i++) {
            // join 条件：big.key 应等于 small.key
            if (key_col->get(i) != key_right_col->get(i)) {
                join_cond_violations++;
            }
            if (key_col->get(i) == 0) {
                key_zero_count++;
                if (name_col->get_value(i) != "name_0") {
                    name_mismatch++;
                }
            }
        }
    }
    EXPECT_EQ(join_cond_violations, 0u);
    EXPECT_EQ(name_mismatch, 0u);
    EXPECT_EQ(key_zero_count, 1000u);
}

// 测试 3：LEFT JOIN 带 NULL
// left 表 4 行，其中 2 行在 right 表中无匹配
TEST(HashJoin, LeftJoinWithNulls) {
    // left 表 ltable: id INT64, key INT64
    Schema lschema({{"id", TypeId::INT64}, {"key", TypeId::INT64}});
    auto ltable = std::make_unique<Table>("ltable", std::move(lschema));
    {
        Chunk* c = ltable->current_chunk();
        c->append_int64(0, 1); c->append_int64(1, 100);  // 匹配
        c->append_int64(0, 2); c->append_int64(1, 200);  // 匹配
        c->append_int64(0, 3); c->append_int64(1, 300);  // 不匹配
        c->append_int64(0, 4); c->append_int64(1, 400);  // 不匹配
    }
    // right 表 rtable: key INT64, name STRING
    Schema rschema({{"key", TypeId::INT64}, {"name", TypeId::STRING}});
    auto rtable = std::make_unique<Table>("rtable", std::move(rschema));
    {
        Chunk* c = rtable->current_chunk();
        c->append_int64(0, 100); c->append_string(1, "Alice");
        c->append_int64(0, 200); c->append_string(1, "Bob");
    }

    Catalog catalog;
    catalog.add_table(std::move(ltable));
    catalog.add_table(std::move(rtable));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT * FROM ltable LEFT JOIN rtable ON ltable.key = rtable.key");

    // LEFT JOIN：所有 4 行 left 都保留，其中 2 行有匹配，2 行无匹配（NULL）
    EXPECT_EQ(total_rows(batches), 4u);
    ASSERT_GE(batches.size(), 1u);

    auto& b = batches[0];
    // 输出列：id, key, key_right, name
    ASSERT_EQ(b.num_rows, 4u);
    auto* id_col = static_cast<Int64Column*>(b.columns[0]);
    auto* key_col = static_cast<Int64Column*>(b.columns[1]);
    auto* key_right_col = static_cast<Int64Column*>(b.columns[2]);
    auto* name_col = static_cast<StringColumn*>(b.columns[3]);

    // 第 1 行：id=1, key=100, key_right=100, name=Alice
    EXPECT_EQ(id_col->get(0), 1);
    EXPECT_EQ(key_col->get(0), 100);
    EXPECT_EQ(key_right_col->get(0), 100);
    EXPECT_EQ(name_col->get_value(0), "Alice");

    // 第 2 行：id=2, key=200, key_right=200, name=Bob
    EXPECT_EQ(id_col->get(1), 2);
    EXPECT_EQ(key_col->get(1), 200);
    EXPECT_EQ(key_right_col->get(1), 200);
    EXPECT_EQ(name_col->get_value(1), "Bob");

    // 第 3 行：id=3, key=300, key_right=NULL(sentinel), name=NULL(空串)
    EXPECT_EQ(id_col->get(2), 3);
    EXPECT_EQ(key_col->get(2), 300);
    // INT64 NULL sentinel = INT64_MIN
    EXPECT_EQ(key_right_col->get(2), std::numeric_limits<int64_t>::min());
    // STRING NULL sentinel = 空串
    EXPECT_EQ(name_col->get_value(2), "");

    // 第 4 行：id=4, key=400, key_right=NULL(sentinel), name=NULL(空串)
    EXPECT_EQ(id_col->get(3), 4);
    EXPECT_EQ(key_col->get(3), 400);
    EXPECT_EQ(key_right_col->get(3), std::numeric_limits<int64_t>::min());
    EXPECT_EQ(name_col->get_value(3), "");
}

// 测试 4：空 build side 边界情况
TEST(HashJoin, EmptyBuildSide) {
    // left 表 2 行
    Schema lschema({{"id", TypeId::INT64}, {"key", TypeId::INT64}});
    auto ltable = std::make_unique<Table>("ltable", std::move(lschema));
    {
        Chunk* c = ltable->current_chunk();
        c->append_int64(0, 1); c->append_int64(1, 100);
        c->append_int64(0, 2); c->append_int64(1, 200);
    }
    // right 表空（不插入任何行）
    Schema rschema({{"key", TypeId::INT64}, {"name", TypeId::STRING}});
    auto rtable = std::make_unique<Table>("rtable", std::move(rschema));

    Catalog catalog;
    catalog.add_table(std::move(ltable));
    catalog.add_table(std::move(rtable));

    Executor executor(&catalog);

    // INNER JOIN 空右表 → 0 行
    auto batches_inner = executor.execute_sql(
        "SELECT * FROM ltable JOIN rtable ON ltable.key = rtable.key");
    EXPECT_EQ(total_rows(batches_inner), 0u);

    // LEFT JOIN 空右表 → 所有 left 行，right 列为 NULL
    auto batches_left = executor.execute_sql(
        "SELECT * FROM ltable LEFT JOIN rtable ON ltable.key = rtable.key");
    EXPECT_EQ(total_rows(batches_left), 2u);
    ASSERT_GE(batches_left.size(), 1u);

    auto& b = batches_left[0];
    ASSERT_EQ(b.num_rows, 2u);
    auto* id_col = static_cast<Int64Column*>(b.columns[0]);
    auto* key_right_col = static_cast<Int64Column*>(b.columns[2]);
    auto* name_col = static_cast<StringColumn*>(b.columns[3]);

    // 两行都应该是 left 原值 + right NULL
    EXPECT_EQ(id_col->get(0), 1);
    EXPECT_EQ(key_right_col->get(0), std::numeric_limits<int64_t>::min());
    EXPECT_EQ(name_col->get_value(0), "");
    EXPECT_EQ(id_col->get(1), 2);
    EXPECT_EQ(key_right_col->get(1), std::numeric_limits<int64_t>::min());
    EXPECT_EQ(name_col->get_value(1), "");
}

// 测试 5：build side 有重复 key
// right 表有重复 key，probe 的一行应该匹配多个 build 行
TEST(HashJoin, DuplicateKeys) {
    // left 表 2 行
    Schema lschema({{"id", TypeId::INT64}, {"key", TypeId::INT64}});
    auto ltable = std::make_unique<Table>("ltable", std::move(lschema));
    {
        Chunk* c = ltable->current_chunk();
        c->append_int64(0, 1); c->append_int64(1, 100);
        c->append_int64(0, 2); c->append_int64(1, 200);
    }
    // right 表 3 行，key=100 有两条
    Schema rschema({{"key", TypeId::INT64}, {"name", TypeId::STRING}});
    auto rtable = std::make_unique<Table>("rtable", std::move(rschema));
    {
        Chunk* c = rtable->current_chunk();
        c->append_int64(0, 100); c->append_string(1, "Alice");
        c->append_int64(0, 100); c->append_string(1, "Alice2");
        c->append_int64(0, 200); c->append_string(1, "Bob");
    }

    Catalog catalog;
    catalog.add_table(std::move(ltable));
    catalog.add_table(std::move(rtable));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT * FROM ltable JOIN rtable ON ltable.key = rtable.key");

    // left id=1 (key=100) 匹配 2 行（Alice, Alice2）
    // left id=2 (key=200) 匹配 1 行（Bob）
    // 总共 3 行
    EXPECT_EQ(total_rows(batches), 3u);
    ASSERT_GE(batches.size(), 1u);

    auto& b = batches[0];
    ASSERT_EQ(b.num_rows, 3u);
    auto* id_col = static_cast<Int64Column*>(b.columns[0]);
    auto* name_col = static_cast<StringColumn*>(b.columns[3]);

    // 验证 id=1 的两行匹配 Alice 和 Alice2
    // 输出顺序：probe 行按 left 顺序，每行的匹配按 build 插入顺序
    EXPECT_EQ(id_col->get(0), 1);
    EXPECT_EQ(name_col->get_value(0), "Alice");
    EXPECT_EQ(id_col->get(1), 1);
    EXPECT_EQ(name_col->get_value(1), "Alice2");
    // id=2 匹配 Bob
    EXPECT_EQ(id_col->get(2), 2);
    EXPECT_EQ(name_col->get_value(2), "Bob");
}

// 测试 6：自连接（self-join）
// 同一张表和自己 join
TEST(HashJoin, SelfJoin) {
    Schema schema({{"id", TypeId::INT64}, {"parent_id", TypeId::INT64}, {"name", TypeId::STRING}});
    auto table = std::make_unique<Table>("nodes", std::move(schema));
    {
        Chunk* c = table->current_chunk();
        c->append_int64(0, 1); c->append_int64(1, 0); c->append_string(2, "root");
        c->append_int64(0, 2); c->append_int64(1, 1); c->append_string(2, "child1");
        c->append_int64(0, 3); c->append_int64(1, 1); c->append_string(2, "child2");
    }

    Catalog catalog;
    catalog.add_table(std::move(table));

    Executor executor(&catalog);
    // 自连接：找每个节点的父节点
    auto batches = executor.execute_sql(
        "SELECT * FROM nodes JOIN nodes ON nodes.parent_id = nodes.id");

    // node 1 (parent_id=0): 无匹配（没有 id=0 的节点）
    // node 2 (parent_id=1): 匹配 node 1
    // node 3 (parent_id=1): 匹配 node 1
    // 总共 2 行
    EXPECT_EQ(total_rows(batches), 2u);
}

}  // namespace lightningdb
