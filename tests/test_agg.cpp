// M8 Aggregation 算子测试：CPU + GPU 路径
//
// 测试覆盖：
//   1. BasicGroupByCount       — GROUP BY + COUNT(*)
//   2. AllAggFuncsWithGroupBy  — GROUP BY + SUM/COUNT/AVG/MIN/MAX
//   3. ScalarAggregate         — 无 GROUP BY 的标量聚合
//   4. EmptyInput              — 空表边界情况
//   5. OneMillionRowsAgg       — 1M 行性能测试
//
// 注意：GPU 聚合输出顺序非确定（hash table 紧凑化），
// 所有 GROUP BY 测试用 map<key, values> 做无序比较。

#include <gtest/gtest.h>
#include <chrono>
#include <iostream>
#include <map>
#include <string>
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

// 创建 sales 表：dept INT64, amount INT64
// 数据由调用方通过 rows 参数指定
static std::unique_ptr<Table> make_sales_table(
    const std::vector<std::pair<int64_t, int64_t>>& rows) {
    Schema schema({{"dept", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("sales", std::move(schema));
    for (const auto& [dept, amount] : rows) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, dept);
        chunk->append_int64(1, amount);
    }
    return table;
}

// 创建大表（用于 1M 聚合测试）：dept INT64, amount INT64
// dept = i % num_groups, amount = i
static std::unique_ptr<Table> make_big_sales_table(int n, int num_groups) {
    Schema schema({{"dept", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("sales", std::move(schema));
    for (int i = 0; i < n; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i % num_groups);
        chunk->append_int64(1, i);
    }
    return table;
}

// ===================== 测试用例 =====================

// 测试 1：基础 GROUP BY + COUNT(*)
// 数据：3 个 dept，dept=1 有 2 行，dept=2 有 2 行，dept=3 有 1 行
TEST(Aggregation, BasicGroupByCount) {
    Catalog catalog;
    catalog.add_table(make_sales_table({
        {1, 10},
        {1, 20},
        {2, 30},
        {2, 40},
        {3, 50},
    }));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT dept, COUNT(*) FROM sales GROUP BY dept");

    // 期望 3 个分组
    EXPECT_EQ(total_rows(batches), 3u);
    ASSERT_GE(batches.size(), 1u);

    // 收集结果到 map（GPU 输出顺序非确定）
    std::map<int64_t, int64_t> count_by_dept;
    for (const auto& b : batches) {
        auto* dept_col = static_cast<Int64Column*>(b.columns[0]);
        auto* count_col = static_cast<Int64Column*>(b.columns[1]);
        for (size_t i = 0; i < b.num_rows; i++) {
            count_by_dept[dept_col->get(i)] = count_col->get(i);
        }
    }

    EXPECT_EQ(count_by_dept.size(), 3u);
    EXPECT_EQ(count_by_dept[1], 2);
    EXPECT_EQ(count_by_dept[2], 2);
    EXPECT_EQ(count_by_dept[3], 1);
}

// 测试 2：GROUP BY + SUM/COUNT/MIN/MAX/AVG（所有聚合函数）
TEST(Aggregation, AllAggFuncsWithGroupBy) {
    Catalog catalog;
    catalog.add_table(make_sales_table({
        {1, 10},
        {1, 20},
        {1, 30},
        {2, 5},
        {2, 15},
    }));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT dept, SUM(amount), COUNT(*), MIN(amount), MAX(amount), AVG(amount) "
        "FROM sales GROUP BY dept");

    // 期望 2 个分组
    EXPECT_EQ(total_rows(batches), 2u);
    ASSERT_GE(batches.size(), 1u);

    // 验证输出 schema
    auto& b0 = batches[0];
    EXPECT_EQ(b0.schema.column_count(), 6u);
    EXPECT_EQ(b0.schema.column(0).name, "dept");
    EXPECT_EQ(b0.schema.column(1).name, "SUM(amount)");
    EXPECT_EQ(b0.schema.column(2).name, "COUNT(*)");
    EXPECT_EQ(b0.schema.column(3).name, "MIN(amount)");
    EXPECT_EQ(b0.schema.column(4).name, "MAX(amount)");
    EXPECT_EQ(b0.schema.column(5).name, "AVG(amount)");
    // AVG 输出类型为 DOUBLE，其余为 INT64
    EXPECT_EQ(b0.schema.column(5).type, TypeId::DOUBLE);

    // 收集结果到 map（GPU 输出顺序非确定）
    // 字段：dept -> (sum, count, min, max, avg)
    struct GroupResult {
        int64_t sum;
        int64_t count;
        int64_t min;
        int64_t max;
        double avg;
    };
    std::map<int64_t, GroupResult> results;

    for (const auto& b : batches) {
        auto* dept_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        auto* count_col = static_cast<Int64Column*>(b.columns[2]);
        auto* min_col = static_cast<Int64Column*>(b.columns[3]);
        auto* max_col = static_cast<Int64Column*>(b.columns[4]);
        auto* avg_col = static_cast<DoubleColumn*>(b.columns[5]);
        for (size_t i = 0; i < b.num_rows; i++) {
            results[dept_col->get(i)] = {
                sum_col->get(i),
                count_col->get(i),
                min_col->get(i),
                max_col->get(i),
                avg_col->get(i)
            };
        }
    }

    ASSERT_EQ(results.size(), 2u);
    // dept=1: amount=[10,20,30] → sum=60, count=3, min=10, max=30, avg=20.0
    EXPECT_EQ(results[1].sum, 60);
    EXPECT_EQ(results[1].count, 3);
    EXPECT_EQ(results[1].min, 10);
    EXPECT_EQ(results[1].max, 30);
    EXPECT_DOUBLE_EQ(results[1].avg, 20.0);

    // dept=2: amount=[5,15] → sum=20, count=2, min=5, max=15, avg=10.0
    EXPECT_EQ(results[2].sum, 20);
    EXPECT_EQ(results[2].count, 2);
    EXPECT_EQ(results[2].min, 5);
    EXPECT_EQ(results[2].max, 15);
    EXPECT_DOUBLE_EQ(results[2].avg, 10.0);
}

// 测试 3：标量聚合（无 GROUP BY）
// SELECT COUNT(*), SUM(amount), MIN(amount), MAX(amount), AVG(amount) FROM sales
TEST(Aggregation, ScalarAggregate) {
    Catalog catalog;
    catalog.add_table(make_sales_table({
        {1, 10},
        {1, 20},
        {2, 30},
        {2, 40},
        {3, 50},
    }));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT COUNT(*), SUM(amount), MIN(amount), MAX(amount), AVG(amount) FROM sales");

    // 标量聚合：恰好 1 行
    EXPECT_EQ(total_rows(batches), 1u);
    ASSERT_GE(batches.size(), 1u);

    auto& b = batches[0];
    ASSERT_EQ(b.num_rows, 1u);
    EXPECT_EQ(b.schema.column_count(), 5u);
    EXPECT_EQ(b.schema.column(0).name, "COUNT(*)");
    EXPECT_EQ(b.schema.column(1).name, "SUM(amount)");
    EXPECT_EQ(b.schema.column(2).name, "MIN(amount)");
    EXPECT_EQ(b.schema.column(3).name, "MAX(amount)");
    EXPECT_EQ(b.schema.column(4).name, "AVG(amount)");

    auto* count_col = static_cast<Int64Column*>(b.columns[0]);
    auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
    auto* min_col = static_cast<Int64Column*>(b.columns[2]);
    auto* max_col = static_cast<Int64Column*>(b.columns[3]);
    auto* avg_col = static_cast<DoubleColumn*>(b.columns[4]);

    // 5 行数据：amount=[10,20,30,40,50]
    EXPECT_EQ(count_col->get(0), 5);
    EXPECT_EQ(sum_col->get(0), 150);   // 10+20+30+40+50
    EXPECT_EQ(min_col->get(0), 10);
    EXPECT_EQ(max_col->get(0), 50);
    EXPECT_DOUBLE_EQ(avg_col->get(0), 30.0);  // 150/5
}

// 测试 4：空表边界情况
// - 无 GROUP BY：SELECT COUNT(*) FROM empty → 1 行，COUNT=0
// - 有 GROUP BY：SELECT dept, COUNT(*) FROM empty GROUP BY dept → 0 行
TEST(Aggregation, EmptyInput) {
    // 创建空表（只定义 schema，不插入数据）
    Schema schema({{"dept", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("sales", std::move(schema));

    Catalog catalog;
    catalog.add_table(std::move(table));

    Executor executor(&catalog);

    // 标量聚合（无 GROUP BY）：应返回 1 行，COUNT=0
    auto batches_scalar = executor.execute_sql(
        "SELECT COUNT(*) FROM sales");
    EXPECT_EQ(total_rows(batches_scalar), 1u);
    ASSERT_GE(batches_scalar.size(), 1u);
    auto& bs = batches_scalar[0];
    ASSERT_EQ(bs.num_rows, 1u);
    auto* count_col = static_cast<Int64Column*>(bs.columns[0]);
    EXPECT_EQ(count_col->get(0), 0);

    // GROUP BY：应返回 0 行
    auto batches_group = executor.execute_sql(
        "SELECT dept, COUNT(*) FROM sales GROUP BY dept");
    EXPECT_EQ(total_rows(batches_group), 0u);
}

// 测试 5：1M 行聚合性能测试
// 1M 行，dept = i % 1000（1000 个分组），amount = i
// SELECT dept, SUM(amount), COUNT(*) FROM sales GROUP BY dept
TEST(Aggregation, OneMillionRowsAgg) {
    const int N = 1'000'000;
    const int NUM_GROUPS = 1000;
    Catalog catalog;
    catalog.add_table(make_big_sales_table(N, NUM_GROUPS));

    Executor executor(&catalog);

    auto t_start = std::chrono::high_resolution_clock::now();
    auto batches = executor.execute_sql(
        "SELECT dept, SUM(amount), COUNT(*) FROM sales GROUP BY dept");
    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "Aggregation 1M rows (1000 groups): " << ms << " ms" << std::endl;

    // 期望 1000 个分组
    EXPECT_EQ(total_rows(batches), static_cast<size_t>(NUM_GROUPS));

    // 收集结果到 map（GPU 输出顺序非确定）
    std::map<int64_t, std::pair<int64_t, int64_t>> results;  // dept -> (sum, count)
    for (const auto& b : batches) {
        auto* dept_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        auto* count_col = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            results[dept_col->get(i)] = {sum_col->get(i), count_col->get(i)};
        }
    }

    ASSERT_EQ(results.size(), static_cast<size_t>(NUM_GROUPS));

    // 验证每个分组的正确性
    // dept=d: amount = d, d+1000, d+2000, ..., d+999000
    // count = 1000, sum = 1000*d + 1000*999*1000/2 = 1000*d + 499500000
    for (int d = 0; d < NUM_GROUPS; d++) {
        auto it = results.find(d);
        ASSERT_NE(it, results.end()) << "missing dept=" << d;
        int64_t expected_count = N / NUM_GROUPS;  // 1000
        // sum = d + (d+1000) + (d+2000) + ... + (d+999000)
        //     = 1000*d + 1000*(0+1000+2000+...+999000)
        //     = 1000*d + 1000*1000*(0+1+2+...+999)
        //     = 1000*d + 1000000*999*1000/2
        //     = 1000*d + 499500000000
        // 但更简单地：amount=i, dept=i%1000=d → i = 1000*k + d for k=0..999
        // sum = Σ(1000*k + d) for k=0..999 = 1000*Σk + 1000*d = 1000*(999*1000/2) + 1000*d
        //     = 1000*499500 + 1000*d = 499500000 + 1000*d
        int64_t expected_sum = 499500000LL + 1000LL * d;
        EXPECT_EQ(it->second.first, expected_sum)
            << "wrong SUM for dept=" << d;
        EXPECT_EQ(it->second.second, expected_count)
            << "wrong COUNT for dept=" << d;
    }

    // 性能要求：< 10 秒（CPU ~300ms，GPU ~50ms，留足余量）
    EXPECT_LT(ms, 10000);
}

}  // namespace lightningdb
