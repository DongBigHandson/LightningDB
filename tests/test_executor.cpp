#include <gtest/gtest.h>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include "executor/expr/expr.h"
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

// 验证 Executor 对未支持的算子抛 "not supported"
// M6 起 JOIN 已支持（HashJoinOperator）
// M8 起 AGGREGATE 已支持（AggOperator / GpuAggOperator）
// 仅 SORT/LIMIT 仍不支持
TEST(Executor, UnsupportedThrows) {
    Catalog catalog;
    catalog.add_table(make_customer_table(10));

    Executor executor(&catalog);
    // GROUP BY 在 M8 已支持，不再抛错
    EXPECT_NO_THROW(executor.execute_sql("SELECT id, COUNT(*) FROM customer GROUP BY id"));
    // JOIN 在 M6 已支持，不再抛错（自连接 customer JOIN customer ON id = id 应能执行）
    EXPECT_NO_THROW(executor.execute_sql("SELECT * FROM customer JOIN customer ON id = id"));
    // ORDER BY → SORT，仍不支持
    EXPECT_THROW(executor.execute_sql("SELECT id FROM customer ORDER BY id"),
                 std::runtime_error);
    // LIMIT 仍不支持
    EXPECT_THROW(executor.execute_sql("SELECT id FROM customer LIMIT 5"),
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

// M4 Task 13 验证：100 万行性能测试
// SELECT id FROM customer WHERE id > 500000 → 期望 499999 行，执行时间 < 5 秒
TEST(Executor, OneMillionRows) {
    Catalog catalog;
    catalog.add_table(make_customer_table(1'000'000));

    Executor executor(&catalog);

    auto t_start = std::chrono::high_resolution_clock::now();
    auto batches = executor.execute_sql("SELECT id FROM customer WHERE id > 500000");
    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "Filter 1M rows (id > 500000): " << ms << " ms" << std::endl;

    // id 0..999999，id > 500000 → id in [500001, 999999] = 499999 行
    EXPECT_EQ(total_rows(batches), 499999u);
    // 性能要求：< 5 秒（留足余量）
    EXPECT_LT(ms, 5000);

    // 抽查首尾值
    auto* first_id = static_cast<Int64Column*>(batches[0].columns[0]);
    EXPECT_EQ(first_id->get(0), 500001);
}

// ===================== ExprEvaluator 单元测试 =====================

namespace {

// 表达式构造辅助
std::unique_ptr<Expr> mk_col(const std::string& name) {
    auto e = std::make_unique<Expr>(Expr::COLUMN_REF);
    e->name = name;
    return e;
}
std::unique_ptr<Expr> mk_int(int64_t v) {
    auto e = std::make_unique<Expr>(Expr::LITERAL_INT);
    e->int_val = v;
    return e;
}
std::unique_ptr<Expr> mk_float(double v) {
    auto e = std::make_unique<Expr>(Expr::LITERAL_FLOAT);
    e->float_val = v;
    return e;
}
std::unique_ptr<Expr> mk_str(const std::string& v) {
    auto e = std::make_unique<Expr>(Expr::LITERAL_STRING);
    e->str_val = v;
    return e;
}
std::unique_ptr<Expr> mk_binop(const std::string& op,
                               std::unique_ptr<Expr> l,
                               std::unique_ptr<Expr> r) {
    auto e = std::make_unique<Expr>(Expr::BINARY_OP);
    e->str_val = op;
    e->children.push_back(std::move(l));
    e->children.push_back(std::move(r));
    return e;
}

// 构造测试 batch：3 行，id(INT64)=[10,20,30]，age(INT32)=[25,35,15]
Batch make_test_batch() {
    auto id_col = std::make_unique<Int64Column>();
    id_col->append(10);
    id_col->append(20);
    id_col->append(30);
    auto age_col = std::make_unique<Int32Column>();
    age_col->append(25);
    age_col->append(35);
    age_col->append(15);

    Schema schema({{"id", TypeId::INT64}, {"age", TypeId::INT32}});
    Batch b;
    b.num_rows = 3;
    b.schema = schema;
    b.columns.push_back(id_col.get());
    b.columns.push_back(age_col.get());
    b.owned.push_back(std::move(id_col));
    b.owned.push_back(std::move(age_col));
    return b;
}

}  // namespace

TEST(ExprEvaluator, ComparisonAndFilter) {
    Batch batch = make_test_batch();
    // age > 30：行 0(age=25)=false, 行 1(age=35)=true, 行 2(age=15)=false
    auto expr = mk_binop(">", mk_col("age"), mk_int(30));
    auto mask = ExprEvaluator::eval_filter(*expr, batch);
    ASSERT_EQ(mask.size(), 3u);
    EXPECT_FALSE(mask[0]);
    EXPECT_TRUE(mask[1]);
    EXPECT_FALSE(mask[2]);
}

TEST(ExprEvaluator, ArithmeticInt) {
    Batch batch = make_test_batch();
    EvalContext ctx(&batch, 0);
    // id + 1 at row 0 (id=10) → 11
    EXPECT_EQ(ExprEvaluator::eval_int(*mk_binop("+", mk_col("id"), mk_int(1)), ctx), 11);
    // id * 2 at row 2 (id=30) → 60
    ctx.row_idx = 2;
    EXPECT_EQ(ExprEvaluator::eval_int(*mk_binop("*", mk_col("id"), mk_int(2)), ctx), 60);
    // id - 5 at row 1 (id=20) → 15
    ctx.row_idx = 1;
    EXPECT_EQ(ExprEvaluator::eval_int(*mk_binop("-", mk_col("id"), mk_int(5)), ctx), 15);
    // id / 2 at row 2 (id=30) → 15
    ctx.row_idx = 2;
    EXPECT_EQ(ExprEvaluator::eval_int(*mk_binop("/", mk_col("id"), mk_int(2)), ctx), 15);
}

TEST(ExprEvaluator, LogicAndOr) {
    Batch batch = make_test_batch();
    // age > 20 AND age < 30：行 0(25)=true, 行 1(35)=false, 行 2(15)=false
    auto expr = mk_binop("AND",
                         mk_binop(">", mk_col("age"), mk_int(20)),
                         mk_binop("<", mk_col("age"), mk_int(30)));
    auto mask = ExprEvaluator::eval_filter(*expr, batch);
    ASSERT_EQ(mask.size(), 3u);
    EXPECT_TRUE(mask[0]);
    EXPECT_FALSE(mask[1]);
    EXPECT_FALSE(mask[2]);

    // age > 30 OR age < 20：行 0(25)=false, 行 1(35)=true, 行 2(15)=true
    auto expr2 = mk_binop("OR",
                          mk_binop(">", mk_col("age"), mk_int(30)),
                          mk_binop("<", mk_col("age"), mk_int(20)));
    auto mask2 = ExprEvaluator::eval_filter(*expr2, batch);
    EXPECT_FALSE(mask2[0]);
    EXPECT_TRUE(mask2[1]);
    EXPECT_TRUE(mask2[2]);
}

TEST(ExprEvaluator, FloatEvaluation) {
    Batch batch = make_test_batch();
    EvalContext ctx(&batch, 1);  // id=20
    // id + 1.5 → 21.5（int 列与 float 字面量混合 → double 路径）
    EXPECT_DOUBLE_EQ(
        ExprEvaluator::eval_float(*mk_binop("+", mk_col("id"), mk_float(1.5)), ctx),
        21.5);
}

TEST(ExprEvaluator, InferType) {
    Schema schema({{"id", TypeId::INT64}, {"age", TypeId::INT32}, {"name", TypeId::STRING}});
    EXPECT_EQ(ExprEvaluator::infer_type(*mk_col("id"), schema), TypeId::INT64);
    EXPECT_EQ(ExprEvaluator::infer_type(*mk_col("name"), schema), TypeId::STRING);
    EXPECT_EQ(ExprEvaluator::infer_type(*mk_int(42), schema), TypeId::INT64);
    EXPECT_EQ(ExprEvaluator::infer_type(*mk_float(1.5), schema), TypeId::DOUBLE);
    EXPECT_EQ(ExprEvaluator::infer_type(*mk_str("x"), schema), TypeId::STRING);
    // 比较运算 → INT64（布尔）
    EXPECT_EQ(ExprEvaluator::infer_type(
        *mk_binop(">", mk_col("age"), mk_int(30)), schema), TypeId::INT64);
    // int + int → INT64
    EXPECT_EQ(ExprEvaluator::infer_type(
        *mk_binop("+", mk_col("id"), mk_col("age")), schema), TypeId::INT64);
    // int / int → DOUBLE（除法总是浮点）
    EXPECT_EQ(ExprEvaluator::infer_type(
        *mk_binop("/", mk_col("id"), mk_col("age")), schema), TypeId::DOUBLE);
    // int + float → DOUBLE
    EXPECT_EQ(ExprEvaluator::infer_type(
        *mk_binop("+", mk_col("id"), mk_float(1.0)), schema), TypeId::DOUBLE);
}

TEST(ExprEvaluator, StripTablePrefix) {
    EXPECT_EQ(strip_table_prefix("id"), "id");
    EXPECT_EQ(strip_table_prefix("customer.id"), "id");
    EXPECT_EQ(find_column_in_schema(
                  Schema({{"id", TypeId::INT64}}), "customer.id"), 0);
}

TEST(ExprEvaluator, DivisionByZero) {
    Batch batch = make_test_batch();
    EvalContext ctx(&batch, 0);
    EXPECT_THROW(ExprEvaluator::eval_int(*mk_binop("/", mk_col("id"), mk_int(0)), ctx),
                 std::runtime_error);
}

}  // namespace lightningdb
