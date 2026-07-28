// Task 3: 批量 INSERT 语句支持 —— 单元测试 + 集成测试
//
// 覆盖：
//   - parse_insert() 解析正确性（表名、单行/多行、值类型 INT/DOUBLE/STRING）
//   - 大小写不敏感（insert into / VALUES）
//   - 末尾分号可选
//   - 解析错误处理（缺 VALUES、缺括号、空值列表、非法值）
//   - Table::insert_rows() 写入列存后行数与列值正确
//   - 集成：CREATE TABLE + INSERT + SELECT * 返回正确行数与值
//   - 集成：CREATE TABLE + INSERT + SELECT SUM(a) 聚合结果正确
//   - 插入不存在的表报错
//   - 类型不匹配报错

#include <gtest/gtest.h>
#include "executor/pipeline/pipeline.h"
#include "sql/parser/sql_parser.h"
#include "sql/plan/logical_plan.h"
#include "storage/catalog/catalog.h"
#include "storage/column/column.h"
#include "storage/table/schema.h"
#include "storage/table/table.h"

#include <stdexcept>
#include <string>

namespace lightningdb {

// 辅助：解析 SQL 并断言不抛异常
static std::unique_ptr<LogicalPlanNode> parse_ok(const std::string& sql) {
    SQLParser parser;
    auto plan = parser.parse(sql);
    EXPECT_NE(plan, nullptr) << "parse returned null for: " << sql;
    return plan;
}

// 辅助：统计所有 batch 的总行数
static size_t total_rows(const std::vector<Batch>& batches) {
    size_t n = 0;
    for (const auto& b : batches) n += b.num_rows;
    return n;
}

// ===================== 解析正确性 =====================

// 基本多行 INSERT：INSERT INTO t VALUES (1, 'a'), (2, 'b')
TEST(SqlDml, ParseInsertBasicMultiRow) {
    auto plan = parse_ok("INSERT INTO t VALUES (1, 'a'), (2, 'b')");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::INSERT);
    EXPECT_EQ(plan->insert.table_name, "t");
    ASSERT_EQ(plan->insert.rows.size(), 2u);
    // 第一行 (1, 'a')
    ASSERT_EQ(plan->insert.rows[0].size(), 2u);
    EXPECT_EQ(plan->insert.rows[0][0].type, InsertValue::INT);
    EXPECT_EQ(plan->insert.rows[0][0].int_val, 1);
    EXPECT_EQ(plan->insert.rows[0][1].type, InsertValue::STRING);
    EXPECT_EQ(plan->insert.rows[0][1].string_val, "a");
    // 第二行 (2, 'b')
    ASSERT_EQ(plan->insert.rows[1].size(), 2u);
    EXPECT_EQ(plan->insert.rows[1][0].type, InsertValue::INT);
    EXPECT_EQ(plan->insert.rows[1][0].int_val, 2);
    EXPECT_EQ(plan->insert.rows[1][1].type, InsertValue::STRING);
    EXPECT_EQ(plan->insert.rows[1][1].string_val, "b");
}

// 单行 INSERT
TEST(SqlDml, ParseInsertSingleRow) {
    auto plan = parse_ok("INSERT INTO single VALUES (42)");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->insert.table_name, "single");
    ASSERT_EQ(plan->insert.rows.size(), 1u);
    ASSERT_EQ(plan->insert.rows[0].size(), 1u);
    EXPECT_EQ(plan->insert.rows[0][0].type, InsertValue::INT);
    EXPECT_EQ(plan->insert.rows[0][0].int_val, 42);
}

// 浮点字面量解析为 DOUBLE
TEST(SqlDml, ParseInsertFloatValues) {
    auto plan = parse_ok("INSERT INTO t VALUES (1.5, 2.25)");
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->insert.rows.size(), 1u);
    ASSERT_EQ(plan->insert.rows[0].size(), 2u);
    EXPECT_EQ(plan->insert.rows[0][0].type, InsertValue::DOUBLE);
    EXPECT_DOUBLE_EQ(plan->insert.rows[0][0].double_val, 1.5);
    EXPECT_EQ(plan->insert.rows[0][1].type, InsertValue::DOUBLE);
    EXPECT_DOUBLE_EQ(plan->insert.rows[0][1].double_val, 2.25);
}

// 整数与浮点混合
TEST(SqlDml, ParseInsertMixedTypes) {
    auto plan = parse_ok("INSERT INTO t VALUES (1, 2.5, 'hello', -3)");
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->insert.rows[0].size(), 4u);
    EXPECT_EQ(plan->insert.rows[0][0].type, InsertValue::INT);
    EXPECT_EQ(plan->insert.rows[0][0].int_val, 1);
    EXPECT_EQ(plan->insert.rows[0][1].type, InsertValue::DOUBLE);
    EXPECT_DOUBLE_EQ(plan->insert.rows[0][1].double_val, 2.5);
    EXPECT_EQ(plan->insert.rows[0][2].type, InsertValue::STRING);
    EXPECT_EQ(plan->insert.rows[0][2].string_val, "hello");
    EXPECT_EQ(plan->insert.rows[0][3].type, InsertValue::INT);
    EXPECT_EQ(plan->insert.rows[0][3].int_val, -3);
}

// 关键字大小写不敏感
TEST(SqlDml, ParseInsertCaseInsensitive) {
    auto plan = parse_ok("insert into T values (1, 'x')");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->insert.table_name, "T");
    ASSERT_EQ(plan->insert.rows.size(), 1u);
}

// 末尾分号可选
TEST(SqlDml, ParseInsertTrailingSemicolon) {
    auto plan = parse_ok("INSERT INTO t VALUES (1);");
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->insert.rows.size(), 1u);
}

// 字符串中含转义单引号
TEST(SqlDml, ParseInsertEscapedQuote) {
    auto plan = parse_ok("INSERT INTO t VALUES ('it''s ok')");
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->insert.rows[0].size(), 1u);
    EXPECT_EQ(plan->insert.rows[0][0].string_val, "it's ok");
}

// to_string 调试输出
TEST(SqlDml, ParseInsertPlanToString) {
    auto plan = parse_ok("INSERT INTO t VALUES (1, 'a'), (2, 'b')");
    std::string s = plan->to_string();
    EXPECT_NE(s.find("INSERT"), std::string::npos);
    EXPECT_NE(s.find("t"), std::string::npos);
    EXPECT_NE(s.find("2 rows"), std::string::npos);
}

// ===================== 解析错误处理 =====================

// 缺 VALUES
TEST(SqlDml, ErrorMissingValues) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("INSERT INTO t (1, 'a')"), std::runtime_error);
}

// 缺左括号
TEST(SqlDml, ErrorMissingOpenParen) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("INSERT INTO t VALUES 1, 'a')"), std::runtime_error);
}

// 缺右括号
TEST(SqlDml, ErrorMissingCloseParen) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("INSERT INTO t VALUES (1, 'a'"), std::runtime_error);
}

// 缺表名
TEST(SqlDml, ErrorMissingTableName) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("INSERT INTO VALUES (1)"), std::runtime_error);
}

// 空值列表
TEST(SqlDml, ErrorEmptyValuesList) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("INSERT INTO t VALUES ()"), std::runtime_error);
}

// 非法值（标识符当值）
TEST(SqlDml, ErrorIllegalValue) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("INSERT INTO t VALUES (abc)"), std::runtime_error);
}

// INSERT 后不是 INTO
TEST(SqlDml, ErrorInsertWithoutInto) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("INSERT t VALUES (1)"), std::runtime_error);
}

// ===================== Table::insert_rows 单元测试 =====================

// 直接调 insert_rows 写入后行数正确
TEST(SqlDml, TableInsertRowsRowCount) {
    Catalog catalog;
    ASSERT_TRUE(catalog.create_table("t", Schema({{"a", TypeId::INT32}, {"b", TypeId::STRING}})));
    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->row_count(), 0u);

    t->insert_rows({
        {InsertValue::make_int(1), InsertValue::make_string("a")},
        {InsertValue::make_int(2), InsertValue::make_string("b")},
        {InsertValue::make_int(3), InsertValue::make_string("c")},
    });
    EXPECT_EQ(t->row_count(), 3u);
}

// insert_rows 列数不匹配报错
TEST(SqlDml, TableInsertRowsColumnCountMismatch) {
    Catalog catalog;
    ASSERT_TRUE(catalog.create_table("t", Schema({{"a", TypeId::INT32}, {"b", TypeId::STRING}})));
    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    EXPECT_THROW(t->insert_rows({{InsertValue::make_int(1)}}), std::runtime_error);
}

// insert_rows 类型不匹配报错（字符串写入 INT 列）
TEST(SqlDml, TableInsertRowsTypeMismatch) {
    Catalog catalog;
    ASSERT_TRUE(catalog.create_table("t", Schema({{"a", TypeId::INT32}})));
    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    EXPECT_THROW(t->insert_rows({{InsertValue::make_string("x")}}),
                 std::runtime_error);
}

// insert_rows 整数字面量写入浮点列（允许隐式转换）
TEST(SqlDml, TableInsertRowsIntToDoubleCoercion) {
    Catalog catalog;
    ASSERT_TRUE(catalog.create_table("t", Schema({{"a", TypeId::DOUBLE}})));
    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    t->insert_rows({{InsertValue::make_int(42)}});
    EXPECT_EQ(t->row_count(), 1u);
    auto col = t->get_column(0);
    auto* dcol = static_cast<DoubleColumn*>(col.get());
    EXPECT_DOUBLE_EQ(dcol->get(0), 42.0);
}

// ===================== 集成测试：Executor 链路 =====================

// 建表 + 插入 + SELECT * 返回正确行数与值
TEST(SqlDml, IntegrationCreateInsertSelect) {
    Catalog catalog;
    Executor executor(&catalog);

    ASSERT_TRUE(executor.execute_sql("CREATE TABLE t (a INT, b VARCHAR)").empty());
    ASSERT_TRUE(executor.execute_sql(
        "INSERT INTO t VALUES (1, 'a'), (2, 'b')").empty());

    auto result = executor.execute_sql("SELECT * FROM t");
    EXPECT_EQ(total_rows(result), 2u);

    // 校验列值
    ASSERT_GE(result.size(), 1u);
    auto& b0 = result[0];
    ASSERT_EQ(b0.columns.size(), 2u);
    auto* int_col = static_cast<Int32Column*>(b0.columns[0]);
    auto* str_col = static_cast<StringColumn*>(b0.columns[1]);
    EXPECT_EQ(int_col->get(0), 1);
    EXPECT_EQ(str_col->get_value(0), "a");
    EXPECT_EQ(int_col->get(1), 2);
    EXPECT_EQ(str_col->get_value(1), "b");
}

// 单行插入兼容
TEST(SqlDml, IntegrationSingleRowInsert) {
    Catalog catalog;
    Executor executor(&catalog);
    executor.execute_sql("CREATE TABLE t (a INT)");
    executor.execute_sql("INSERT INTO t VALUES (100)");
    auto result = executor.execute_sql("SELECT * FROM t");
    EXPECT_EQ(total_rows(result), 1u);
}

// 建表 + 插入 3 行 + SELECT SUM(a) 返回正确聚合结果
TEST(SqlDml, IntegrationInsertSumAggregate) {
    Catalog catalog;
    Executor executor(&catalog);

    executor.execute_sql("CREATE TABLE t (a INT, b VARCHAR)");
    executor.execute_sql("INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')");

    auto result = executor.execute_sql("SELECT SUM(a) FROM t");
    // 标量聚合返回 1 行
    EXPECT_EQ(total_rows(result), 1u);
    ASSERT_GE(result.size(), 1u);
    auto& b0 = result[0];
    ASSERT_EQ(b0.columns.size(), 1u);
    // SUM 输出类型为 INT64
    EXPECT_EQ(b0.schema.column(0).type, TypeId::INT64);
    auto* sum_col = static_cast<Int64Column*>(b0.columns[0]);
    EXPECT_EQ(sum_col->get(0), 6);  // 1 + 2 + 3 = 6
}

// 建表 + 插入 + SELECT COUNT(*) 返回正确行数
TEST(SqlDml, IntegrationInsertCount) {
    Catalog catalog;
    Executor executor(&catalog);
    executor.execute_sql("CREATE TABLE t (a INT)");
    executor.execute_sql("INSERT INTO t VALUES (10), (20), (30), (40)");
    auto result = executor.execute_sql("SELECT COUNT(*) FROM t");
    EXPECT_EQ(total_rows(result), 1u);
    ASSERT_GE(result.size(), 1u);
    auto* count_col = static_cast<Int64Column*>(result[0].columns[0]);
    EXPECT_EQ(count_col->get(0), 4);
}

// 插入不存在的表报错
TEST(SqlDml, IntegrationInsertMissingTableThrows) {
    Catalog catalog;
    Executor executor(&catalog);
    EXPECT_THROW(executor.execute_sql("INSERT INTO nope VALUES (1)"),
                 std::runtime_error);
}

// 多次 INSERT 累积行数
TEST(SqlDml, IntegrationMultipleInsertsAccumulate) {
    Catalog catalog;
    Executor executor(&catalog);
    executor.execute_sql("CREATE TABLE t (a INT)");
    executor.execute_sql("INSERT INTO t VALUES (1)");
    executor.execute_sql("INSERT INTO t VALUES (2), (3)");
    auto result = executor.execute_sql("SELECT * FROM t");
    EXPECT_EQ(total_rows(result), 3u);
}

// 浮点列建表 + 插入 + SELECT * 验证浮点值正确写入
TEST(SqlDml, IntegrationFloatColumnInsert) {
    Catalog catalog;
    Executor executor(&catalog);
    executor.execute_sql("CREATE TABLE t (a DOUBLE, b FLOAT)");
    executor.execute_sql("INSERT INTO t VALUES (1.5, 2.5), (3.0, 4.0)");
    auto result = executor.execute_sql("SELECT * FROM t");
    EXPECT_EQ(total_rows(result), 2u);
    ASSERT_GE(result.size(), 1u);
    auto& b0 = result[0];
    ASSERT_EQ(b0.columns.size(), 2u);
    auto* dcol = static_cast<DoubleColumn*>(b0.columns[0]);
    auto* fcol = static_cast<FloatColumn*>(b0.columns[1]);
    EXPECT_DOUBLE_EQ(dcol->get(0), 1.5);
    EXPECT_FLOAT_EQ(fcol->get(0), 2.5f);
    EXPECT_DOUBLE_EQ(dcol->get(1), 3.0);
    EXPECT_FLOAT_EQ(fcol->get(1), 4.0f);
}

// BIGINT 列建表 + 插入 + 查询
TEST(SqlDml, IntegrationBigIntColumnInsert) {
    Catalog catalog;
    Executor executor(&catalog);
    executor.execute_sql("CREATE TABLE t (a BIGINT)");
    executor.execute_sql("INSERT INTO t VALUES (1000000000000), (2000000000000)");
    auto result = executor.execute_sql("SELECT SUM(a) FROM t");
    EXPECT_EQ(total_rows(result), 1u);
    auto* sum_col = static_cast<Int64Column*>(result[0].columns[0]);
    EXPECT_EQ(sum_col->get(0), 3000000000000LL);
}

}  // namespace lightningdb
