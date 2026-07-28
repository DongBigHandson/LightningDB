// Task 2: CREATE TABLE 语句支持 —— 单元测试 + 集成测试
//
// 覆盖：
//   - parse_create_table() 解析正确性（表名、列名、列类型、多列、大小写、分号）
//   - 支持的 5 种类型 INT/BIGINT/FLOAT/DOUBLE/VARCHAR
//   - 解析错误处理（缺括号、未知类型、缺类型）
//   - Catalog::create_table() 注册与查重
//   - 集成：Executor 建表后 SELECT * FROM t 返回空结果

#include <gtest/gtest.h>
#include "executor/pipeline/pipeline.h"
#include "sql/parser/sql_parser.h"
#include "sql/plan/logical_plan.h"
#include "storage/catalog/catalog.h"
#include "storage/column/column.h"
#include "storage/table/schema.h"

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

// ===================== 解析正确性 =====================

// 基本建表：CREATE TABLE t (a INT, b VARCHAR)
TEST(SqlDdl, ParseCreateTableBasic) {
    auto plan = parse_ok("CREATE TABLE t (a INT, b VARCHAR)");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::CREATE_TABLE);
    EXPECT_EQ(plan->create_table.table_name, "t");
    ASSERT_EQ(plan->create_table.columns.size(), 2u);
    EXPECT_EQ(plan->create_table.columns[0].name, "a");
    EXPECT_EQ(plan->create_table.columns[0].type, "INT");
    EXPECT_EQ(plan->create_table.columns[1].name, "b");
    EXPECT_EQ(plan->create_table.columns[1].type, "VARCHAR");
}

// 单列表
TEST(SqlDdl, ParseCreateTableSingleColumn) {
    auto plan = parse_ok("CREATE TABLE single (x INT)");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->create_table.table_name, "single");
    ASSERT_EQ(plan->create_table.columns.size(), 1u);
    EXPECT_EQ(plan->create_table.columns[0].name, "x");
    EXPECT_EQ(plan->create_table.columns[0].type, "INT");
}

// 5 种类型全部支持
TEST(SqlDdl, ParseAllSupportedTypes) {
    auto plan = parse_ok(
        "CREATE TABLE all_types (a INT, b BIGINT, c FLOAT, d DOUBLE, e VARCHAR)");
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->create_table.columns.size(), 5u);
    EXPECT_EQ(plan->create_table.columns[0].type, "INT");
    EXPECT_EQ(plan->create_table.columns[1].type, "BIGINT");
    EXPECT_EQ(plan->create_table.columns[2].type, "FLOAT");
    EXPECT_EQ(plan->create_table.columns[3].type, "DOUBLE");
    EXPECT_EQ(plan->create_table.columns[4].type, "VARCHAR");
}

// 关键字与类型名大小写不敏感
TEST(SqlDdl, ParseCaseInsensitive) {
    auto plan = parse_ok("create table Mixed (Id int, Name varchar)");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->create_table.table_name, "Mixed");
    ASSERT_EQ(plan->create_table.columns.size(), 2u);
    // 类型统一存大写
    EXPECT_EQ(plan->create_table.columns[0].type, "INT");
    EXPECT_EQ(plan->create_table.columns[1].type, "VARCHAR");
    // 列名保留原大小写
    EXPECT_EQ(plan->create_table.columns[0].name, "Id");
    EXPECT_EQ(plan->create_table.columns[1].name, "Name");
}

// 末尾分号可选
TEST(SqlDdl, ParseTrailingSemicolon) {
    auto plan = parse_ok("CREATE TABLE t (a INT);");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->create_table.table_name, "t");
    ASSERT_EQ(plan->create_table.columns.size(), 1u);
}

// 多列逗号分隔
TEST(SqlDdl, ParseManyColumns) {
    auto plan = parse_ok("CREATE TABLE wide (c1 INT, c2 BIGINT, c3 FLOAT, c4 DOUBLE, c5 VARCHAR, c6 INT)");
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->create_table.columns.size(), 6u);
    EXPECT_EQ(plan->create_table.columns[5].name, "c6");
    EXPECT_EQ(plan->create_table.columns[5].type, "INT");
}

// to_string 调试输出
TEST(SqlDdl, PlanToString) {
    auto plan = parse_ok("CREATE TABLE t (a INT, b VARCHAR)");
    std::string s = plan->to_string();
    EXPECT_NE(s.find("CREATE_TABLE"), std::string::npos);
    EXPECT_NE(s.find("t"), std::string::npos);
    EXPECT_NE(s.find("INT"), std::string::npos);
    EXPECT_NE(s.find("VARCHAR"), std::string::npos);
}

// ===================== 解析错误处理 =====================

// 缺左括号
TEST(SqlDdl, ErrorMissingParen) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("CREATE TABLE t a INT)"), std::runtime_error);
}

// 缺右括号
TEST(SqlDdl, ErrorMissingCloseParen) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("CREATE TABLE t (a INT, b VARCHAR"), std::runtime_error);
}

// 未知类型
TEST(SqlDdl, ErrorUnknownType) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("CREATE TABLE t (a BOOL)"), std::runtime_error);
}

// 缺类型名
TEST(SqlDdl, ErrorMissingType) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("CREATE TABLE t (a)"), std::runtime_error);
}

// 空列列表（直接右括号）
TEST(SqlDdl, ErrorEmptyColumnList) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("CREATE TABLE t ()"), std::runtime_error);
}

// 非法列名（关键字当列名）
TEST(SqlDdl, ErrorKeywordAsColumnName) {
    SQLParser parser;
    // FROM 是关键字，expect_ident 会拒绝
    EXPECT_THROW(parser.parse("CREATE TABLE t (FROM INT)"), std::runtime_error);
}

// CREATE 后面不是 TABLE
TEST(SqlDdl, ErrorCreateWithoutTable) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("CREATE INDEX t (a INT)"), std::runtime_error);
}

// ===================== Catalog::create_table =====================

TEST(SqlDdl, CatalogCreateTable) {
    Catalog catalog;
    EXPECT_FALSE(catalog.has_table("t"));
    EXPECT_TRUE(catalog.create_table("t", Schema({{"a", TypeId::INT32}, {"b", TypeId::STRING}})));
    EXPECT_TRUE(catalog.has_table("t"));
    ASSERT_EQ(catalog.table_count(), 1u);

    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->name(), "t");
    EXPECT_EQ(t->schema().column_count(), 2u);
    EXPECT_EQ(t->schema().column(0).name, "a");
    EXPECT_EQ(t->schema().column(0).type, TypeId::INT32);
    EXPECT_EQ(t->schema().column(1).name, "b");
    EXPECT_EQ(t->schema().column(1).type, TypeId::STRING);
}

// 同名表重复创建返回 false，不覆盖
TEST(SqlDdl, CatalogCreateTableDuplicate) {
    Catalog catalog;
    EXPECT_TRUE(catalog.create_table("t", Schema({{"a", TypeId::INT32}})));
    EXPECT_FALSE(catalog.create_table("t", Schema({{"b", TypeId::INT64}})));
    // 原表未被覆盖
    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->schema().column_count(), 1u);
    EXPECT_EQ(t->schema().column(0).name, "a");
    EXPECT_EQ(t->schema().column(0).type, TypeId::INT32);
    EXPECT_EQ(catalog.table_count(), 1u);
}

// 建表后表为空（0 行）
TEST(SqlDdl, CatalogCreateTableEmpty) {
    Catalog catalog;
    ASSERT_TRUE(catalog.create_table("t", Schema({{"a", TypeId::INT32}})));
    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->row_count(), 0u);
}

// ===================== 集成测试：Executor 链路 =====================

// 建表后 SELECT * FROM t 返回空结果（表存在但无数据）
TEST(SqlDdl, IntegrationCreateThenSelectEmpty) {
    Catalog catalog;
    Executor executor(&catalog);

    // 建表
    auto result = executor.execute_sql("CREATE TABLE t (a INT, b VARCHAR)");
    EXPECT_TRUE(result.empty());  // DDL 返回空结果集

    // 表已注册
    EXPECT_TRUE(catalog.has_table("t"));
    Table* t = catalog.get_table("t");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->schema().column_count(), 2u);
    EXPECT_EQ(t->schema().column(0).name, "a");
    EXPECT_EQ(t->schema().column(0).type, TypeId::INT32);
    EXPECT_EQ(t->schema().column(1).name, "b");
    EXPECT_EQ(t->schema().column(1).type, TypeId::STRING);

    // 查询空表
    auto select_result = executor.execute_sql("SELECT * FROM t");
    EXPECT_TRUE(select_result.empty());  // 表存在但无数据 → 空 batch → 空结果
}

// 重复建表应抛异常
TEST(SqlDdl, IntegrationDuplicateCreateThrows) {
    Catalog catalog;
    Executor executor(&catalog);
    ASSERT_TRUE(executor.execute_sql("CREATE TABLE t (a INT)").empty());
    EXPECT_THROW(executor.execute_sql("CREATE TABLE t (a INT)"), std::runtime_error);
}

// 类型映射：建表后 schema 的 TypeId 正确
TEST(SqlDdl, IntegrationTypeMapping) {
    Catalog catalog;
    Executor executor(&catalog);
    executor.execute_sql(
        "CREATE TABLE types (a INT, b BIGINT, c FLOAT, d DOUBLE, e VARCHAR)");
    Table* t = catalog.get_table("types");
    ASSERT_NE(t, nullptr);
    ASSERT_EQ(t->schema().column_count(), 5u);
    EXPECT_EQ(t->schema().column(0).type, TypeId::INT32);
    EXPECT_EQ(t->schema().column(1).type, TypeId::INT64);
    EXPECT_EQ(t->schema().column(2).type, TypeId::FLOAT);
    EXPECT_EQ(t->schema().column(3).type, TypeId::DOUBLE);
    EXPECT_EQ(t->schema().column(4).type, TypeId::STRING);
}

// 建表后 SELECT 未建表的表名应抛异常（表不存在）
TEST(SqlDdl, IntegrationSelectMissingTable) {
    Catalog catalog;
    Executor executor(&catalog);
    EXPECT_THROW(executor.execute_sql("SELECT * FROM nope"), std::runtime_error);
}

}  // namespace lightningdb
