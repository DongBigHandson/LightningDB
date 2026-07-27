#include <gtest/gtest.h>
#include "sql/parser/sql_parser.h"
#include "sql/plan/logical_plan.h"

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

// ===================== 5 种 SQL 模式测试 =====================

// 模式 1: SELECT col1, col2 FROM table
// 期望计划树：
//   PROJECT(id, name)
//     SCAN(customer)
TEST(SQLParser, SimpleSelect) {
    auto plan = parse_ok("SELECT id, name FROM customer");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::PROJECT);
    ASSERT_EQ(plan->children.size(), 1u);

    // PROJECT 下是 SCAN
    const auto& child = plan->children[0];
    EXPECT_EQ(child->op_type, LogicalOpType::SCAN);
    EXPECT_EQ(child->table_name, "customer");

    // 投影列数量 = 2，都是 COLUMN_REF
    ASSERT_EQ(plan->projections.size(), 2u);
    EXPECT_EQ(plan->projections[0]->kind, Expr::COLUMN_REF);
    EXPECT_EQ(plan->projections[0]->name, "id");
    EXPECT_EQ(plan->projections[1]->name, "name");

    // 单列的简化形式
    auto plan2 = parse_ok("SELECT id FROM customer");
    EXPECT_EQ(plan2->op_type, LogicalOpType::PROJECT);
    EXPECT_EQ(plan2->projections.size(), 1u);
    EXPECT_EQ(plan2->projections[0]->name, "id");
}

// 模式 2: SELECT * FROM table WHERE col > 10
// 期望计划树：
//   FILTER(age > 18)
//     SCAN(customer)
TEST(SQLParser, SelectWithWhere) {
    auto plan = parse_ok("SELECT id FROM customer WHERE age > 18");
    ASSERT_NE(plan, nullptr);
    // root: PROJECT(id)
    EXPECT_EQ(plan->op_type, LogicalOpType::PROJECT);
    ASSERT_EQ(plan->children.size(), 1u);

    // child: FILTER(age > 18)
    const auto& filter = plan->children[0];
    EXPECT_EQ(filter->op_type, LogicalOpType::FILTER);
    ASSERT_NE(filter->predicate, nullptr);
    EXPECT_EQ(filter->predicate->kind, Expr::BINARY_OP);
    EXPECT_EQ(filter->predicate->str_val, ">");
    ASSERT_EQ(filter->children.size(), 1u);

    // grandchild: SCAN(customer)
    const auto& scan = filter->children[0];
    EXPECT_EQ(scan->op_type, LogicalOpType::SCAN);
    EXPECT_EQ(scan->table_name, "customer");

    // WHERE 条件左 = age 列引用，右 = 18 字面量
    ASSERT_EQ(filter->predicate->children.size(), 2u);
    EXPECT_EQ(filter->predicate->children[0]->kind, Expr::COLUMN_REF);
    EXPECT_EQ(filter->predicate->children[0]->name, "age");
    EXPECT_EQ(filter->predicate->children[1]->kind, Expr::LITERAL_INT);
    EXPECT_EQ(filter->predicate->children[1]->int_val, 18);
}

// 模式 3: SELECT col, SUM(col2) FROM table GROUP BY col
// 期望计划树：
//   AGGREGATE(group_by=[name], aggs=[SUM(age)])
//     SCAN(customer)
TEST(SQLParser, SelectWithGroupBy) {
    auto plan = parse_ok("SELECT name, SUM(age) FROM customer GROUP BY name");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::AGGREGATE);
    ASSERT_EQ(plan->children.size(), 1u);

    // child: SCAN
    EXPECT_EQ(plan->children[0]->op_type, LogicalOpType::SCAN);
    EXPECT_EQ(plan->children[0]->table_name, "customer");

    // group_by = [name]
    ASSERT_EQ(plan->group_by.size(), 1u);
    EXPECT_EQ(plan->group_by[0]->kind, Expr::COLUMN_REF);
    EXPECT_EQ(plan->group_by[0]->name, "name");

    // aggregates = [SUM(age)]
    ASSERT_EQ(plan->aggregates.size(), 1u);
    EXPECT_EQ(plan->aggregates[0]->kind, Expr::FUNC_CALL);
    EXPECT_EQ(plan->aggregates[0]->name, "SUM");
    ASSERT_EQ(plan->aggregates[0]->children.size(), 1u);
    EXPECT_EQ(plan->aggregates[0]->children[0]->kind, Expr::COLUMN_REF);
    EXPECT_EQ(plan->aggregates[0]->children[0]->name, "age");
}

// 模式 4: SELECT * FROM t1 JOIN t2 ON t1.id = t2.id
// 期望计划树：
//   JOIN(inner, on=(t1.id = t2.id))
//     SCAN(t1)
//     SCAN(t2)
TEST(SQLParser, SelectWithJoin) {
    auto plan = parse_ok("SELECT * FROM t1 JOIN t2 ON t1.id = t2.id");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::JOIN);
    EXPECT_EQ(plan->join_type, "inner");
    ASSERT_EQ(plan->children.size(), 2u);

    // 左子树：SCAN(t1)
    EXPECT_EQ(plan->children[0]->op_type, LogicalOpType::SCAN);
    EXPECT_EQ(plan->children[0]->table_name, "t1");

    // 右子树：SCAN(t2)
    EXPECT_EQ(plan->children[1]->op_type, LogicalOpType::SCAN);
    EXPECT_EQ(plan->children[1]->table_name, "t2");

    // 连接条件：t1.id = t2.id
    ASSERT_NE(plan->join_cond, nullptr);
    EXPECT_EQ(plan->join_cond->kind, Expr::BINARY_OP);
    EXPECT_EQ(plan->join_cond->str_val, "=");
    ASSERT_EQ(plan->join_cond->children.size(), 2u);
    EXPECT_EQ(plan->join_cond->children[0]->name, "t1.id");
    EXPECT_EQ(plan->join_cond->children[1]->name, "t2.id");
}

// 模式 5: SELECT * FROM table
// 期望计划树：
//   SCAN(customer)   （SELECT * 不产生 PROJECT）
TEST(SQLParser, SelectStar) {
    auto plan = parse_ok("SELECT * FROM customer");
    ASSERT_NE(plan, nullptr);
    // SELECT * 直接返回 SCAN，不需要 PROJECT
    EXPECT_EQ(plan->op_type, LogicalOpType::SCAN);
    EXPECT_EQ(plan->table_name, "customer");
    EXPECT_EQ(plan->children.size(), 0u);
}

// ===================== 扩展测试：关键字大小写 / 复合条件 / 错误处理 =====================

// 关键字大小写不敏感：select 和 SELECT 都应能解析
TEST(SQLParser, KeywordCaseInsensitive) {
    auto plan = parse_ok("select id from customer");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::PROJECT);

    auto plan2 = parse_ok("SeLeCt * FrOm customer");
    ASSERT_NE(plan2, nullptr);
    EXPECT_EQ(plan2->op_type, LogicalOpType::SCAN);
}

// 复合 WHERE 条件：AND / OR / 比较运算符优先级
TEST(SQLParser, CompoundPredicate) {
    auto plan = parse_ok("SELECT id FROM t WHERE a > 1 AND b < 2");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::PROJECT);
    const auto& filter = plan->children[0];
    EXPECT_EQ(filter->op_type, LogicalOpType::FILTER);
    // 顶层谓词是 AND
    EXPECT_EQ(filter->predicate->str_val, "AND");
    ASSERT_EQ(filter->predicate->children.size(), 2u);
    // 左操作数 a > 1
    EXPECT_EQ(filter->predicate->children[0]->str_val, ">");
    // 右操作数 b < 2
    EXPECT_EQ(filter->predicate->children[1]->str_val, "<");
}

// 字符串字面量
TEST(SQLParser, StringLiteral) {
    auto plan = parse_ok("SELECT id FROM t WHERE name = 'alice'");
    const auto& filter = plan->children[0];
    EXPECT_EQ(filter->predicate->str_val, "=");
    EXPECT_EQ(filter->predicate->children[1]->kind, Expr::LITERAL_STRING);
    EXPECT_EQ(filter->predicate->children[1]->str_val, "alice");
}

// 浮点字面量
TEST(SQLParser, FloatLiteral) {
    auto plan = parse_ok("SELECT id FROM t WHERE price > 99.5");
    const auto& filter = plan->children[0];
    EXPECT_EQ(filter->predicate->children[1]->kind, Expr::LITERAL_FLOAT);
    EXPECT_DOUBLE_EQ(filter->predicate->children[1]->float_val, 99.5);
}

// INNER JOIN / LEFT JOIN 关键字
TEST(SQLParser, JoinTypes) {
    auto p1 = parse_ok("SELECT * FROM a INNER JOIN b ON a.id = b.id");
    EXPECT_EQ(p1->join_type, "inner");

    auto p2 = parse_ok("SELECT * FROM a LEFT JOIN b ON a.id = b.id");
    EXPECT_EQ(p2->join_type, "left");

    auto p3 = parse_ok("SELECT * FROM a LEFT OUTER JOIN b ON a.id = b.id");
    EXPECT_EQ(p3->join_type, "left");
}

// 多列 GROUP BY
TEST(SQLParser, MultipleGroupBy) {
    auto plan = parse_ok("SELECT a, b, SUM(c) FROM t GROUP BY a, b");
    EXPECT_EQ(plan->op_type, LogicalOpType::AGGREGATE);
    ASSERT_EQ(plan->group_by.size(), 2u);
    EXPECT_EQ(plan->group_by[0]->name, "a");
    EXPECT_EQ(plan->group_by[1]->name, "b");
    ASSERT_EQ(plan->aggregates.size(), 1u);
    EXPECT_EQ(plan->aggregates[0]->name, "SUM");
}

// ORDER BY + LIMIT
TEST(SQLParser, OrderByLimit) {
    auto plan = parse_ok("SELECT * FROM t ORDER BY id LIMIT 10");
    ASSERT_NE(plan, nullptr);
    // root: LIMIT(10)
    EXPECT_EQ(plan->op_type, LogicalOpType::LIMIT);
    EXPECT_EQ(plan->limit, 10);
    ASSERT_EQ(plan->children.size(), 1u);
    // child: SORT
    EXPECT_EQ(plan->children[0]->op_type, LogicalOpType::SORT);
    ASSERT_EQ(plan->children[0]->sort_keys.size(), 1u);
    EXPECT_EQ(plan->children[0]->sort_keys[0]->name, "id");
}

// 算术表达式 + 优先级
TEST(SQLParser, ArithmeticExpression) {
    auto plan = parse_ok("SELECT a + b * c FROM t");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::PROJECT);
    ASSERT_EQ(plan->projections.size(), 1u);
    // 顶层是 +，右操作数是 * (b * c)
    const auto& expr = plan->projections[0];
    EXPECT_EQ(expr->str_val, "+");
    EXPECT_EQ(expr->children[1]->str_val, "*");
}

// 嵌套 JOIN（三表）
TEST(SQLParser, ChainedJoin) {
    auto plan = parse_ok(
        "SELECT * FROM a JOIN b ON a.id = b.id JOIN c ON b.id = c.id");
    ASSERT_NE(plan, nullptr);
    // root: JOIN (a join b) join c
    EXPECT_EQ(plan->op_type, LogicalOpType::JOIN);
    EXPECT_EQ(plan->children[1]->table_name, "c");
    // 左子树也是 JOIN
    EXPECT_EQ(plan->children[0]->op_type, LogicalOpType::JOIN);
}

// 末尾分号
TEST(SQLParser, TrailingSemicolon) {
    auto plan = parse_ok("SELECT id FROM t;");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->op_type, LogicalOpType::PROJECT);
}

// ===================== 错误处理测试 =====================

// 缺少 FROM 应抛异常
TEST(SQLParser, ErrorMissingFrom) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("SELECT id"), std::runtime_error);
}

// 无效 token 应抛异常
TEST(SQLParser, ErrorInvalidToken) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("SELECT id FROM t@"), std::runtime_error);
}

// 未闭合字符串应抛异常
TEST(SQLParser, ErrorUnterminatedString) {
    SQLParser parser;
    EXPECT_THROW(parser.parse("SELECT id FROM t WHERE name = 'alice"),
                 std::runtime_error);
}

// 错误信息包含位置
TEST(SQLParser, ErrorMessageContainsPosition) {
    SQLParser parser;
    try {
        parser.parse("SELECT id");
        FAIL() << "Expected runtime_error";
    } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        // 错误信息应包含 "position"
        EXPECT_NE(msg.find("position"), std::string::npos);
    }
}

// ===================== to_string 调试输出测试 =====================

TEST(SQLParser, PlanToString) {
    auto plan = parse_ok("SELECT id FROM customer WHERE age > 18");
    std::string s = plan->to_string();
    // 应包含关键算子名
    EXPECT_NE(s.find("PROJECT"), std::string::npos);
    EXPECT_NE(s.find("FILTER"), std::string::npos);
    EXPECT_NE(s.find("SCAN"), std::string::npos);
    EXPECT_NE(s.find("customer"), std::string::npos);
}

}  // namespace lightningdb
