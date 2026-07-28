#pragma once

#include <memory>
#include <string>
#include <vector>
#include "sql/plan/logical_plan.h"

namespace lightningdb {

// SQL 解析器：手写递归下降 parser（tokenizer + 语法分析）
//
// 放弃 Apache Calcite + JNI 方案，改用纯 C++ 自研 parser。理由：
//   1. 无 Java/JNI/Maven 外部依赖
//   2. 无 C++↔Java JSON 序列化开销
//   3. 学习价值高，简历加分
//   4. 工程量约 500 行，可控
//
// 支持的 SQL 子集（M3）：
//   - SELECT col1, col2 FROM table
//   - SELECT * FROM table [WHERE col > 10]
//   - SELECT col, SUM(col2) FROM table GROUP BY col
//   - SELECT * FROM t1 JOIN t2 ON t1.id = t2.id
//   - SELECT * FROM table                  （SELECT 星号）
//   - 额外支持：ORDER BY、LIMIT、AND/OR、比较/算术表达式、字符串字面量
//
// 关键字大小写不敏感（SELECT 和 select 都接受）。
// 字符串字面量用单引号：'hello'。
class SQLParser {
public:
    SQLParser() = default;
    ~SQLParser() = default;

    // 解析 SQL 字符串，返回逻辑计划树的根节点。
    // 解析失败时抛出 std::runtime_error，错误信息含出错位置。
    std::unique_ptr<LogicalPlanNode> parse(const std::string& sql);

private:
    // 词法 token 类型
    struct Token {
        enum Type {
            KEYWORD,  // SELECT, FROM, WHERE, ... （大小写不敏感）
            IDENT,    // 标识符：表名/列名/函数名
            NUMBER,   // 整数或浮点数字面量
            STRING,   // 单引号字符串字面量
            OP,       // 运算符：+ - * / = < > <= >= != <>
            PUNCT,    // 标点：, ( ) .
            END       // 输入结束
        } type;
        std::string value;   // 原始文本（关键字保留原大小写，比较时再转大写）
        size_t position = 0; // 在源串中的字符偏移（错误定位用）
    };

    std::string source_;
    std::vector<Token> tokens_;
    size_t pos_ = 0;

    // ---------------- 词法分析 ----------------
    // 把 SQL 字符串切成 token 序列
    std::vector<Token> tokenize(const std::string& sql);

    // ---------------- token 访问 ----------------
    const Token& peek() const;
    Token consume();
    // 大小写不敏感匹配关键字（如 "select" 匹配 SELECT），匹配成功则消费
    bool match_keyword(const std::string& keyword);
    // 检查当前是否某个标点，不消费
    bool check_punct(char c) const;
    // 消费指定标点，不匹配则报错
    void expect_punct(char c, const std::string& context);
    // 消费指定关键字，不匹配则报错
    void expect_keyword(const std::string& keyword, const std::string& context);
    // 消费一个标识符并返回其文本
    std::string expect_ident(const std::string& context);

    // 抛出带位置信息的解析错误
    [[noreturn]] void error(const std::string& msg, size_t pos);

    // ---------------- 语法分析（递归下降） ----------------
    // 入口：解析 SELECT 语句，返回计划树根节点
    std::unique_ptr<LogicalPlanNode> parse_select();

    // 入口：解析 CREATE TABLE 语句，返回 CreateTableModel 包装的计划节点
    // 语法：CREATE TABLE name (col1 TYPE1, col2 TYPE2, ...)
    // 支持类型：INT / BIGINT / FLOAT / DOUBLE / VARCHAR
    std::unique_ptr<LogicalPlanNode> parse_create_table();

    // 入口：解析 INSERT 语句，返回 InsertModel 包装的计划节点
    // 语法：INSERT INTO name VALUES (v1, v2), (v3, v4), ...
    // 值类型：整数（NUMBER 无小数点）、浮点（NUMBER 含小数点）、字符串（单引号）
    // 暂不支持列名指定（INSERT INTO t (a,b) VALUES ...）。
    std::unique_ptr<LogicalPlanNode> parse_insert();

    // 表达式层级（优先级从低到高）：
    //   parse_expr        := OR 层
    //   parse_and         := AND 层
    //   parse_comparison  := 比较 (=, !=, <, >, <=, >=)
    //   parse_additive    := 加减 (+, -)
    //   parse_multiplicative := 乘除 (*, /)
    //   parse_unary       := 一元负号
    //   parse_primary     := 字面量 / 列引用 / 函数调用 / 括号
    std::unique_ptr<Expr> parse_expr();
    std::unique_ptr<Expr> parse_and();
    std::unique_ptr<Expr> parse_comparison();
    std::unique_ptr<Expr> parse_additive();
    std::unique_ptr<Expr> parse_multiplicative();
    std::unique_ptr<Expr> parse_unary();
    std::unique_ptr<Expr> parse_primary();

    // 解析逗号分隔的表达式列表
    std::vector<std::unique_ptr<Expr>> parse_expr_list();
};

}  // namespace lightningdb
