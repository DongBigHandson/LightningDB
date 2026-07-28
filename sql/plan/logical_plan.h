#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "storage/table/table.h"  // InsertValue 定义在 storage 层

namespace lightningdb {

// 逻辑算子类型：对应查询计划树中的节点种类
enum class LogicalOpType {
    SCAN,         // 表扫描：读取一张表的数据
    FILTER,       // 过滤：按 WHERE 条件筛选行
    PROJECT,      // 投影：选择部分列 / 计算表达式
    AGGREGATE,    // 聚合：GROUP BY + 聚合函数
    JOIN,         // 连接：JOIN 两张表
    SORT,         // 排序：ORDER BY
    LIMIT,        // 限制行数：LIMIT n
    CREATE_TABLE, // 建表：CREATE TABLE name (col TYPE, ...)
    INSERT        // 插入：INSERT INTO name VALUES (...), (...)
};

// 返回逻辑算子类型的可读名称（用于 to_string / 调试）
inline const char* logical_op_name(LogicalOpType t) {
    switch (t) {
        case LogicalOpType::SCAN:         return "SCAN";
        case LogicalOpType::FILTER:       return "FILTER";
        case LogicalOpType::PROJECT:      return "PROJECT";
        case LogicalOpType::AGGREGATE:    return "AGGREGATE";
        case LogicalOpType::JOIN:         return "JOIN";
        case LogicalOpType::SORT:         return "SORT";
        case LogicalOpType::LIMIT:        return "LIMIT";
        case LogicalOpType::CREATE_TABLE: return "CREATE_TABLE";
        case LogicalOpType::INSERT:       return "INSERT";
    }
    return "UNKNOWN";
}

// CREATE TABLE 语句的列定义（与 storage/table/schema.h 中的 ColumnDef 区分：
// 这里 type 用字符串保留 SQL 原始文本，由执行器转成 TypeId）
struct CreateTableColumnDef {
    std::string name;
    std::string type;  // "INT" / "BIGINT" / "FLOAT" / "DOUBLE" / "VARCHAR"
};

// CREATE TABLE 语句模型：表名 + 列定义列表
struct CreateTableModel {
    std::string table_name;
    std::vector<CreateTableColumnDef> columns;
};

// INSERT 语句模型：表名 + 多行待插入值（每行一个 InsertValue 列表）
struct InsertModel {
    std::string table_name;
    std::vector<std::vector<InsertValue>> rows;  // 多行，每行多列
};

// 表达式节点：构成 WHERE 条件、投影列、聚合参数的 AST
// 支持：列引用、整型/浮点/字符串字面量、二元运算、函数调用、星号
struct Expr {
    enum Kind {
        COLUMN_REF,     // 列引用，name 存列名（可含表前缀如 t1.id）
        LITERAL_INT,    // 整型字面量，int_val 存值
        LITERAL_FLOAT,  // 浮点字面量，float_val 存值
        LITERAL_STRING, // 字符串字面量，str_val 存值
        BINARY_OP,      // 二元运算，str_val 存运算符（=, !=, <, >, <=, >=, +, -, *, /, AND, OR）
        FUNC_CALL,      // 函数调用，name 存函数名（SUM/COUNT/AVG/MIN/MAX），children 存参数
        STAR            // 星号 *（用于 SELECT * 或 COUNT(*)）
    } kind;

    std::string name;            // COLUMN_REF: 列名; FUNC_CALL: 函数名; STAR: "*"
    int64_t int_val = 0;         // LITERAL_INT
    double float_val = 0.0;      // LITERAL_FLOAT
    std::string str_val;         // LITERAL_STRING / BINARY_OP 运算符
    std::vector<std::unique_ptr<Expr>> children;  // BINARY_OP / FUNC_CALL 的子表达式

    explicit Expr(Kind k) : kind(k) {}

    // 序列化为可读字符串（用于调试和测试断言）
    std::string to_string() const;

    // 深拷贝（Executor 复制计划中的表达式时使用，因为 LogicalPlanNode 是 const 引用）
    std::unique_ptr<Expr> clone() const;
};

// 逻辑计划节点：查询计划树的一个节点
// 树结构：children 存子节点（如 PROJECT 的 child 是 FILTER，FILTER 的 child 是 SCAN）
struct LogicalPlanNode {
    LogicalOpType op_type = LogicalOpType::SCAN;

    // SCAN 字段
    std::string table_name;           // SCAN: 要扫描的表名

    // FILTER 字段
    std::unique_ptr<Expr> predicate;  // FILTER: WHERE 谓词

    // PROJECT 字段
    std::vector<std::unique_ptr<Expr>> projections;  // PROJECT: 投影列表达式

    // AGGREGATE 字段
    std::vector<std::unique_ptr<Expr>> group_by;     // AGGREGATE: GROUP BY 列
    std::vector<std::unique_ptr<Expr>> aggregates;   // AGGREGATE: 聚合函数表达式

    // JOIN 字段
    std::string join_type;            // JOIN: "inner" / "left"
    std::unique_ptr<Expr> join_cond;  // JOIN: ON 连接条件

    // SORT 字段
    std::vector<std::unique_ptr<Expr>> sort_keys;  // SORT: 排序键

    // LIMIT 字段
    int64_t limit = -1;               // LIMIT: 行数上限，-1 表示无限制

    // CREATE_TABLE 字段
    CreateTableModel create_table;    // CREATE_TABLE: 表名 + 列定义

    // INSERT 字段
    InsertModel insert;               // INSERT: 表名 + 多行待插入值

    // 子节点（children[0] 是输入，JOIN 时 children[0]=左、children[1]=右）
    std::vector<std::unique_ptr<LogicalPlanNode>> children;

    LogicalPlanNode() = default;
    explicit LogicalPlanNode(LogicalOpType t) : op_type(t) {}

    // 序列化为带缩进的可读树形结构（用于调试）
    std::string to_string(int indent = 0) const;
};

}  // namespace lightningdb
