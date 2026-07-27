#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "executor/operator/operator.h"
#include "sql/plan/logical_plan.h"
#include "storage/table/schema.h"

namespace lightningdb {

// 表达式求值上下文：当前 batch + 当前行号
struct EvalContext {
    const Batch* batch;
    size_t row_idx;
    EvalContext(const Batch* b, size_t r) : batch(b), row_idx(r) {}
};

// 表达式求值器。M4 阶段实现标量逐行求值，向量化求值留到 M5。
//
// 支持的 Expr 类型：
//   COLUMN_REF      从 batch 取列（支持 "table.col" 前缀，自动剥离）
//   LITERAL_INT     整数字面量
//   LITERAL_FLOAT   浮点字面量
//   LITERAL_STRING  字符串字面量
//   BINARY_OP       算术（+ - * /）、比较（= != <> < > <= >=）、逻辑（AND OR）
//   FUNC_CALL       M4 不支持（聚合留到 M8）
class ExprEvaluator {
public:
    // 标量求值（单行）
    static int64_t eval_int(const Expr& expr, const EvalContext& ctx);
    static double eval_float(const Expr& expr, const EvalContext& ctx);
    static std::string eval_string(const Expr& expr, const EvalContext& ctx);
    static bool eval_bool(const Expr& expr, const EvalContext& ctx);

    // 求值 filter：返回每行是否通过过滤（逐行调用 eval_bool）
    static std::vector<bool> eval_filter(const Expr& expr, const Batch& batch);

    // 推断表达式结果类型（用于 Project 输出 schema 推断）
    static TypeId infer_type(const Expr& expr, const Schema& schema);
};

// 生成投影列的列名（COLUMN_REF 取列名，其余取 to_string）
std::string expr_to_name(const Expr& expr);

// 剥离表前缀："t1.id" → "id"；"id" → "id"
std::string strip_table_prefix(const std::string& name);

// 在 schema 中查找列（自动剥离表前缀），找不到返回 -1
int find_column_in_schema(const Schema& schema, const std::string& name);

}  // namespace lightningdb
