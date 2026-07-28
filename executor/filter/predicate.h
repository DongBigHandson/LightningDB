#pragma once

// ============================================================
// predicate.h —— 谓词解析公共工具
//
// 把 GpuFilterOperator 中的 PredicateInfo / parse_predicate /
// is_comparison_op / get_compare_value 提取为公共接口，
// 供 GpuAggOperator 的 Fused Filter+Agg 路径复用。
// ============================================================

#include <stdexcept>
#include <string>

#include "executor/expr/expr.h"
#include "gpu/kernels/filter_kernels.cuh"
#include "storage/table/schema.h"

namespace lightningdb {

// 谓词信息：从 Expr 树解析出的 <col> <op> <literal> 三元组
struct PredicateInfo {
    int col_idx;          // 谓词列在 schema 中的索引
    CompareOp op;         // 比较运算符
    bool is_float;        // literal 是否为浮点
    int64_t int_val;      // 整型 literal 值
    double float_val;     // 浮点 literal 值
};

// 判断字符串是否为比较运算符
inline bool is_comparison_op(const std::string& op) {
    return op == "=" || op == "==" || op == "!=" || op == "<>" ||
           op == "<" || op == ">" || op == "<=" || op == ">=";
}

// 从 Expr 树解析谓词。
// 支持 <col> <op> <literal> 和 <literal> <op> <col> 两种形式。
inline PredicateInfo parse_predicate(const Expr& expr, const Schema& schema) {
    if (expr.kind != Expr::BINARY_OP) {
        throw std::runtime_error(
            "GpuFilter: predicate must be a comparison, got non-BINARY_OP expr");
    }
    if (!is_comparison_op(expr.str_val)) {
        throw std::runtime_error(
            "GpuFilter: unsupported operator: " + expr.str_val);
    }
    if (expr.children.size() != 2) {
        throw std::runtime_error("GpuFilter: BINARY_OP must have 2 children");
    }

    const Expr* col_expr = nullptr;
    const Expr* lit_expr = nullptr;
    bool swapped = false;

    // 形式 1: col <op> literal
    if (expr.children[0]->kind == Expr::COLUMN_REF &&
        (expr.children[1]->kind == Expr::LITERAL_INT ||
         expr.children[1]->kind == Expr::LITERAL_FLOAT)) {
        col_expr = expr.children[0].get();
        lit_expr = expr.children[1].get();
    }
    // 形式 2: literal <op> col
    else if (expr.children[1]->kind == Expr::COLUMN_REF &&
             (expr.children[0]->kind == Expr::LITERAL_INT ||
              expr.children[0]->kind == Expr::LITERAL_FLOAT)) {
        col_expr = expr.children[1].get();
        lit_expr = expr.children[0].get();
        swapped = true;
    } else {
        throw std::runtime_error(
            "GpuFilter: predicate must be <col> <op> <literal> or <literal> <op> <col>");
    }

    // 查找列索引
    int col_idx = find_column_in_schema(schema, col_expr->name);
    if (col_idx < 0) {
        throw std::runtime_error("GpuFilter: column not found: " + col_expr->name);
    }

    // 检查列类型（必须是数值类型）
    TypeId col_type = schema.column(col_idx).type;
    if (col_type == TypeId::STRING) {
        throw std::runtime_error(
            "GpuFilter: STRING column not supported in predicate (M5 limitation)");
    }

    // 解析运算符
    CompareOp op = parse_compare_op(expr.str_val.c_str());
    if (swapped) {
        op = swap_compare_op(op);
    }

    PredicateInfo info;
    info.col_idx = col_idx;
    info.op = op;
    info.is_float = (lit_expr->kind == Expr::LITERAL_FLOAT);
    info.int_val = lit_expr->int_val;
    info.float_val = lit_expr->float_val;
    return info;
}

// 获取比较值，转换为列的类型
template<typename T>
T get_compare_value(const PredicateInfo& info) {
    if (info.is_float) {
        return static_cast<T>(info.float_val);
    }
    return static_cast<T>(info.int_val);
}

}  // namespace lightningdb
