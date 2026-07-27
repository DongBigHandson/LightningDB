#include "executor/expr/expr.h"

#include <sstream>
#include <stdexcept>
#include "storage/column/column.h"

namespace lightningdb {

namespace {

// 判断字符串是否为比较运算符
bool is_comparison_op(const std::string& op) {
    return op == "=" || op == "==" || op == "!=" || op == "<>" ||
           op == "<" || op == ">" || op == "<=" || op == ">=";
}

// 判断字符串是否为算术运算符
bool is_arithmetic_op(const std::string& op) {
    return op == "+" || op == "-" || op == "*" || op == "/";
}

// 模板化比较：l op r
template <typename T>
bool apply_compare(T l, T r, const std::string& op) {
    if (op == "=" || op == "==") return l == r;
    if (op == "!=" || op == "<>") return l != r;
    if (op == "<")  return l < r;
    if (op == ">")  return l > r;
    if (op == "<=") return l <= r;
    if (op == ">=") return l >= r;
    throw std::runtime_error("unknown comparison operator: " + op);
}

// 从列读取 int64（按列类型转换）
int64_t column_as_int(const Column* col, size_t row) {
    switch (col->type()) {
        case TypeId::INT32:  return static_cast<const Int32Column*>(col)->get(row);
        case TypeId::INT64:  return static_cast<const Int64Column*>(col)->get(row);
        case TypeId::FLOAT:  return static_cast<int64_t>(static_cast<const FloatColumn*>(col)->get(row));
        case TypeId::DOUBLE: return static_cast<int64_t>(static_cast<const DoubleColumn*>(col)->get(row));
        case TypeId::STRING:
            throw std::runtime_error("cannot evaluate STRING column as integer");
    }
    throw std::runtime_error("column_as_int: unknown type");
}

// 从列读取 double（按列类型转换）
double column_as_double(const Column* col, size_t row) {
    switch (col->type()) {
        case TypeId::INT32:  return static_cast<const Int32Column*>(col)->get(row);
        case TypeId::INT64:  return static_cast<const Int64Column*>(col)->get(row);
        case TypeId::FLOAT:  return static_cast<const FloatColumn*>(col)->get(row);
        case TypeId::DOUBLE: return static_cast<const DoubleColumn*>(col)->get(row);
        case TypeId::STRING:
            throw std::runtime_error("cannot evaluate STRING column as float");
    }
    throw std::runtime_error("column_as_double: unknown type");
}

// 判断表达式是否为"整型操作数"：LITERAL_INT 或指向整型列的 COLUMN_REF。
// 用于比较运算时决定走 int 路径还是 double 路径。
bool is_int_operand(const Expr& e, const Schema& schema) {
    if (e.kind == Expr::LITERAL_INT) return true;
    if (e.kind == Expr::LITERAL_FLOAT) return false;
    if (e.kind == Expr::COLUMN_REF) {
        int idx = find_column_in_schema(schema, e.name);
        if (idx < 0) {
            throw std::runtime_error("column not found: " + e.name);
        }
        TypeId t = schema.column(idx).type;
        return t == TypeId::INT32 || t == TypeId::INT64;
    }
    // 复杂表达式保守当作非整型，走 double 比较
    return false;
}

}  // namespace

// 剥离表前缀：取最后一个 '.' 之后的部分
std::string strip_table_prefix(const std::string& name) {
    auto pos = name.find('.');
    return (pos == std::string::npos) ? name : name.substr(pos + 1);
}

int find_column_in_schema(const Schema& schema, const std::string& name) {
    return schema.find_column(strip_table_prefix(name));
}

std::string expr_to_name(const Expr& expr) {
    if (expr.kind == Expr::COLUMN_REF) {
        return strip_table_prefix(expr.name);
    }
    return expr.to_string();
}

// -------------------- 标量求值 --------------------

int64_t ExprEvaluator::eval_int(const Expr& expr, const EvalContext& ctx) {
    switch (expr.kind) {
        case Expr::LITERAL_INT:
            return expr.int_val;
        case Expr::LITERAL_FLOAT:
            return static_cast<int64_t>(expr.float_val);
        case Expr::COLUMN_REF: {
            int idx = find_column_in_schema(ctx.batch->schema, expr.name);
            if (idx < 0) {
                throw std::runtime_error("column not found: " + expr.name);
            }
            return column_as_int(ctx.batch->columns[idx], ctx.row_idx);
        }
        case Expr::BINARY_OP: {
            const std::string& op = expr.str_val;
            if (is_comparison_op(op) || op == "AND" || op == "OR") {
                return eval_bool(expr, ctx) ? 1 : 0;
            }
            if (is_arithmetic_op(op)) {
                int64_t l = eval_int(*expr.children[0], ctx);
                int64_t r = eval_int(*expr.children[1], ctx);
                if (op == "+") return l + r;
                if (op == "-") return l - r;
                if (op == "*") return l * r;
                if (op == "/") {
                    if (r == 0) throw std::runtime_error("division by zero");
                    return l / r;
                }
            }
            throw std::runtime_error("eval_int: unknown operator: " + op);
        }
        case Expr::LITERAL_STRING:
            throw std::runtime_error("cannot evaluate STRING literal as integer");
        case Expr::STAR:
            throw std::runtime_error("eval_int: STAR not supported");
        case Expr::FUNC_CALL:
            throw std::runtime_error("aggregate functions not supported in M4");
    }
    throw std::runtime_error("eval_int: unknown expr kind");
}

double ExprEvaluator::eval_float(const Expr& expr, const EvalContext& ctx) {
    switch (expr.kind) {
        case Expr::LITERAL_FLOAT:
            return expr.float_val;
        case Expr::LITERAL_INT:
            return static_cast<double>(expr.int_val);
        case Expr::COLUMN_REF: {
            int idx = find_column_in_schema(ctx.batch->schema, expr.name);
            if (idx < 0) {
                throw std::runtime_error("column not found: " + expr.name);
            }
            return column_as_double(ctx.batch->columns[idx], ctx.row_idx);
        }
        case Expr::BINARY_OP: {
            const std::string& op = expr.str_val;
            if (is_comparison_op(op) || op == "AND" || op == "OR") {
                return eval_bool(expr, ctx) ? 1.0 : 0.0;
            }
            if (is_arithmetic_op(op)) {
                double l = eval_float(*expr.children[0], ctx);
                double r = eval_float(*expr.children[1], ctx);
                if (op == "+") return l + r;
                if (op == "-") return l - r;
                if (op == "*") return l * r;
                if (op == "/") {
                    if (r == 0.0) throw std::runtime_error("division by zero");
                    return l / r;
                }
            }
            throw std::runtime_error("eval_float: unknown operator: " + op);
        }
        case Expr::LITERAL_STRING:
            throw std::runtime_error("cannot evaluate STRING literal as float");
        case Expr::STAR:
            throw std::runtime_error("eval_float: STAR not supported");
        case Expr::FUNC_CALL:
            throw std::runtime_error("aggregate functions not supported in M4");
    }
    throw std::runtime_error("eval_float: unknown expr kind");
}

std::string ExprEvaluator::eval_string(const Expr& expr, const EvalContext& ctx) {
    switch (expr.kind) {
        case Expr::LITERAL_STRING:
            return expr.str_val;
        case Expr::COLUMN_REF: {
            int idx = find_column_in_schema(ctx.batch->schema, expr.name);
            if (idx < 0) {
                throw std::runtime_error("column not found: " + expr.name);
            }
            const Column* col = ctx.batch->columns[idx];
            if (col->type() != TypeId::STRING) {
                throw std::runtime_error("eval_string: column is not STRING type");
            }
            return static_cast<const StringColumn*>(col)->get_value(ctx.row_idx);
        }
        case Expr::LITERAL_INT:
            return std::to_string(expr.int_val);
        case Expr::LITERAL_FLOAT: {
            std::ostringstream os;
            os << expr.float_val;
            return os.str();
        }
        case Expr::BINARY_OP:
        case Expr::STAR:
        case Expr::FUNC_CALL:
            throw std::runtime_error("eval_string: unsupported expr kind");
    }
    throw std::runtime_error("eval_string: unknown expr kind");
}

bool ExprEvaluator::eval_bool(const Expr& expr, const EvalContext& ctx) {
    switch (expr.kind) {
        case Expr::BINARY_OP: {
            const std::string& op = expr.str_val;
            if (op == "AND") {
                return eval_bool(*expr.children[0], ctx) && eval_bool(*expr.children[1], ctx);
            }
            if (op == "OR") {
                return eval_bool(*expr.children[0], ctx) || eval_bool(*expr.children[1], ctx);
            }
            if (is_comparison_op(op)) {
                const Schema& schema = ctx.batch->schema;
                if (is_int_operand(*expr.children[0], schema) &&
                    is_int_operand(*expr.children[1], schema)) {
                    int64_t l = eval_int(*expr.children[0], ctx);
                    int64_t r = eval_int(*expr.children[1], ctx);
                    return apply_compare(l, r, op);
                }
                double l = eval_float(*expr.children[0], ctx);
                double r = eval_float(*expr.children[1], ctx);
                return apply_compare(l, r, op);
            }
            // 算术运算结果作为布尔：非零为真
            return eval_int(expr, ctx) != 0;
        }
        case Expr::LITERAL_INT:
            return expr.int_val != 0;
        case Expr::LITERAL_FLOAT:
            return expr.float_val != 0.0;
        case Expr::COLUMN_REF:
            // 列作为布尔：取 int 值判断非零
            return eval_int(expr, ctx) != 0;
        case Expr::LITERAL_STRING:
            throw std::runtime_error("cannot evaluate STRING literal as bool");
        case Expr::STAR:
            throw std::runtime_error("eval_bool: STAR not supported");
        case Expr::FUNC_CALL:
            throw std::runtime_error("aggregate functions not supported in M4");
    }
    throw std::runtime_error("eval_bool: unknown expr kind");
}

std::vector<bool> ExprEvaluator::eval_filter(const Expr& expr, const Batch& batch) {
    std::vector<bool> mask(batch.num_rows);
    EvalContext ctx(&batch, 0);
    for (size_t i = 0; i < batch.num_rows; i++) {
        ctx.row_idx = i;
        mask[i] = eval_bool(expr, ctx);
    }
    return mask;
}

// -------------------- 类型推断 --------------------

TypeId ExprEvaluator::infer_type(const Expr& expr, const Schema& schema) {
    switch (expr.kind) {
        case Expr::LITERAL_INT:
            return TypeId::INT64;
        case Expr::LITERAL_FLOAT:
            return TypeId::DOUBLE;
        case Expr::LITERAL_STRING:
            return TypeId::STRING;
        case Expr::COLUMN_REF: {
            int idx = find_column_in_schema(schema, expr.name);
            if (idx < 0) {
                throw std::runtime_error("column not found: " + expr.name);
            }
            return schema.column(idx).type;
        }
        case Expr::BINARY_OP: {
            const std::string& op = expr.str_val;
            // 比较和逻辑运算结果是布尔，用 INT64 表示
            if (is_comparison_op(op) || op == "AND" || op == "OR") {
                return TypeId::INT64;
            }
            // 算术：除法结果为 DOUBLE；其余若两个操作数都整型则为 INT64，否则 DOUBLE
            if (op == "/") {
                return TypeId::DOUBLE;
            }
            TypeId lt = infer_type(*expr.children[0], schema);
            TypeId rt = infer_type(*expr.children[1], schema);
            bool both_int = (lt == TypeId::INT32 || lt == TypeId::INT64) &&
                            (rt == TypeId::INT32 || rt == TypeId::INT64);
            return both_int ? TypeId::INT64 : TypeId::DOUBLE;
        }
        case Expr::STAR:
            throw std::runtime_error("infer_type: STAR not supported in projection");
        case Expr::FUNC_CALL:
            throw std::runtime_error("aggregate functions not supported in M4");
    }
    throw std::runtime_error("infer_type: unknown expr kind");
}

}  // namespace lightningdb
