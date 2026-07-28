#include "sql/plan/logical_plan.h"

#include <sstream>

namespace lightningdb {

// Expr::to_string —— 把表达式 AST 转成可读的中缀形式
// 例：(age > 18)、SUM(age)、t1.id = t2.id、'hello'、42、3.14
std::string Expr::to_string() const {
    switch (kind) {
        case COLUMN_REF:
            return name;
        case LITERAL_INT:
            return std::to_string(int_val);
        case LITERAL_FLOAT: {
            // 浮点用流输出，保留可读精度
            std::ostringstream os;
            os << float_val;
            return os.str();
        }
        case LITERAL_STRING:
            return "'" + str_val + "'";
        case STAR:
            return "*";
        case BINARY_OP: {
            // 二元运算：(left op right)
            std::string lhs = children.empty() ? "<empty>" : children[0]->to_string();
            std::string rhs = (children.size() < 2) ? "<empty>" : children[1]->to_string();
            return "(" + lhs + " " + str_val + " " + rhs + ")";
        }
        case FUNC_CALL: {
            // 函数调用：name(arg1, arg2, ...)
            std::string result = name + "(";
            for (size_t i = 0; i < children.size(); i++) {
                if (i > 0) result += ", ";
                result += children[i]->to_string();
            }
            result += ")";
            return result;
        }
    }
    return "<unknown>";
}

// Expr::clone —— 深拷贝表达式 AST（含所有子表达式）
std::unique_ptr<Expr> Expr::clone() const {
    auto c = std::make_unique<Expr>(kind);
    c->name = name;
    c->int_val = int_val;
    c->float_val = float_val;
    c->str_val = str_val;
    for (const auto& child : children) {
        c->children.push_back(child->clone());
    }
    return c;
}

// LogicalPlanNode::to_string —— 把计划树转成带缩进的树形文本
// 例：
//   PROJECT(id)
//     FILTER(age > 18)
//       SCAN(customer)
std::string LogicalPlanNode::to_string(int indent) const {
    std::string pad(indent * 2, ' ');
    std::ostringstream os;
    os << pad << logical_op_name(op_type);

    // 按节点类型输出关键字段
    switch (op_type) {
        case LogicalOpType::SCAN:
            os << "(" << table_name << ")";
            break;
        case LogicalOpType::FILTER:
            os << "(" << (predicate ? predicate->to_string() : "<no-predicate>") << ")";
            break;
        case LogicalOpType::PROJECT: {
            os << "(";
            for (size_t i = 0; i < projections.size(); i++) {
                if (i > 0) os << ", ";
                os << projections[i]->to_string();
            }
            os << ")";
            break;
        }
        case LogicalOpType::AGGREGATE: {
            os << "(group_by=[";
            for (size_t i = 0; i < group_by.size(); i++) {
                if (i > 0) os << ", ";
                os << group_by[i]->to_string();
            }
            os << "], aggs=[";
            for (size_t i = 0; i < aggregates.size(); i++) {
                if (i > 0) os << ", ";
                os << aggregates[i]->to_string();
            }
            os << "])";
            break;
        }
        case LogicalOpType::JOIN:
            os << "(" << (join_type.empty() ? "inner" : join_type)
               << ", on=" << (join_cond ? join_cond->to_string() : "<no-cond>") << ")";
            break;
        case LogicalOpType::SORT: {
            os << "([";
            for (size_t i = 0; i < sort_keys.size(); i++) {
                if (i > 0) os << ", ";
                os << sort_keys[i]->to_string();
            }
            os << "])";
            break;
        }
        case LogicalOpType::LIMIT:
            os << "(" << limit << ")";
            break;
        case LogicalOpType::CREATE_TABLE: {
            os << "(" << create_table.table_name << ") [";
            for (size_t i = 0; i < create_table.columns.size(); i++) {
                if (i > 0) os << ", ";
                os << create_table.columns[i].name << " "
                   << create_table.columns[i].type;
            }
            os << "]";
            break;
        }
        case LogicalOpType::INSERT: {
            os << "(" << insert.table_name << ") " << insert.rows.size() << " rows";
            break;
        }
    }
    os << "\n";

    // 递归输出子节点（增加缩进）
    for (const auto& child : children) {
        os << child->to_string(indent + 1);
    }
    return os.str();
}

}  // namespace lightningdb
