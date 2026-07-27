#include "executor/project/project_operator.h"

#include <stdexcept>
#include "executor/expr/expr.h"
#include "storage/column/column.h"

namespace lightningdb {

ProjectOperator::ProjectOperator(std::unique_ptr<Operator> child,
                                 std::vector<std::unique_ptr<Expr>> projections,
                                 Schema output_schema)
    : child_(std::move(child)),
      projections_(std::move(projections)),
      output_schema_(std::move(output_schema)) {}

Batch ProjectOperator::next() {
    Batch input = child_->next();
    if (input.empty()) {
        return Batch();  // child 结束
    }
    const size_t n = input.num_rows;
    EvalContext ctx(&input, 0);

    std::vector<Column*> col_ptrs;
    std::vector<std::unique_ptr<Column>> owned;
    col_ptrs.reserve(projections_.size());
    owned.reserve(projections_.size());

    for (const auto& proj : projections_) {
        std::unique_ptr<Column> col;

        switch (proj->kind) {
            case Expr::COLUMN_REF: {
                // 列引用：克隆对应列（拷贝所有行，保证 batch 自洽）
                int idx = input.schema.find_column(strip_table_prefix(proj->name));
                if (idx < 0) {
                    throw std::runtime_error("Project: column not found: " + proj->name);
                }
                col = input.columns[idx]->clone();
                break;
            }
            case Expr::LITERAL_INT: {
                auto c = std::make_unique<Int64Column>();
                c->reserve(n);
                for (size_t i = 0; i < n; i++) c->append(proj->int_val);
                col = std::move(c);
                break;
            }
            case Expr::LITERAL_FLOAT: {
                auto c = std::make_unique<DoubleColumn>();
                c->reserve(n);
                for (size_t i = 0; i < n; i++) c->append(proj->float_val);
                col = std::move(c);
                break;
            }
            case Expr::LITERAL_STRING: {
                auto c = std::make_unique<StringColumn>();
                c->reserve(n);
                for (size_t i = 0; i < n; i++) c->append(proj->str_val);
                col = std::move(c);
                break;
            }
            case Expr::BINARY_OP: {
                // 计算表达式：逐行求值
                TypeId t = ExprEvaluator::infer_type(*proj, input.schema);
                switch (t) {
                    case TypeId::INT64: {
                        auto c = std::make_unique<Int64Column>();
                        c->reserve(n);
                        for (size_t i = 0; i < n; i++) {
                            ctx.row_idx = i;
                            c->append(ExprEvaluator::eval_int(*proj, ctx));
                        }
                        col = std::move(c);
                        break;
                    }
                    case TypeId::DOUBLE: {
                        auto c = std::make_unique<DoubleColumn>();
                        c->reserve(n);
                        for (size_t i = 0; i < n; i++) {
                            ctx.row_idx = i;
                            c->append(ExprEvaluator::eval_float(*proj, ctx));
                        }
                        col = std::move(c);
                        break;
                    }
                    default:
                        throw std::runtime_error(
                            "Project: unsupported projection result type");
                }
                break;
            }
            case Expr::STAR:
                throw std::runtime_error("Project: SELECT * should not reach ProjectOperator");
            case Expr::FUNC_CALL:
                throw std::runtime_error("Project: aggregate functions not supported in M4");
        }

        col_ptrs.push_back(col.get());
        owned.push_back(std::move(col));
    }

    Batch out;
    out.num_rows = n;
    out.columns = std::move(col_ptrs);
    out.schema = output_schema_;
    out.owned = std::move(owned);
    return out;
}

void ProjectOperator::reset() {
    child_->reset();
}

}  // namespace lightningdb
