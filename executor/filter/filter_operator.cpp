#include "executor/filter/filter_operator.h"

#include <stdexcept>
#include <vector>
#include "executor/expr/expr.h"
#include "storage/column/column.h"

namespace lightningdb {

namespace {

// 按 mask 从源列选出通过的行，生成新列（紧凑，无空洞）。
std::unique_ptr<Column> compact_column(const Column* src,
                                       const std::vector<bool>& mask,
                                       size_t passing) {
    TypeId t = src->type();
    switch (t) {
        case TypeId::INT32: {
            auto col = std::make_unique<Int32Column>();
            col->reserve(passing);
            const auto* s = static_cast<const Int32Column*>(src);
            for (size_t i = 0; i < mask.size(); i++) {
                if (mask[i]) col->append(s->get(i));
            }
            return col;
        }
        case TypeId::INT64: {
            auto col = std::make_unique<Int64Column>();
            col->reserve(passing);
            const auto* s = static_cast<const Int64Column*>(src);
            for (size_t i = 0; i < mask.size(); i++) {
                if (mask[i]) col->append(s->get(i));
            }
            return col;
        }
        case TypeId::FLOAT: {
            auto col = std::make_unique<FloatColumn>();
            col->reserve(passing);
            const auto* s = static_cast<const FloatColumn*>(src);
            for (size_t i = 0; i < mask.size(); i++) {
                if (mask[i]) col->append(s->get(i));
            }
            return col;
        }
        case TypeId::DOUBLE: {
            auto col = std::make_unique<DoubleColumn>();
            col->reserve(passing);
            const auto* s = static_cast<const DoubleColumn*>(src);
            for (size_t i = 0; i < mask.size(); i++) {
                if (mask[i]) col->append(s->get(i));
            }
            return col;
        }
        case TypeId::STRING: {
            auto col = std::make_unique<StringColumn>();
            col->reserve(passing);
            const auto* s = static_cast<const StringColumn*>(src);
            for (size_t i = 0; i < mask.size(); i++) {
                if (mask[i]) col->append(s->get_value(i));
            }
            return col;
        }
    }
    throw std::runtime_error("compact_column: unknown type");
}

}  // namespace

FilterOperator::FilterOperator(std::unique_ptr<Operator> child,
                               std::unique_ptr<Expr> predicate,
                               Schema output_schema)
    : child_(std::move(child)),
      predicate_(std::move(predicate)),
      output_schema_(std::move(output_schema)) {}

Batch FilterOperator::next() {
    while (true) {
        Batch input = child_->next();
        if (input.empty()) {
            return Batch();  // child 结束
        }

        std::vector<bool> mask = ExprEvaluator::eval_filter(*predicate_, input);

        // 统计通过行数
        size_t passing = 0;
        for (bool b : mask) {
            if (b) passing++;
        }
        if (passing == 0) {
            continue;  // 本批无行通过，拉取下一批
        }

        // 物化紧凑列
        std::vector<Column*> col_ptrs;
        std::vector<std::unique_ptr<Column>> owned;
        col_ptrs.reserve(input.columns.size());
        owned.reserve(input.columns.size());
        for (Column* src : input.columns) {
            auto col = compact_column(src, mask, passing);
            col_ptrs.push_back(col.get());
            owned.push_back(std::move(col));
        }

        Batch out;
        out.num_rows = passing;
        out.columns = std::move(col_ptrs);
        out.schema = output_schema_;
        out.owned = std::move(owned);
        return out;
    }
}

void FilterOperator::reset() {
    child_->reset();
}

}  // namespace lightningdb
