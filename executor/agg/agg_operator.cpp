#include "executor/agg/agg_operator.h"

#include <stdexcept>
#include "executor/expr/expr.h"
#include "storage/column/column.h"

namespace lightningdb {

namespace {

// 从列读取 int64（按列类型转换，STRING 抛错）
int64_t column_as_int64(const Column* col, size_t row) {
    switch (col->type()) {
        case TypeId::INT32:  return static_cast<const Int32Column*>(col)->get(row);
        case TypeId::INT64:  return static_cast<const Int64Column*>(col)->get(row);
        case TypeId::FLOAT:  return static_cast<int64_t>(static_cast<const FloatColumn*>(col)->get(row));
        case TypeId::DOUBLE: return static_cast<int64_t>(static_cast<const DoubleColumn*>(col)->get(row));
        case TypeId::STRING:
            throw std::runtime_error("AggOperator: STRING column not supported as int64");
    }
    throw std::runtime_error("column_as_int64: unknown type");
}

}  // namespace

AggOperator::AggOperator(std::unique_ptr<Operator> child,
                         std::vector<std::unique_ptr<Expr>> group_by_exprs,
                         std::vector<AggFunc> agg_funcs,
                         std::vector<std::unique_ptr<Expr>> agg_args,
                         Schema output_schema)
    : child_(std::move(child)),
      group_by_exprs_(std::move(group_by_exprs)),
      agg_funcs_(std::move(agg_funcs)),
      agg_args_(std::move(agg_args)),
      output_schema_(std::move(output_schema)) {}

void AggOperator::consume_all() {
    const size_t num_aggs = agg_funcs_.size();
    const bool has_group_by = !group_by_exprs_.empty();

    // M8 限制：GROUP BY 只支持单列
    if (has_group_by && group_by_exprs_.size() > 1) {
        throw std::runtime_error(
            "AggOperator: M8 only supports single-column GROUP BY");
    }
    // GROUP BY 列必须是 COLUMN_REF
    if (has_group_by && group_by_exprs_[0]->kind != Expr::COLUMN_REF) {
        throw std::runtime_error(
            "AggOperator: M8 GROUP BY only supports column reference");
    }

    while (true) {
        Batch input = child_->next();
        if (input.empty()) break;

        // 解析 group_by 列索引
        int group_col_idx = -1;
        if (has_group_by) {
            group_col_idx = find_column_in_schema(input.schema,
                                                   group_by_exprs_[0]->name);
            if (group_col_idx < 0) {
                throw std::runtime_error(
                    "AggOperator: group by column not found: " +
                    group_by_exprs_[0]->name);
            }
        }

        // 解析每个 agg 的参数列索引
        // COUNT(*) 不需要参数；其他 agg 的参数必须是 COLUMN_REF
        std::vector<int> agg_col_idx(num_aggs, -1);
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) {
                // COUNT(*) 或 COUNT(col)：M8 一律按 COUNT(*) 处理（不区分 NULL）
                continue;
            }
            const auto& arg = *agg_args_[a];
            if (arg.kind != Expr::COLUMN_REF) {
                throw std::runtime_error(
                    "AggOperator: agg arg must be column reference");
            }
            agg_col_idx[a] = find_column_in_schema(input.schema, arg.name);
            if (agg_col_idx[a] < 0) {
                throw std::runtime_error(
                    "AggOperator: agg column not found: " + arg.name);
            }
        }

        // 逐行处理
        for (size_t i = 0; i < input.num_rows; i++) {
            int64_t group_key = 0;
            if (has_group_by) {
                group_key = column_as_int64(input.columns[group_col_idx], i);
            }
            // else: 全局单一 group，key 固定为 0

            auto it = hash_table_.find(group_key);
            if (it == hash_table_.end()) {
                // 新 group：初始化 states
                it = hash_table_.emplace(group_key,
                                          std::vector<AggState>(num_aggs)).first;
                group_order_.push_back(group_key);
            }
            auto& states = it->second;

            for (size_t a = 0; a < num_aggs; a++) {
                AggState& s = states[a];
                int64_t val = 0;
                if (agg_col_idx[a] >= 0) {
                    val = column_as_int64(input.columns[agg_col_idx[a]], i);
                }
                switch (agg_funcs_[a]) {
                    case AggFunc::SUM:
                        s.sum_i64 += val;
                        s.has_value = true;
                        break;
                    case AggFunc::COUNT:
                        s.count += 1;
                        break;
                    case AggFunc::AVG:
                        s.count += 1;
                        s.sum_dbl += static_cast<double>(val);
                        s.has_value = true;
                        break;
                    case AggFunc::MIN:
                        if (!s.has_value) {
                            s.min = val;
                        } else if (val < s.min) {
                            s.min = val;
                        }
                        s.has_value = true;
                        break;
                    case AggFunc::MAX:
                        if (!s.has_value) {
                            s.max = val;
                        } else if (val > s.max) {
                            s.max = val;
                        }
                        s.has_value = true;
                        break;
                }
            }
        }
    }

    done_ = true;
}

Batch AggOperator::next() {
    if (done_) {
        return Batch();
    }

    consume_all();

    const bool has_group_by = !group_by_exprs_.empty();
    const size_t num_aggs = agg_funcs_.size();

    // 空输入处理
    if (hash_table_.empty()) {
        if (has_group_by) {
            // SELECT dept, COUNT(*) FROM empty GROUP BY dept → 0 行
            done_ = true;
            return Batch();
        }
        // SELECT COUNT(*) FROM empty → 1 行，COUNT=0，其他 agg 为 0
        // 构造一个空 state 的全局 group
        hash_table_.emplace(0, std::vector<AggState>(num_aggs));
        group_order_.push_back(0);
    }

    // 物化输出：每个 group 一行
    const size_t num_groups = group_order_.size();
    const size_t num_out_cols = (has_group_by ? 1u : 0u) + num_aggs;

    std::vector<std::unique_ptr<Column>> owned;
    std::vector<Column*> col_ptrs;
    owned.reserve(num_out_cols);
    col_ptrs.reserve(num_out_cols);

    // group_by 列（如有）
    if (has_group_by) {
        auto gcol = std::make_unique<Int64Column>();
        gcol->reserve(num_groups);
        for (int64_t k : group_order_) gcol->append(k);
        col_ptrs.push_back(gcol.get());
        owned.push_back(std::move(gcol));
    }

    // 每个 agg 一列
    for (size_t a = 0; a < num_aggs; a++) {
        bool is_avg = (agg_funcs_[a] == AggFunc::AVG);
        auto icol = std::make_unique<Int64Column>();
        auto dcol = is_avg ? std::make_unique<DoubleColumn>() : nullptr;
        if (is_avg) {
            dcol->reserve(num_groups);
        } else {
            icol->reserve(num_groups);
        }

        for (int64_t k : group_order_) {
            const auto& s = hash_table_[k][a];
            switch (agg_funcs_[a]) {
                case AggFunc::SUM:
                    icol->append(s.sum_i64);
                    break;
                case AggFunc::COUNT:
                    icol->append(s.count);
                    break;
                case AggFunc::AVG:
                    dcol->append(s.count > 0
                                  ? s.sum_dbl / static_cast<double>(s.count)
                                  : 0.0);
                    break;
                case AggFunc::MIN:
                    icol->append(s.has_value ? s.min : 0);
                    break;
                case AggFunc::MAX:
                    icol->append(s.has_value ? s.max : 0);
                    break;
            }
        }
        if (is_avg) {
            col_ptrs.push_back(dcol.get());
            owned.push_back(std::move(dcol));
        } else {
            col_ptrs.push_back(icol.get());
            owned.push_back(std::move(icol));
        }
    }

    Batch out;
    out.num_rows = num_groups;
    out.columns = std::move(col_ptrs);
    out.schema = output_schema_;
    out.owned = std::move(owned);
    done_ = true;
    return out;
}

void AggOperator::reset() {
    child_->reset();
    hash_table_.clear();
    group_order_.clear();
    done_ = false;
}

}  // namespace lightningdb
