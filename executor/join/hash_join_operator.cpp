#include "executor/join/hash_join_operator.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include "storage/column/column.h"

namespace lightningdb {

namespace {

// 从列读取 int64（按列类型转换，STRING 抛错）
// M6 只支持整型 join key，INT32/INT64/FLOAT/DOUBLE 都提升为 INT64。
int64_t column_as_int(const Column* col, size_t row) {
    switch (col->type()) {
        case TypeId::INT32:  return static_cast<const Int32Column*>(col)->get(row);
        case TypeId::INT64:  return static_cast<const Int64Column*>(col)->get(row);
        case TypeId::FLOAT:  return static_cast<int64_t>(static_cast<const FloatColumn*>(col)->get(row));
        case TypeId::DOUBLE: return static_cast<int64_t>(static_cast<const DoubleColumn*>(col)->get(row));
        case TypeId::STRING:
            throw std::runtime_error("HashJoin: STRING column cannot be used as join key (M6 only supports INT64)");
    }
    throw std::runtime_error("column_as_int: unknown type");
}

// 把 src 列第 row 行的值追加到 dst 列
void copy_value(Column& dst, const Column* src, size_t row) {
    switch (src->type()) {
        case TypeId::INT32:
            static_cast<Int32Column&>(dst).append(static_cast<const Int32Column*>(src)->get(row));
            break;
        case TypeId::INT64:
            static_cast<Int64Column&>(dst).append(static_cast<const Int64Column*>(src)->get(row));
            break;
        case TypeId::FLOAT:
            static_cast<FloatColumn&>(dst).append(static_cast<const FloatColumn*>(src)->get(row));
            break;
        case TypeId::DOUBLE:
            static_cast<DoubleColumn&>(dst).append(static_cast<const DoubleColumn*>(src)->get(row));
            break;
        case TypeId::STRING:
            static_cast<StringColumn&>(dst).append(static_cast<const StringColumn*>(src)->get_value(row));
            break;
    }
}

// 向 dst 列追加一个 NULL sentinel 值
// M6 简化：INT32_MIN / INT64_MIN / NaN / 空串，正式 nullable 留到后续
void append_null(Column& dst) {
    switch (dst.type()) {
        case TypeId::INT32:
            static_cast<Int32Column&>(dst).append(std::numeric_limits<int32_t>::min());
            break;
        case TypeId::INT64:
            static_cast<Int64Column&>(dst).append(std::numeric_limits<int64_t>::min());
            break;
        case TypeId::FLOAT:
            static_cast<FloatColumn&>(dst).append(std::numeric_limits<float>::quiet_NaN());
            break;
        case TypeId::DOUBLE:
            static_cast<DoubleColumn&>(dst).append(std::numeric_limits<double>::quiet_NaN());
            break;
        case TypeId::STRING:
            static_cast<StringColumn&>(dst).append(std::string{});
            break;
    }
}

}  // namespace

HashJoinOperator::HashJoinOperator(std::unique_ptr<Operator> left,
                                   std::unique_ptr<Operator> right,
                                   std::string left_key,
                                   std::string right_key,
                                   std::string join_type,
                                   Schema output_schema)
    : left_(std::move(left)),
      right_(std::move(right)),
      left_key_(std::move(left_key)),
      right_key_(std::move(right_key)),
      join_type_(std::move(join_type)),
      output_schema_(std::move(output_schema)) {
    init_output_cols();
}

void HashJoinOperator::build_phase() {
    size_t batch_idx = 0;
    while (true) {
        Batch b = right_->next();
        if (b.empty()) {
            break;
        }

        int key_idx = b.schema.find_column(right_key_);
        if (key_idx < 0) {
            throw std::runtime_error("HashJoin: right key column not found: " + right_key_);
        }

        // 把每行的 (key → RowRef) 插入 hash 表
        for (size_t i = 0; i < b.num_rows; i++) {
            int64_t key = column_as_int(b.columns[key_idx], i);
            hash_table_.emplace(key, RowRef{batch_idx, i});
        }

        right_batches_.push_back(std::move(b));
        batch_idx++;
    }
}

void HashJoinOperator::init_output_cols() {
    output_cols_.clear();
    output_row_count_ = 0;
    for (const auto& col_def : output_schema_.columns()) {
        output_cols_.push_back(make_column(col_def.type));
    }
}

void HashJoinOperator::append_matched_row(const Batch& left_batch, size_t left_row,
                                          const Batch& right_batch, size_t right_row) {
    size_t out_col = 0;
    // 左表列
    for (size_t c = 0; c < left_batch.columns.size(); c++) {
        copy_value(*output_cols_[out_col], left_batch.columns[c], left_row);
        out_col++;
    }
    // 右表列
    for (size_t c = 0; c < right_batch.columns.size(); c++) {
        copy_value(*output_cols_[out_col], right_batch.columns[c], right_row);
        out_col++;
    }
    output_row_count_++;
}

void HashJoinOperator::append_left_only_row(const Batch& left_batch, size_t left_row) {
    size_t out_col = 0;
    // 左表列正常拷贝
    for (size_t c = 0; c < left_batch.columns.size(); c++) {
        copy_value(*output_cols_[out_col], left_batch.columns[c], left_row);
        out_col++;
    }
    // 右表列填 NULL sentinel
    for (size_t c = left_batch.columns.size(); c < output_cols_.size(); c++) {
        append_null(*output_cols_[out_col]);
        out_col++;
    }
    output_row_count_++;
}

Batch HashJoinOperator::flush_output() {
    Batch out;
    out.num_rows = output_row_count_;
    out.schema = output_schema_;
    // 把 owned 列的指针填到 columns，再把所有权转移到 batch
    out.columns.reserve(output_cols_.size());
    for (auto& col : output_cols_) {
        out.columns.push_back(col.get());
    }
    out.owned = std::move(output_cols_);

    // 重置缓冲区，为下一批做准备
    init_output_cols();
    return out;
}

Batch HashJoinOperator::next() {
    // 首次调用：先执行 build 阶段
    if (!build_done_) {
        build_phase();
        build_done_ = true;
    }

    while (true) {
        // 缓冲区满则 flush
        if (output_row_count_ >= kOutputBatchSize) {
            return flush_output();
        }

        // 左表已读完：flush 剩余缓冲（可能为空，表示结束）
        if (left_exhausted_) {
            if (output_row_count_ > 0) {
                return flush_output();
            }
            return Batch();  // 真正结束
        }

        // 拉取下一批左表数据
        Batch left_batch = left_->next();
        if (left_batch.empty()) {
            left_exhausted_ = true;
            continue;
        }

        int left_key_idx = left_batch.schema.find_column(left_key_);
        if (left_key_idx < 0) {
            throw std::runtime_error("HashJoin: left key column not found: " + left_key_);
        }

        // 逐行探测 hash 表
        for (size_t i = 0; i < left_batch.num_rows; i++) {
            int64_t key = column_as_int(left_batch.columns[left_key_idx], i);
            auto range = hash_table_.equal_range(key);
            bool matched = false;
            for (auto it = range.first; it != range.second; ++it) {
                const auto& ref = it->second;
                const Batch& right_batch = right_batches_[ref.batch_idx];
                append_matched_row(left_batch, i, right_batch, ref.row_idx);
                matched = true;
            }
            // LEFT JOIN 未命中：输出 (left_row, NULL_right)
            if (!matched && join_type_ == "left") {
                append_left_only_row(left_batch, i);
            }
        }
    }
}

void HashJoinOperator::reset() {
    left_->reset();
    right_->reset();
    hash_table_.clear();
    right_batches_.clear();
    build_done_ = false;
    left_exhausted_ = false;
    init_output_cols();
}

}  // namespace lightningdb
