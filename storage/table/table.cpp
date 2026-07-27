#include "storage/table/table.h"
#include "storage/column/column.h"
#include <stdexcept>

namespace lightningdb {

Table::Table(std::string name, Schema schema)
    : name_(std::move(name)), schema_(std::move(schema)) {
    // 初始就建一个 chunk，current_chunk() 永远非空
    chunks_.push_back(std::make_unique<Chunk>(schema_));
}

size_t Table::row_count() const {
    size_t total = 0;
    for (const auto& chunk : chunks_) {
        total += chunk->row_count();
    }
    return total;
}

Chunk* Table::current_chunk() {
    Chunk* c = chunks_.back().get();
    if (c->is_full()) {
        chunks_.push_back(std::make_unique<Chunk>(schema_));
        c = chunks_.back().get();
    }
    return c;
}

// 按列读取：把所有 chunk 的同一列拼接成一个完整列。
// 数值列直接顺序 append；字符串列通过 append 重建字典（自动去重）。
std::unique_ptr<Column> Table::get_column(size_t col_idx) const {
    if (col_idx >= schema_.column_count()) {
        throw std::out_of_range("Table::get_column: column index out of range");
    }

    TypeId t = schema_.column(col_idx).type;
    auto result = make_column(t);
    size_t total = row_count();

    if (t == TypeId::STRING) {
        auto* str_col = static_cast<StringColumn*>(result.get());
        str_col->reserve(total);
        for (const auto& chunk : chunks_) {
            const auto* src = static_cast<const StringColumn*>(chunk->column(col_idx));
            for (size_t i = 0; i < src->size(); i++) {
                str_col->append(src->get_value(i));
            }
        }
    } else if (t == TypeId::INT32) {
        auto* col = static_cast<Int32Column*>(result.get());
        col->reserve(total);
        for (const auto& chunk : chunks_) {
            const auto* src = static_cast<const Int32Column*>(chunk->column(col_idx));
            for (const auto& v : src->vector()) col->append(v);
        }
    } else if (t == TypeId::INT64) {
        auto* col = static_cast<Int64Column*>(result.get());
        col->reserve(total);
        for (const auto& chunk : chunks_) {
            const auto* src = static_cast<const Int64Column*>(chunk->column(col_idx));
            for (const auto& v : src->vector()) col->append(v);
        }
    } else if (t == TypeId::FLOAT) {
        auto* col = static_cast<FloatColumn*>(result.get());
        col->reserve(total);
        for (const auto& chunk : chunks_) {
            const auto* src = static_cast<const FloatColumn*>(chunk->column(col_idx));
            for (const auto& v : src->vector()) col->append(v);
        }
    } else if (t == TypeId::DOUBLE) {
        auto* col = static_cast<DoubleColumn*>(result.get());
        col->reserve(total);
        for (const auto& chunk : chunks_) {
            const auto* src = static_cast<const DoubleColumn*>(chunk->column(col_idx));
            for (const auto& v : src->vector()) col->append(v);
        }
    }
    return result;
}

}  // namespace lightningdb
