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

// 批量插入多行数据。
// 按表的 schema 列类型把 InsertValue 转换后写入当前 chunk。
// 类型转换规则：
//   INT32  ← InsertValue::INT（窄化为 int32_t）
//   INT64  ← InsertValue::INT
//   FLOAT  ← InsertValue::DOUBLE 或 INT（转 float）
//   DOUBLE ← InsertValue::DOUBLE 或 INT（转 double）
//   STRING ← InsertValue::STRING
void Table::insert_rows(const std::vector<std::vector<InsertValue>>& rows) {
    const size_t col_count = schema_.column_count();
    if (col_count == 0) {
        throw std::runtime_error("Table::insert_rows: table '" + name_ +
                                 "' has no columns");
    }

    for (size_t r = 0; r < rows.size(); r++) {
        const auto& row = rows[r];
        if (row.size() != col_count) {
            throw std::runtime_error(
                "Table::insert_rows: row " + std::to_string(r) +
                " has " + std::to_string(row.size()) +
                " values but table '" + name_ + "' expects " +
                std::to_string(col_count));
        }

        // 取一个可写的 chunk（满了会自动新建）
        Chunk* chunk = current_chunk();

        for (size_t c = 0; c < col_count; c++) {
            const InsertValue& v = row[c];
            TypeId col_type = schema_.column(c).type;
            switch (col_type) {
                case TypeId::INT32: {
                    if (v.type != InsertValue::INT) {
                        throw std::runtime_error(
                            "Table::insert_rows: type mismatch at row " +
                            std::to_string(r) + " col " + std::to_string(c) +
                            " (column INT32 expects integer value)");
                    }
                    chunk->append_int32(c, static_cast<int32_t>(v.int_val));
                    break;
                }
                case TypeId::INT64: {
                    if (v.type != InsertValue::INT) {
                        throw std::runtime_error(
                            "Table::insert_rows: type mismatch at row " +
                            std::to_string(r) + " col " + std::to_string(c) +
                            " (column INT64 expects integer value)");
                    }
                    chunk->append_int64(c, v.int_val);
                    break;
                }
                case TypeId::FLOAT: {
                    // 允许整数字面量写入浮点列
                    if (v.type == InsertValue::DOUBLE) {
                        chunk->append_float(c, static_cast<float>(v.double_val));
                    } else if (v.type == InsertValue::INT) {
                        chunk->append_float(c, static_cast<float>(v.int_val));
                    } else {
                        throw std::runtime_error(
                            "Table::insert_rows: type mismatch at row " +
                            std::to_string(r) + " col " + std::to_string(c) +
                            " (column FLOAT expects numeric value)");
                    }
                    break;
                }
                case TypeId::DOUBLE: {
                    // 允许整数字面量写入浮点列
                    if (v.type == InsertValue::DOUBLE) {
                        chunk->append_double(c, v.double_val);
                    } else if (v.type == InsertValue::INT) {
                        chunk->append_double(c, static_cast<double>(v.int_val));
                    } else {
                        throw std::runtime_error(
                            "Table::insert_rows: type mismatch at row " +
                            std::to_string(r) + " col " + std::to_string(c) +
                            " (column DOUBLE expects numeric value)");
                    }
                    break;
                }
                case TypeId::STRING: {
                    if (v.type != InsertValue::STRING) {
                        throw std::runtime_error(
                            "Table::insert_rows: type mismatch at row " +
                            std::to_string(r) + " col " + std::to_string(c) +
                            " (column STRING expects string value)");
                    }
                    chunk->append_string(c, v.string_val);
                    break;
                }
            }
        }
    }
}

}  // namespace lightningdb
