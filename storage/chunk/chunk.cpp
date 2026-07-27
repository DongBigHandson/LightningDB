#include "storage/chunk/chunk.h"
#include "storage/column/column.h"
#include <stdexcept>

namespace lightningdb {

Chunk::Chunk(const Schema& schema) : schema_(schema) {
    columns_.reserve(schema.column_count());
    for (size_t i = 0; i < schema.column_count(); i++) {
        columns_.push_back(make_column(schema.column(i).type));
    }
}

void Chunk::check_type(size_t col, TypeId expected) const {
    if (col >= columns_.size()) {
        throw std::out_of_range("Chunk: column index out of range");
    }
    if (columns_[col]->type() != expected) {
        throw std::invalid_argument("Chunk: column type mismatch");
    }
}

void Chunk::append_int32(size_t col, int32_t v) {
    check_type(col, TypeId::INT32);
    static_cast<Int32Column*>(columns_[col].get())->append(v);
}

void Chunk::append_int64(size_t col, int64_t v) {
    check_type(col, TypeId::INT64);
    static_cast<Int64Column*>(columns_[col].get())->append(v);
}

void Chunk::append_float(size_t col, float v) {
    check_type(col, TypeId::FLOAT);
    static_cast<FloatColumn*>(columns_[col].get())->append(v);
}

void Chunk::append_double(size_t col, double v) {
    check_type(col, TypeId::DOUBLE);
    static_cast<DoubleColumn*>(columns_[col].get())->append(v);
}

void Chunk::append_string(size_t col, const std::string& v) {
    check_type(col, TypeId::STRING);
    static_cast<StringColumn*>(columns_[col].get())->append(v);
}

}  // namespace lightningdb
