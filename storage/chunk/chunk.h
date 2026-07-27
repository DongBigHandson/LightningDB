#pragma once

#include <cstddef>
#include <memory>
#include <vector>
#include "storage/column/column.h"
#include "storage/table/schema.h"

namespace lightningdb {

// Chunk：一组 Column，固定最多 65536 行。
// 一个 Table 由多个 Chunk 组成，便于向 GPU 传输和分批处理。
class Chunk {
public:
    // 固定 65536 行（2^16），方便 GPU kernel 计算 grid
    static constexpr size_t kMaxRows = 65536;

    explicit Chunk(const Schema& schema);

    // 行数从第 0 列的大小推导，要求调用方对所有列一致地 append
    size_t row_count() const { return columns_.empty() ? 0 : columns_[0]->size(); }
    size_t column_count() const { return columns_.size(); }
    bool is_full() const { return row_count() >= kMaxRows; }

    // 类型化的 append：按列索引和类型追加值。
    // 用具体方法而不是模板，避免模板复杂度，调用方更直接。
    void append_int32(size_t col, int32_t v);
    void append_int64(size_t col, int64_t v);
    void append_float(size_t col, float v);
    void append_double(size_t col, double v);
    void append_string(size_t col, const std::string& v);

    // 获取列
    Column* column(size_t i) { return columns_[i].get(); }
    const Column* column(size_t i) const { return columns_[i].get(); }

    const Schema& schema() const { return schema_; }

private:
    // 校验列索引和类型是否匹配
    void check_type(size_t col, TypeId expected) const;

    const Schema& schema_;
    std::vector<std::unique_ptr<Column>> columns_;
};

}  // namespace lightningdb
