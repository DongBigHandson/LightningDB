#pragma once

#include <memory>
#include <string>
#include <vector>
#include "storage/chunk/chunk.h"
#include "storage/table/schema.h"

namespace lightningdb {

// Table：一张表 = Schema + 多个 Chunk。
// 插入数据时当前 Chunk 满了就开新 Chunk。
class Table {
public:
    Table(std::string name, Schema schema);

    const std::string& name() const { return name_; }
    const Schema& schema() const { return schema_; }

    // 总行数（跨所有 chunk）
    size_t row_count() const;

    // chunk 数量
    size_t chunk_count() const { return chunks_.size(); }

    // 获取当前可写的 chunk；若满了或没有则新建一个
    Chunk* current_chunk();

    // 按列读取：把所有 chunk 的同一列拼接成一个完整列返回。
    // 用于查询时一次性读取整列数据。
    std::unique_ptr<Column> get_column(size_t col_idx) const;

    const std::vector<std::unique_ptr<Chunk>>& chunks() const { return chunks_; }

private:
    std::string name_;
    Schema schema_;
    std::vector<std::unique_ptr<Chunk>> chunks_;
};

}  // namespace lightningdb
