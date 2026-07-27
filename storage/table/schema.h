#pragma once

#include <string>
#include <vector>
#include "storage/column/column.h"

namespace lightningdb {

// 单列定义：名字 + 类型
struct ColumnDef {
    std::string name;
    TypeId type;
};

// Schema：描述一张表的所有列定义
class Schema {
public:
    Schema() = default;
    explicit Schema(std::vector<ColumnDef> columns)
        : columns_(std::move(columns)) {}

    const std::vector<ColumnDef>& columns() const { return columns_; }
    size_t column_count() const { return columns_.size(); }
    const ColumnDef& column(size_t i) const { return columns_[i]; }

    // 按列名查找列索引，找不到返回 -1
    int find_column(const std::string& name) const {
        for (size_t i = 0; i < columns_.size(); i++) {
            if (columns_[i].name == name) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

private:
    std::vector<ColumnDef> columns_;
};

}  // namespace lightningdb
