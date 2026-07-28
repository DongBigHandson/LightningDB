#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include "storage/table/table.h"

namespace lightningdb {

// Catalog：表名 -> Table 的映射，管理数据库中的所有表。
class Catalog {
public:
    // 注册一张表。若同名表已存在会被覆盖。
    void add_table(std::unique_ptr<Table> table);

    // 创建一张新表并注册。返回 true 表示创建成功；
    // 若同名表已存在则不覆盖，返回 false。
    bool create_table(const std::string& name, const Schema& schema);

    // 按名查表，找不到返回 nullptr。
    Table* get_table(const std::string& name);

    // 是否存在该表
    bool has_table(const std::string& name) const;

    // 删除表，返回是否删除成功
    bool drop_table(const std::string& name);

    size_t table_count() const { return tables_.size(); }

private:
    std::unordered_map<std::string, std::unique_ptr<Table>> tables_;
};

}  // namespace lightningdb
