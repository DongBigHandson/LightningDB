#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "storage/chunk/chunk.h"
#include "storage/table/schema.h"

namespace lightningdb {

// INSERT 语句中的单个值：可以是整数 / 浮点数 / 字符串。
// 定义在 storage 层，便于 Table::insert_rows 直接使用，同时被
// sql/plan/logical_plan.h 的 InsertModel 引用。
struct InsertValue {
    enum Type { INT, DOUBLE, STRING } type = INT;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string string_val;

    // 构造便捷方法
    static InsertValue make_int(int64_t v) {
        InsertValue x;
        x.type = INT;
        x.int_val = v;
        return x;
    }
    static InsertValue make_double(double v) {
        InsertValue x;
        x.type = DOUBLE;
        x.double_val = v;
        return x;
    }
    static InsertValue make_string(std::string v) {
        InsertValue x;
        x.type = STRING;
        x.string_val = std::move(v);
        return x;
    }
};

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

    // 批量插入多行数据。
    // 每行是一个 InsertValue 列表，按 schema 列顺序对应。
    // 会校验列数与 schema 匹配，并按 schema 类型做类型转换后 append。
    void insert_rows(const std::vector<std::vector<InsertValue>>& rows);

    const std::vector<std::unique_ptr<Chunk>>& chunks() const { return chunks_; }

private:
    std::string name_;
    Schema schema_;
    std::vector<std::unique_ptr<Chunk>> chunks_;
};

}  // namespace lightningdb
