#pragma once

#include <cstddef>
#include <memory>
#include <vector>
#include "storage/column/column.h"
#include "storage/table/schema.h"

namespace lightningdb {

// 一批数据，向量化执行的基本单位。
//
// 内存管理约定：
//   - columns 持有列指针（不拥有数据）。
//   - owned 持有物化列的实际数据；为空时表示 columns 引用外部数据。
//   - ScanOperator 的 batch 直接引用 Table 的 chunk 列（owned 为空，
//     依赖 Table 在查询期间存活）。
//   - FilterOperator / ProjectOperator 会把过滤/计算后的列放进 owned，
//     columns 指向 owned 内部，保证 batch 被 Pipeline 收集后依然有效。
struct Batch {
    size_t num_rows = 0;
    std::vector<Column*> columns;   // 列指针，指向 owned 或外部数据
    Schema schema;                   // 本批数据的列描述

    // 拥有的列数据。Scan 时为空（引用 Table 数据）；Filter/Project 时持有物化结果。
    std::vector<std::unique_ptr<Column>> owned;

    Batch() = default;
    Batch(size_t rows, std::vector<Column*> cols, Schema s)
        : num_rows(rows), columns(std::move(cols)), schema(std::move(s)) {}

    bool empty() const { return num_rows == 0; }
};

// Volcano 模型算子基类。
// 每次 next() 返回一批数据，返回空 batch（num_rows==0）表示数据结束。
// 调用方应在再次调用 next() 之前处理完上一次返回的 batch。
class Operator {
public:
    virtual ~Operator() = default;

    // 拉取下一批数据；空 batch 表示结束
    virtual Batch next() = 0;

    // 重置状态，用于多次执行同一查询
    virtual void reset() = 0;

    // 输出 schema
    virtual const Schema& output_schema() const = 0;
};

}  // namespace lightningdb
