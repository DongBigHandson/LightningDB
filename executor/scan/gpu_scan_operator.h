#pragma once

#include <cstddef>
#include <cstdint>
#include "executor/operator/operator.h"
#include "gpu/memory/gpu_buffer_pool.cuh"
#include "storage/table/table.h"

namespace lightningdb {

// GPU Scan 算子：从 Table 逐 chunk 读取，每列做 CPU→GPU→CPU round-trip。
// M5 简化版：数据拷到 GPU 再拷回 host，验证 GPU 路径打通。
// M6+ 会优化为数据常驻 GPU。
//
// STRING 列不做 GPU round-trip（M5 不支持变长类型在 GPU 上），直接引用原列。
// 数值列（INT32/INT64/FLOAT/DOUBLE）做 round-trip。
//
// Task 2 (gpu-data-residency): 支持列驻留 GpuBufferPool。
// 开启 use_residency 后，首次 next() 会把所有 INT64 列加载到 GpuBufferPool
// （若未驻留），后续查询/算子（Task 3 GpuAggOperator）可直接用 GPU 指针跳过 H2D。
// 未开启时走原 H2D 路径（由下游算子完成），保持向后兼容。
class GpuScanOperator : public Operator {
public:
    // 原构造函数：不启用驻留（向后兼容现有调用方与测试）。
    GpuScanOperator(Table* table, Schema output_schema);

    // 新构造函数：显式指定驻留开关与 table_id。
    // use_residency=true 时，首次 next() 触发整列加载到 GpuBufferPool。
    // buffer_pool 为 nullptr 时使用 GpuBufferPool::instance() 单例。
    GpuScanOperator(Table* table, Schema output_schema,
                    GpuBufferPool* buffer_pool,
                    bool use_residency,
                    uint32_t table_id);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

    // 驻留相关 getter（供下游算子 / 测试使用）
    GpuBufferPool* buffer_pool() { return buffer_pool_; }
    uint32_t table_id() const { return table_id_; }
    bool use_residency() const { return use_residency_; }

    // setter：允许在构造后配置驻留（测试便利）
    void set_table_id(uint32_t tid) { table_id_ = tid; }
    void set_use_residency(bool flag) { use_residency_ = flag; }
    void set_buffer_pool(GpuBufferPool* pool) { buffer_pool_ = pool; }

private:
    Table* table_;
    Schema output_schema_;
    size_t current_chunk_idx_ = 0;

    // Task 2 (gpu-data-residency): 驻留相关成员
    GpuBufferPool* buffer_pool_ = nullptr;   // nullptr 时使用单例
    bool use_residency_ = false;             // 默认 false 保持向后兼容
    uint32_t table_id_ = 0;                  // 列驻留 key 中的 table_id
    bool residency_loaded_ = false;           // 本次 Scan 是否已触发 ensure_resident

    // 在首次 next() 调用时，把所有 INT64 列加载到 GpuBufferPool（若未驻留）。
    // 后续 next() 调用直接复用，不再触发 H2D。
    // 非驻留模式 / 非 INT64 列 / 已驻留列 都跳过。
    void ensure_resident();
};

}  // namespace lightningdb
