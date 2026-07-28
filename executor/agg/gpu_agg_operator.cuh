#pragma once

#include <cstddef>
#include <memory>
#include <vector>
#include "executor/agg/agg_operator.h"
#include "executor/operator/operator.h"
#include "storage/table/schema.h"

namespace lightningdb {

// GPU Aggregation 算子：两阶段 hash aggregation
//
// 算法（参考 spec）：
//   阶段 1 - 局部聚合（per-block，shared memory）：
//     每个 block 独立处理一批数据，在 shared memory 中维护局部 hash table
//     （线性搜索 + atomicAdd 更新 state），输出本 block 的局部聚合结果
//   阶段 2 - 全局合并（global memory hash table）：
//     把所有 block 的局部结果合并到一个全局 hash table
//     （开放寻址 + 线性探测 + atomicCAS 插入 + atomicAdd/Min/Max 合并）
//   阶段 3 - 紧凑化：把全局 hash table 中的非空 slot 提取为输出
//
// 限制（与 CPU 版一致）：
//   - GROUP BY 只支持单列 INT64（多列抛异常）
//   - 聚合函数参数只支持 INT64 列（COUNT(*) 不读参数列）
//   - 不支持 NULL
//   - 每 block 最多 kMaxGroupsPerBlock=1024 个 group（shared mem 限制）
//     超出时该 block 多余 group 会被丢弃（数据正确性受损），
//     这是 M8 已知限制，需要更复杂的 fallback 策略才能完整支持
class GpuAggOperator : public Operator {
public:
    GpuAggOperator(std::unique_ptr<Operator> child,
                   std::vector<std::unique_ptr<Expr>> group_by_exprs,
                   std::vector<AggFunc> agg_funcs,
                   std::vector<std::unique_ptr<Expr>> agg_args,
                   Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    std::unique_ptr<Operator> child_;
    std::vector<std::unique_ptr<Expr>> group_by_exprs_;
    std::vector<AggFunc> agg_funcs_;
    std::vector<std::unique_ptr<Expr>> agg_args_;
    Schema output_schema_;

    bool done_ = false;

    // Task 2 (gpu-chunk-pipeline): chunk 级流式聚合方法
    // 当 child 为 GpuScanOperator（或 Filter→Scan）且值域适合 Perfect Hash 时，
    // 逐 chunk 流式拉取 + 双缓冲拷 GPU + kernel 累加到全局 agg_state，消除装配开销。
    // 若不适合 chunk 流水线（值域过大/单 chunk/child 非扫描），设置 fellback_ 并返回空 Batch，
    // 由 next() 回退到原装配路径。
    Batch next_fused_chunk_pipelined();
    bool chunk_pipeline_fellback_ = false;

    // Task 2 (gpu-kernel-warp-optimize): Q1 标量聚合走 CUB 原语
    // 条件：无 GROUP BY 且无 Filter（纯标量聚合，如 SELECT SUM(amount), COUNT(*) FROM orders）
    // 逐 chunk 拷 agg col 到 GPU，用 cub::DeviceReduce::Sum/Min/Max 做 reduction，
    // host 端累加 chunk partial。COUNT 直接累加行数，AVG = SUM/COUNT host 端计算。
    // 若 child 非扫描或 agg 参数非列引用，设置 fellback_ 由 next() 回退原路径。
    Batch next_scalar_cub_chunk_pipelined();
    bool scalar_cub_fellback_ = false;
};

}  // namespace lightningdb
