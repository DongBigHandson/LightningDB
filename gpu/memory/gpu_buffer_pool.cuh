#pragma once

// GpuBufferPool：GPU 显存驻留池（Task 1: gpu-data-residency）
//
// 目的：让列数据驻留 GPU 显存，后续查询复用，消除重复 H2D 传输
//       （当前 Q1 的 8ms 中 H2D 占 5ms，驻留后热查询可跳过 H2D）。
// 调研依据：Madrona（斯坦福 GPU 数据驻留）+ HeavyDB（BufferMgr slab 设计）。
//
// 层次关系（不破坏现有 GpuMemoryPool）：
// - GpuMemoryPool（下层）：管"字节分配"，封装 cudaMemPool / cudaMallocAsync
// - GpuBufferPool（本类，上层）：管"列驻留"语义，按 (table_id, col_id) 缓存列数据，
//   内部复用 GpuMemoryPool 做实际显存分配/释放。
//
// 线程安全：所有公开方法加锁（mutex_）。
// 淘汰策略：LRU（最近最少使用），pinned 列不参与淘汰。
//
// 说明：构造函数公开以支持依赖注入与单元测试隔离（每条测试用独立小容量实例）；
//       生产环境可通过 instance() 取单例。

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <cuda_runtime.h>
#include "gpu/memory/gpu_memory_pool.cuh"

namespace lightningdb {

// 列的唯一标识：(table_id, col_id)
struct ColumnKey {
    uint32_t table_id;
    uint32_t col_id;
    bool operator==(const ColumnKey& o) const {
        return table_id == o.table_id && col_id == o.col_id;
    }
};

struct ColumnKeyHash {
    size_t operator()(const ColumnKey& k) const {
        return (static_cast<size_t>(k.table_id) << 32) | k.col_id;
    }
};

// 驻留列的元信息
struct ResidentColumn {
    int64_t* gpu_ptr;       // GPU 显存指针
    size_t num_rows;        // 行数
    size_t bytes;           // 字节数
    bool pinned;            // 是否 pin 住（不淘汰）
    uint64_t last_access;   // 最后访问时间戳（用于 LRU 观测）
};

class GpuBufferPool {
public:
    // 构造函数（公开以支持依赖注入与单元测试隔离）。默认容量 2GB。
    explicit GpuBufferPool(size_t capacity = 2ULL * 1024 * 1024 * 1024);

    // 单例访问（生产环境使用）。首次调用以默认 2GB 容量初始化。
    static GpuBufferPool& instance();

    // 禁止拷贝和移动（持有 GPU 资源 + 锁）
    GpuBufferPool(const GpuBufferPool&) = delete;
    GpuBufferPool& operator=(const GpuBufferPool&) = delete;
    GpuBufferPool(GpuBufferPool&&) = delete;
    GpuBufferPool& operator=(GpuBufferPool&&) = delete;

    ~GpuBufferPool();

    // 加载列到 GPU 显存。若已在池中则命中（更新 last_access，跳过 H2D）。
    // 若不在池中则分配显存 + H2D 拷贝，必要时触发 LRU 淘汰。
    // 返回 GPU 指针；分配/拷贝失败返回 nullptr。
    int64_t* load_column(uint32_t table_id, uint32_t col_id,
                         const int64_t* host_data, size_t num_rows);

    // 获取列的 GPU 指针（若不在池中返回 nullptr，不触发 H2D）。
    int64_t* get_column_gpu_ptr(uint32_t table_id, uint32_t col_id);

    // 主动淘汰列（释放显存）。若列不存在则无操作。
    void evict_column(uint32_t table_id, uint32_t col_id);

    // pin/unpin：pin 的列不会被 LRU 淘汰。
    void pin_column(uint32_t table_id, uint32_t col_id);
    void unpin_column(uint32_t table_id, uint32_t col_id);

    // 统计
    size_t total_resident_bytes() const { return used_bytes_; }
    size_t capacity_bytes() const { return capacity_bytes_; }
    void set_capacity(size_t bytes) { capacity_bytes_ = bytes; }

    // 命中率统计
    size_t hit_count() const { return hit_count_; }
    size_t miss_count() const { return miss_count_; }
    void reset_stats() { hit_count_ = 0; miss_count_ = 0; }

    // 当前驻留列数（测试/观测用）
    size_t resident_count() const { return residents_.size(); }

private:
    // LRU 淘汰：从链表尾部找非 pinned 列淘汰一个，成功返回 true。
    // needed_bytes 当前未直接使用（一次淘汰一个，由调用方循环）。
    bool evict_lru(size_t needed_bytes);

    // 把 key 移到 LRU 链表头部（最近使用）。
    void move_to_front(const ColumnKey& key);

    mutable std::mutex mutex_;
    std::unordered_map<ColumnKey, ResidentColumn, ColumnKeyHash> residents_;
    std::list<ColumnKey> lru_list_;  // 链表头=最近使用，尾=最久未用
    size_t capacity_bytes_;
    size_t used_bytes_;
    uint64_t access_counter_;
    size_t hit_count_;
    size_t miss_count_;
};

}  // namespace lightningdb
