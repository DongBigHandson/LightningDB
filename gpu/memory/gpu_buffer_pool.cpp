// GpuBufferPool 实现（Task 1: gpu-data-residency）
//
// 显存分配复用 GpuMemoryPool（cudaMallocAsync/cudaFreeAsync，O(1) 复用空闲块），
// H2D 拷贝用 cudaMemcpy（同步语义，保证返回时数据已就位）。
// LRU 用 std::list 维护访问顺序：头部最近使用，尾部最久未用。

#include "gpu/memory/gpu_buffer_pool.cuh"

#include <cstdio>
#include <iterator>

namespace lightningdb {

GpuBufferPool::GpuBufferPool(size_t capacity)
    : capacity_bytes_(capacity),
      used_bytes_(0),
      access_counter_(0),
      hit_count_(0),
      miss_count_(0) {}

// Meyers singleton：C++11 保证静态局部初始化线程安全
GpuBufferPool& GpuBufferPool::instance() {
    static GpuBufferPool inst;
    return inst;
}

GpuBufferPool::~GpuBufferPool() {
    std::lock_guard<std::mutex> lock(mutex_);
    // 释放所有驻留列的 GPU 显存
    for (auto& kv : residents_) {
        if (kv.second.gpu_ptr != nullptr) {
            GpuMemoryPool::instance().deallocate(kv.second.gpu_ptr);
        }
    }
    residents_.clear();
    lru_list_.clear();
    used_bytes_ = 0;
}

void GpuBufferPool::move_to_front(const ColumnKey& key) {
    // 在链表中找到 key 并移到头部（splice O(1)）
    for (auto it = lru_list_.begin(); it != lru_list_.end(); ++it) {
        if (*it == key) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it);
            return;
        }
    }
}

bool GpuBufferPool::evict_lru(size_t needed_bytes) {
    (void)needed_bytes;  // 一次只淘汰一个，由调用方循环至空间足够
    // 从 LRU 尾部（最久未用）找非 pinned 列淘汰
    for (auto it = lru_list_.rbegin(); it != lru_list_.rend(); ++it) {
        auto found = residents_.find(*it);
        if (found == residents_.end()) continue;
        if (!found->second.pinned) {
            if (found->second.gpu_ptr != nullptr) {
                GpuMemoryPool::instance().deallocate(found->second.gpu_ptr);
            }
            used_bytes_ -= found->second.bytes;
            // 反向迭代器转正向：std::next(it).base() 指向 it 所指元素
            lru_list_.erase(std::next(it).base());
            residents_.erase(found);
            return true;
        }
    }
    return false;  // 没有 non-pinned 列可淘汰
}

int64_t* GpuBufferPool::load_column(uint32_t table_id, uint32_t col_id,
                                     const int64_t* host_data, size_t num_rows) {
    std::lock_guard<std::mutex> lock(mutex_);
    ColumnKey key{table_id, col_id};
    auto it = residents_.find(key);
    if (it != residents_.end()) {
        // 命中：更新 last_access，移到 LRU 头部，跳过 H2D
        hit_count_++;
        it->second.last_access = ++access_counter_;
        move_to_front(key);
        return it->second.gpu_ptr;
    }
    // 未命中：分配 + H2D
    miss_count_++;
    size_t bytes = num_rows * sizeof(int64_t);
    // 容量检查 + LRU 淘汰，直到有足够空间或无法淘汰
    while (used_bytes_ + bytes > capacity_bytes_ && evict_lru(bytes)) {}
    // 复用 GpuMemoryPool 分配显存（cudaMallocAsync，O(1) 复用空闲块）
    int64_t* gpu_ptr = static_cast<int64_t*>(
        GpuMemoryPool::instance().allocate(bytes));
    if (gpu_ptr == nullptr) {
        // bytes==0 时 allocate 返回 nullptr，或异常路径的防御
        return nullptr;
    }
    // H2D 拷贝（同步，保证返回时数据已就位）
    if (host_data != nullptr && bytes > 0) {
        cudaError_t err = cudaMemcpy(gpu_ptr, host_data, bytes,
                                     cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            std::fprintf(stderr,
                         "GpuBufferPool::load_column cudaMemcpy failed: %s\n",
                         cudaGetErrorString(err));
            GpuMemoryPool::instance().deallocate(gpu_ptr);
            return nullptr;
        }
    }
    residents_[key] = {gpu_ptr, num_rows, bytes, false, ++access_counter_};
    lru_list_.push_front(key);
    used_bytes_ += bytes;
    return gpu_ptr;
}

int64_t* GpuBufferPool::get_column_gpu_ptr(uint32_t table_id, uint32_t col_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    ColumnKey key{table_id, col_id};
    auto it = residents_.find(key);
    if (it != residents_.end()) {
        hit_count_++;
        it->second.last_access = ++access_counter_;
        move_to_front(key);
        return it->second.gpu_ptr;
    }
    miss_count_++;
    return nullptr;
}

void GpuBufferPool::evict_column(uint32_t table_id, uint32_t col_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    ColumnKey key{table_id, col_id};
    auto it = residents_.find(key);
    if (it == residents_.end()) return;
    if (it->second.gpu_ptr != nullptr) {
        GpuMemoryPool::instance().deallocate(it->second.gpu_ptr);
    }
    used_bytes_ -= it->second.bytes;
    // 从 LRU 链表移除
    for (auto lit = lru_list_.begin(); lit != lru_list_.end(); ++lit) {
        if (*lit == key) {
            lru_list_.erase(lit);
            break;
        }
    }
    residents_.erase(it);
}

void GpuBufferPool::pin_column(uint32_t table_id, uint32_t col_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    ColumnKey key{table_id, col_id};
    auto it = residents_.find(key);
    if (it != residents_.end()) {
        it->second.pinned = true;
    }
}

void GpuBufferPool::unpin_column(uint32_t table_id, uint32_t col_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    ColumnKey key{table_id, col_id};
    auto it = residents_.find(key);
    if (it != residents_.end()) {
        it->second.pinned = false;
    }
}

}  // namespace lightningdb
