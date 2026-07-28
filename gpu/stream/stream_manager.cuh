#pragma once

// GPU Stream/Event 管理器：管理多个 CUDA stream + event，为双缓冲流水线提供同步原语。
//
// 设计说明：
// - 单例（Meyers singleton，与 GpuMemoryPool 一致），C++11 保证线程安全的静态局部初始化
// - 默认创建 2 个 stream（双缓冲流水线所需）+ 2 个 event（每个 stream 一个，用于跨 stream 同步）
// - stream 用 cudaStreamNonBlocking 标志创建：不与默认 stream 同步，避免阻塞默认 stream
// - event 用 cudaEventDisableTiming 标志创建：仅用于同步无需计时，比 cudaEventDefault 更高效
// - 析构时销毁所有 stream 和 event；单例生命周期到进程结束，析构由 runtime 处理
//
// 使用模式（双缓冲流水线）：
//   auto& mgr = GpuStreamManager::instance();
//   cudaStream_t s0 = mgr.get_stream(0);
//   cudaStream_t s1 = mgr.get_stream(1);
//   // stream 0 上 launch kernel + record event 0
//   mgr.record_event(0, 0);
//   // stream 1 等待 event 0 完成后再 launch 依赖 kernel
//   mgr.wait_event(1, 0);
//   mgr.synchronize_all();
//
// Task 4 (多查询并发) 扩展：
// - 新增"并发 stream 池"：默认 4 对 stream（8 条），支持 4 个查询并发执行
// - 每对 stream 服务一个查询（保留双缓冲流水线），不同查询的 kernel 跑在不同 stream 对上
// - GPU 硬件层自动调度不同 stream 的 kernel 并行执行，提升 QPS
// - 通过 thread_local concurrent_slot_ 实现"每线程绑定一个 stream 对"：
//     工作线程在执行查询前 set_concurrent_slot(i)，查询内 get_stream(0/1)
//     自动返回该线程专属的 stream 对，避免查询间争用同一 stream
// - concurrent_slot_ = -1 时（默认）退化为原有 2-stream 行为，保持向后兼容

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace lightningdb {

class GpuStreamManager {
public:
    // 获取单例实例。首次调用时创建 2 个 stream 和 2 个 event（双缓冲流水线），
    // 以及 2 * max_concurrency_ 个并发 stream（默认 8 条，支持 4 并发查询）。
    static GpuStreamManager& instance() {
        static GpuStreamManager inst;
        return inst;
    }

    // 获取第 idx 个 stream（idx 范围 0..1）。
    // 越界抛 std::out_of_range。
    // 并发模式下（线程已 set_concurrent_slot）返回该线程绑定的并发 stream 对中第 idx 条；
    // 非并发模式（concurrent_slot_ == -1）返回原有 2-stream 池的第 idx 条。
    cudaStream_t get_stream(size_t idx = 0) {
        if (concurrent_slot_ >= 0 && !concurrent_streams_.empty()) {
            // 并发模式：返回当前线程绑定的 stream 对
            // 每个查询占 2 条 stream（双缓冲），base = slot * 2
            size_t base = static_cast<size_t>(concurrent_slot_) * 2;
            size_t i = base + idx;
            if (i >= concurrent_streams_.size()) {
                throw std::out_of_range(
                    std::string("GpuStreamManager::get_stream concurrent slot=") +
                    std::to_string(concurrent_slot_) + " idx=" + std::to_string(idx) +
                    " out of range (concurrent_streams=" +
                    std::to_string(concurrent_streams_.size()) + ")");
            }
            return concurrent_streams_[i];
        }
        // 非并发模式：原有 2-stream 行为
        check_stream_idx(idx, "get_stream");
        return streams_[idx];
    }

    // 在指定 stream 上 record event。
    // stream_idx 指定在哪个 stream 上 record，event_idx 指定 record 到哪个 event。
    // event_idx 范围 0..num_streams-1（每个 stream 一个 event）。
    // 注意：event 仅用于原有 2-stream 流水线同步，并发模式下不使用 event。
    void record_event(size_t stream_idx, size_t event_idx) {
        check_stream_idx(stream_idx, "record_event");
        check_event_idx(event_idx, "record_event");
        // event 仅绑定到原有 2-stream 池（并发模式不用 event）
        cudaError_t err = cudaEventRecord(events_[event_idx], streams_[stream_idx]);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("GpuStreamManager::record_event failed: ") +
                cudaGetErrorString(err));
        }
    }

    // 让指定 stream 等待某个 event 完成（阻塞该 stream 直到 event 触发）。
    void wait_event(size_t stream_idx, size_t event_idx) {
        check_stream_idx(stream_idx, "wait_event");
        check_event_idx(event_idx, "wait_event");
        cudaError_t err = cudaStreamWaitEvent(streams_[stream_idx],
                                              events_[event_idx], 0);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("GpuStreamManager::wait_event failed: ") +
                cudaGetErrorString(err));
        }
    }

    // 同步指定 stream（阻塞 host 直到该 stream 上所有工作完成）。
    // 并发模式下同步当前线程绑定的并发 stream；非并发模式同步原有 2-stream 池。
    void synchronize(size_t stream_idx) {
        check_stream_idx(stream_idx, "synchronize");
        cudaStream_t s = get_stream(stream_idx);
        cudaError_t err = cudaStreamSynchronize(s);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("GpuStreamManager::synchronize failed: ") +
                cudaGetErrorString(err));
        }
    }

    // 同步所有 stream（阻塞 host 直到所有 stream 完成）。
    // 并发模式下仅同步当前线程绑定的 2 条并发 stream（每个查询只关心自己的 stream）；
    // 非并发模式同步原有 2-stream 池（保持向后兼容）。
    void synchronize_all() {
        if (concurrent_slot_ >= 0 && !concurrent_streams_.empty()) {
            // 并发模式：同步当前线程的 2 条 stream
            for (size_t i = 0; i < 2; i++) {
                cudaStream_t s = get_stream(i);
                cudaError_t err = cudaStreamSynchronize(s);
                if (err != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("GpuStreamManager::synchronize_all (concurrent) failed at stream ") +
                        std::to_string(i) + ": " + cudaGetErrorString(err));
                }
            }
            return;
        }
        // 非并发模式：同步原有 2-stream 池
        for (size_t i = 0; i < streams_.size(); ++i) {
            cudaError_t err = cudaStreamSynchronize(streams_[i]);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("GpuStreamManager::synchronize_all failed at stream ") +
                    std::to_string(i) + ": " + cudaGetErrorString(err));
            }
        }
    }

    // stream 数量（默认 2，用于双缓冲）。
    size_t num_streams() const { return streams_.size(); }

    // 获取 event 句柄（仅供高级用法直接操作，如外部 cudaEventQuery）。
    cudaEvent_t get_event(size_t event_idx) {
        check_event_idx(event_idx, "get_event");
        return events_[event_idx];
    }

    // ===================== Task 4: 多查询并发 stream 池 API =====================

    // 配置最大并发数（重建并发 stream 池）。
    // n 为支持的并发查询数；内部创建 2*n 条 stream（每查询 2 条用于双缓冲）。
    // 必须在并发查询启动前调用；n <= 0 抛异常。
    void set_max_concurrency(size_t n) {
        if (n == 0) {
            throw std::invalid_argument("GpuStreamManager::set_max_concurrency: n must be > 0");
        }
        if (n == max_concurrency_) return;
        // 销毁旧并发 stream 池
        for (size_t i = 0; i < concurrent_streams_.size(); i++) {
            cudaStreamDestroy(concurrent_streams_[i]);
        }
        concurrent_streams_.clear();
        max_concurrency_ = n;
        create_concurrent_streams();
    }

    // 获取最大并发数（默认 4）
    size_t get_max_concurrency() const { return max_concurrency_; }

    // 并发 stream 池中 stream 总数（= 2 * max_concurrency）
    size_t num_concurrent_streams() const { return concurrent_streams_.size(); }

    // 直接按索引获取并发 stream（高级用法，供测试/benchmark 直接操作）
    cudaStream_t get_concurrent_stream(size_t idx) {
        if (idx >= concurrent_streams_.size()) {
            throw std::out_of_range(
                std::string("GpuStreamManager::get_concurrent_stream idx=") +
                std::to_string(idx) + " out of range (concurrent_streams=" +
                std::to_string(concurrent_streams_.size()) + ")");
        }
        return concurrent_streams_[idx];
    }

    // 同步所有并发 stream（阻塞 host 直到所有并发 stream 完成）。
    // 供 execute_concurrent 在所有工作线程 join 后调用，确保 GPU 工作全部完成。
    void synchronize_all_concurrent() {
        for (size_t i = 0; i < concurrent_streams_.size(); i++) {
            cudaError_t err = cudaStreamSynchronize(concurrent_streams_[i]);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("GpuStreamManager::synchronize_all_concurrent failed at stream ") +
                    std::to_string(i) + ": " + cudaGetErrorString(err));
            }
        }
    }

    // 设置当前线程的并发 slot（0..max_concurrency-1）。
    // 设置后，本线程的 get_stream(0/1) 返回该 slot 绑定的 2 条并发 stream。
    // slot >= max_concurrency_ 抛异常。
    void set_concurrent_slot(int slot) {
        if (slot < 0) {
            concurrent_slot_ = -1;
            return;
        }
        if (static_cast<size_t>(slot) >= max_concurrency_) {
            throw std::out_of_range(
                std::string("GpuStreamManager::set_concurrent_slot slot=") +
                std::to_string(slot) + " >= max_concurrency=" +
                std::to_string(max_concurrency_));
        }
        concurrent_slot_ = slot;
    }

    // 获取当前线程的并发 slot（-1 表示非并发模式）
    int get_concurrent_slot() const { return concurrent_slot_; }

    // 清除当前线程的并发 slot（恢复非并发模式）
    void clear_concurrent_slot() { concurrent_slot_ = -1; }

private:
    GpuStreamManager() {
        const size_t kNumStreams = 2;  // 双缓冲流水线所需
        streams_.resize(kNumStreams);
        events_.resize(kNumStreams);

        // 创建 stream：cudaStreamNonBlocking 避免与默认 stream 隐式同步
        for (size_t i = 0; i < kNumStreams; ++i) {
            cudaError_t err = cudaStreamCreateWithFlags(&streams_[i],
                                                        cudaStreamNonBlocking);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("GpuStreamManager init: cudaStreamCreateWithFlags failed at ") +
                    std::to_string(i) + ": " + cudaGetErrorString(err));
            }
        }

        // 创建 event：cudaEventDisableTiming，仅用于同步无需计时，比 cudaEventDefault 更高效
        for (size_t i = 0; i < kNumStreams; ++i) {
            cudaError_t err = cudaEventCreateWithFlags(&events_[i],
                                                       cudaEventDisableTiming);
            if (err != cudaSuccess) {
                // 析构已创建的 stream，避免泄漏
                for (size_t j = 0; j < i; ++j) {
                    cudaEventDestroy(events_[j]);
                }
                for (size_t j = 0; j < kNumStreams; ++j) {
                    cudaStreamDestroy(streams_[j]);
                }
                throw std::runtime_error(
                    std::string("GpuStreamManager init: cudaEventCreateWithFlags failed at ") +
                    std::to_string(i) + ": " + cudaGetErrorString(err));
            }
        }

        // Task 4: 创建并发 stream 池（默认 4 并发 = 8 stream）
        create_concurrent_streams();
    }

    ~GpuStreamManager() {
        // 销毁所有 event 和 stream。
        // cudaEventDestroy / cudaStreamDestroy 在 stream 仍有未完成工作时不会立即释放，
        // 而是等 stream 完成后异步回收，调用本身不会阻塞。
        for (size_t i = 0; i < events_.size(); ++i) {
            cudaEventDestroy(events_[i]);
        }
        for (size_t i = 0; i < streams_.size(); ++i) {
            cudaStreamDestroy(streams_[i]);
        }
        // 销毁并发 stream 池
        for (size_t i = 0; i < concurrent_streams_.size(); ++i) {
            cudaStreamDestroy(concurrent_streams_[i]);
        }
    }

    // 禁止拷贝和移动（单例）
    GpuStreamManager(const GpuStreamManager&) = delete;
    GpuStreamManager& operator=(const GpuStreamManager&) = delete;
    GpuStreamManager(GpuStreamManager&&) = delete;
    GpuStreamManager& operator=(GpuStreamManager&&) = delete;

    // 创建并发 stream 池（2 * max_concurrency_ 条 stream）
    void create_concurrent_streams() {
        size_t need = max_concurrency_ * 2;
        concurrent_streams_.resize(need);
        for (size_t i = 0; i < need; ++i) {
            cudaError_t err = cudaStreamCreateWithFlags(&concurrent_streams_[i],
                                                        cudaStreamNonBlocking);
            if (err != cudaSuccess) {
                // 析构已创建的并发 stream
                for (size_t j = 0; j < i; ++j) {
                    cudaStreamDestroy(concurrent_streams_[j]);
                }
                concurrent_streams_.clear();
                throw std::runtime_error(
                    std::string("GpuStreamManager: create_concurrent_streams failed at ") +
                    std::to_string(i) + ": " + cudaGetErrorString(err));
            }
        }
    }

    // 越界检查辅助函数
    void check_stream_idx(size_t idx, const char* ctx) const {
        if (idx >= streams_.size()) {
            throw std::out_of_range(
                std::string("GpuStreamManager::") + ctx +
                " stream_idx=" + std::to_string(idx) +
                " out of range (num_streams=" +
                std::to_string(streams_.size()) + ")");
        }
    }

    void check_event_idx(size_t idx, const char* ctx) const {
        if (idx >= events_.size()) {
            throw std::out_of_range(
                std::string("GpuStreamManager::") + ctx +
                " event_idx=" + std::to_string(idx) +
                " out of range (num_events=" +
                std::to_string(events_.size()) + ")");
        }
    }

    std::vector<cudaStream_t> streams_;   // 2 个 stream（双缓冲流水线）
    std::vector<cudaEvent_t> events_;     // 2 个 event（每个 stream 一个）

    // Task 4: 并发 stream 池
    // 大小 = 2 * max_concurrency_，每 2 条 stream 服务一个并发查询
    std::vector<cudaStream_t> concurrent_streams_;
    size_t max_concurrency_ = 4;          // 默认 4 并发查询

    // 线程局部：当前线程绑定的并发 slot
    // -1 = 非并发模式（使用原有 2-stream 池）；0..max_concurrency_-1 = 并发 slot
    static thread_local int concurrent_slot_;
};

// C++17 inline 定义：允许在头文件中定义 thread_local 静态成员，避免 ODR 违规
inline thread_local int GpuStreamManager::concurrent_slot_ = -1;

}  // namespace lightningdb
