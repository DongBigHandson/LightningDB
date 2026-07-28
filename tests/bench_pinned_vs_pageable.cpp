// Task 1.3 (gpu-chunk-pipeline): Pinned vs Pageable H2D 带宽对比 benchmark
//
// 目的：验证 cudaMallocHost 分配的 pinned memory 在 H2D 拷贝上比
//       普通 new/malloc 分配的 pageable memory 有显著带宽提升。
//
// 方法：
//   - 分配 240MB pinned buffer（cudaMallocHost）和 240MB pageable buffer（new）
//   - 各用 cudaMemcpy 拷贝到 GPU，跑 10 次
//   - 同时用 CPU 端 std::chrono（wall-clock）和 CUDA event（GPU 端）计时
//   - 计算平均带宽（GB/s）
//   - 预期：pinned 比 pageable 快 1.5-2x
//
// 计时说明：
//   同步 cudaMemcpy 对 pageable memory 需要：CPU 拷到驱动 staging buffer + GPU DMA。
//   CUDA event 只测 GPU 端时间（DMA），会漏掉 CPU staging 开销；
//   因此以 CPU 端 wall-clock 时间为准计算真实带宽。
//
// 注：此为临时验证程序，数据记录后可删除。

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#include "gpu/memory/pinned_host_buffer.cuh"

namespace {

// CPU 端高精度计时：测量同步 cudaMemcpy 的完整 wall-clock 耗时（毫秒）
double measure_h2d_wallclock_ms(const void* host_ptr, void* device_ptr,
                                size_t bytes) {
    auto t0 = std::chrono::high_resolution_clock::now();
    cudaMemcpy(device_ptr, host_ptr, bytes, cudaMemcpyHostToDevice);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// GPU 端 CUDA event 计时（仅 DMA 时间，不含 CPU staging 开销）
float measure_h2d_event_ms(const void* host_ptr, void* device_ptr, size_t bytes,
                           cudaEvent_t start, cudaEvent_t stop) {
    cudaEventRecord(start, 0);
    cudaMemcpy(device_ptr, host_ptr, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

}  // namespace

int main() {
    // 240 MB
    const size_t BYTES = 240ULL * 1024 * 1024;
    const size_t N = BYTES / sizeof(int64_t);  // 30M 个 int64_t
    const int RUNS = 10;

    std::printf("=== Pinned vs Pageable H2D Bandwidth ===\n");
    std::printf("Buffer size: %zu MB (%zu elements)\n", BYTES / (1024 * 1024), N);
    std::printf("Runs: %d\n\n", RUNS);

    // 1. 分配 pinned buffer（通过 PinnedHostBuffer RAII）
    lightningdb::PinnedHostBuffer<int64_t> pinned_buf(N);
    if (pinned_buf.data() == nullptr) {
        std::fprintf(stderr, "PinnedHostBuffer allocation failed\n");
        return 1;
    }
    // 填充数据（避免全零的潜在优化）
    for (size_t i = 0; i < N; ++i) {
        pinned_buf.data()[i] = static_cast<int64_t>(i);
    }

    // 2. 分配 pageable buffer（普通 new）
    int64_t* pageable_buf = new int64_t[N];
    if (pageable_buf == nullptr) {
        std::fprintf(stderr, "pageable allocation failed\n");
        return 1;
    }
    for (size_t i = 0; i < N; ++i) {
        pageable_buf[i] = static_cast<int64_t>(i);
    }

    // 3. 分配 GPU 显存
    void* d_buf = nullptr;
    if (cudaMalloc(&d_buf, BYTES) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        delete[] pageable_buf;
        return 1;
    }

    // 4. 创建 CUDA event 用于 GPU 端计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 5. Warmup（预热，避免首次调用的开销干扰）
    cudaMemcpy(d_buf, pinned_buf.data(), BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_buf, pageable_buf, BYTES, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    double gb = static_cast<double>(BYTES) / (1024.0 * 1024 * 1024);

    // 6. 测量 pinned H2D（CPU wall-clock + GPU event 双计时）
    double pinned_wall_total = 0.0, pinned_wall_min = 1e9;
    double pinned_evt_total = 0.0,  pinned_evt_min = 1e9;
    for (int i = 0; i < RUNS; ++i) {
        double wms = measure_h2d_wallclock_ms(pinned_buf.data(), d_buf, BYTES);
        float ems = measure_h2d_event_ms(pinned_buf.data(), d_buf, BYTES, start, stop);
        pinned_wall_total += wms;  if (wms < pinned_wall_min) pinned_wall_min = wms;
        pinned_evt_total  += ems;  if (ems < pinned_evt_min)  pinned_evt_min  = ems;
    }
    double pinned_wall_avg = pinned_wall_total / RUNS;
    double pinned_evt_avg  = pinned_evt_total  / RUNS;
    double pinned_wall_bw  = gb / (pinned_wall_avg / 1000.0);
    double pinned_evt_bw   = gb / (pinned_evt_avg  / 1000.0);

    // 7. 测量 pageable H2D
    double page_wall_total = 0.0, page_wall_min = 1e9;
    double page_evt_total  = 0.0, page_evt_min  = 1e9;
    for (int i = 0; i < RUNS; ++i) {
        double wms = measure_h2d_wallclock_ms(pageable_buf, d_buf, BYTES);
        float ems = measure_h2d_event_ms(pageable_buf, d_buf, BYTES, start, stop);
        page_wall_total += wms;  if (wms < page_wall_min) page_wall_min = wms;
        page_evt_total  += ems;  if (ems < page_evt_min)  page_evt_min  = ems;
    }
    double page_wall_avg = page_wall_total / RUNS;
    double page_evt_avg  = page_evt_total  / RUNS;
    double page_wall_bw  = gb / (page_wall_avg / 1000.0);
    double page_evt_bw   = gb / (page_evt_avg  / 1000.0);

    // 8. 输出结果
    std::printf("================ RESULTS ================\n");
    std::printf("[CPU wall-clock] (含 CPU staging 开销，反映真实带宽)\n");
    std::printf("  Pinned  : avg %7.3f ms | bw %5.2f GB/s | min %7.3f ms\n",
                pinned_wall_avg, pinned_wall_bw, pinned_wall_min);
    std::printf("  Pageable: avg %7.3f ms | bw %5.2f GB/s | min %7.3f ms\n",
                page_wall_avg, page_wall_bw, page_wall_min);
    std::printf("  Speedup : %.2fx   (bandwidth +%.1f%%)\n\n",
                page_wall_avg / pinned_wall_avg,
                (pinned_wall_bw - page_wall_bw) / page_wall_bw * 100.0);

    std::printf("[GPU event]      (仅 DMA 时间，不含 CPU staging)\n");
    std::printf("  Pinned  : avg %7.3f ms | bw %5.2f GB/s | min %7.3f ms\n",
                pinned_evt_avg, pinned_evt_bw, pinned_evt_min);
    std::printf("  Pageable: avg %7.3f ms | bw %5.2f GB/s | min %7.3f ms\n",
                page_evt_avg, page_evt_bw, page_evt_min);
    std::printf("  Speedup : %.2fx\n\n", page_evt_avg / pinned_evt_avg);

    std::printf("[Conclusion] wall-clock speedup = %.2fx\n",
                page_wall_avg / pinned_wall_avg);

    // 9. 清理
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_buf);
    delete[] pageable_buf;
    // pinned_buf 由 RAII 自动释放

    return 0;
}
