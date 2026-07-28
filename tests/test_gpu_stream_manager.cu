// Task 2.2: GpuStreamManager 单元测试
//
// 测试覆盖：
//   1. SingletonAndStreamCount   — 单例可用，num_streams()==2
//   2. GetStreamValid            — get_stream(0)/(1) 返回有效句柄，get_stream(2) 越界抛异常
//   3. GetEventValid             — get_event(0)/(1) 返回有效句柄，get_event(2) 越界抛异常
//   4. StreamSync                — stream 0 launch kernel + record event，stream 1 wait event
//                                  后读回数据，验证 stream 1 在 stream 0 之后执行（结果正确）
//   5. SynchronizeAndSynchronizeAll — synchronize(0)/(1)/synchronize_all() 不抛异常
//   6. RecordWaitEventNoThrow    — record_event/wait_event 接口可用
//
// 说明：
// - 测试中直接用 cudaMallocAsync/cudaFreeAsync（与 GpuStreamManager 同一套异步 API）
// - 跨 stream 同步通过 cudaEventRecord + cudaStreamWaitEvent 实现，验证流水线同步原语正确

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include "gpu/stream/stream_manager.cuh"

namespace {

// 简单 kernel：对 device 数组每个元素 +1
__global__ void add_one_kernel(int* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] += 1;
}

// 简单 kernel：把 device 数组每个元素设为指定值
__global__ void set_value_kernel(int* d, int n, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}

}  // namespace

namespace lightningdb {

// ===================== 测试用例 =====================

// 测试单例可用 + stream 数量正确
TEST(GpuStreamManagerTest, SingletonAndStreamCount) {
    auto& mgr1 = GpuStreamManager::instance();
    auto& mgr2 = GpuStreamManager::instance();
    // Meyers singleton：两次 instance() 应返回同一对象
    EXPECT_EQ(&mgr1, &mgr2);
    // 默认 2 个 stream（双缓冲流水线所需）
    EXPECT_EQ(mgr1.num_streams(), 2u);
}

// 测试 get_stream 索引边界
TEST(GpuStreamManagerTest, GetStreamValid) {
    auto& mgr = GpuStreamManager::instance();
    cudaStream_t s0 = mgr.get_stream(0);
    cudaStream_t s1 = mgr.get_stream(1);
    // 两个 stream 应该都是有效句柄（非 nullptr，且不等于默认 stream 句柄 0）
    EXPECT_NE(s0, nullptr);
    EXPECT_NE(s1, nullptr);
    // 两个 stream 应该是不同的句柄
    EXPECT_NE(s0, s1);
    // 默认参数 idx=0 应该返回 stream 0
    EXPECT_EQ(mgr.get_stream(), s0);
    // 越界访问应该抛 std::out_of_range
    EXPECT_THROW(mgr.get_stream(2), std::out_of_range);
    EXPECT_THROW(mgr.get_stream(100), std::out_of_range);
}

// 测试 get_event 索引边界
TEST(GpuStreamManagerTest, GetEventValid) {
    auto& mgr = GpuStreamManager::instance();
    cudaEvent_t e0 = mgr.get_event(0);
    cudaEvent_t e1 = mgr.get_event(1);
    EXPECT_NE(e0, nullptr);
    EXPECT_NE(e1, nullptr);
    EXPECT_NE(e0, e1);
    // 越界访问应该抛 std::out_of_range
    EXPECT_THROW(mgr.get_event(2), std::out_of_range);
    EXPECT_THROW(mgr.get_event(100), std::out_of_range);
}

// 测试 record_event / wait_event 不抛异常（基础可用性）
TEST(GpuStreamManagerTest, RecordWaitEventNoThrow) {
    auto& mgr = GpuStreamManager::instance();
    // 在 stream 0 上 record event 0
    EXPECT_NO_THROW(mgr.record_event(0, 0));
    // 在 stream 1 上 record event 1
    EXPECT_NO_THROW(mgr.record_event(1, 1));
    // stream 0 等待 event 1
    EXPECT_NO_THROW(mgr.wait_event(0, 1));
    // stream 1 等待 event 0
    EXPECT_NO_THROW(mgr.wait_event(1, 0));
    // 同步确保后续测试不受影响
    EXPECT_NO_THROW(mgr.synchronize_all());

    // 越界应抛异常
    EXPECT_THROW(mgr.record_event(2, 0), std::out_of_range);
    EXPECT_THROW(mgr.record_event(0, 2), std::out_of_range);
    EXPECT_THROW(mgr.wait_event(2, 0), std::out_of_range);
    EXPECT_THROW(mgr.wait_event(0, 2), std::out_of_range);
}

// 核心测试：验证 stream/event 同步逻辑
// stream 0 launch kernel 写入数据，record event 0；
// stream 1 wait event 0，再读回数据。若同步逻辑正确，读到的应是 stream 0 写入后的值。
TEST(GpuStreamManagerTest, StreamSync) {
    auto& mgr = GpuStreamManager::instance();
    EXPECT_EQ(mgr.num_streams(), 2u);

    cudaStream_t s0 = mgr.get_stream(0);
    cudaStream_t s1 = mgr.get_stream(1);

    // 在 stream 0 上分配 + 初始化为 0
    int* d_a = nullptr;
    ASSERT_EQ(cudaMallocAsync(&d_a, sizeof(int), s0), cudaSuccess);
    int zero = 0;
    ASSERT_EQ(cudaMemcpyAsync(d_a, &zero, sizeof(int),
                              cudaMemcpyHostToDevice, s0), cudaSuccess);
    // 在 stream 0 上 launch kernel：d_a[0] += 1（结果应为 1）
    add_one_kernel<<<1, 1, 0, s0>>>(d_a, 1);

    // 在 stream 0 上 record event 0
    EXPECT_NO_THROW(mgr.record_event(0, 0));

    // stream 1 等待 event 0（确保 stream 0 的计算完成后再读）
    EXPECT_NO_THROW(mgr.wait_event(1, 0));

    // 在 stream 1 上读回数据
    int result = -1;
    ASSERT_EQ(cudaMemcpyAsync(&result, d_a, sizeof(int),
                              cudaMemcpyDeviceToHost, s1), cudaSuccess);
    EXPECT_NO_THROW(mgr.synchronize(1));

    // 验证 stream 0 的计算已完成，stream 1 读到正确结果
    EXPECT_EQ(result, 1);

    // 释放（绑定到 s0）
    cudaFreeAsync(d_a, s0);
    EXPECT_NO_THROW(mgr.synchronize_all());
}

// 反例测试：不使用 wait_event 时，stream 1 上的读可能拿到 stream 0 写入前的旧值。
// 这里用 cudaStreamSynchronize(s0) 强制等待 stream 0 完成作为对照，
// 验证"先同步后读"也得到正确结果（佐证 StreamSync 用例的同步逻辑有效）。
TEST(GpuStreamManagerTest, StreamSyncControlFlow) {
    auto& mgr = GpuStreamManager::instance();
    cudaStream_t s0 = mgr.get_stream(0);
    cudaStream_t s1 = mgr.get_stream(1);

    int* d_a = nullptr;
    ASSERT_EQ(cudaMallocAsync(&d_a, sizeof(int), s0), cudaSuccess);
    int v = 41;
    ASSERT_EQ(cudaMemcpyAsync(d_a, &v, sizeof(int),
                              cudaMemcpyHostToDevice, s0), cudaSuccess);
    // set d_a[0] = 100
    set_value_kernel<<<1, 1, 0, s0>>>(d_a, 1, 100);
    // 显式同步 stream 0
    EXPECT_NO_THROW(mgr.synchronize(0));

    // stream 1 读回
    int result = -1;
    ASSERT_EQ(cudaMemcpyAsync(&result, d_a, sizeof(int),
                              cudaMemcpyDeviceToHost, s1), cudaSuccess);
    EXPECT_NO_THROW(mgr.synchronize(1));

    EXPECT_EQ(result, 100);

    cudaFreeAsync(d_a, s0);
    EXPECT_NO_THROW(mgr.synchronize_all());
}

// 测试 synchronize / synchronize_all 不抛异常
TEST(GpuStreamManagerTest, SynchronizeAndSynchronizeAll) {
    auto& mgr = GpuStreamManager::instance();
    // 同步单个 stream
    EXPECT_NO_THROW(mgr.synchronize(0));
    EXPECT_NO_THROW(mgr.synchronize(1));
    // 同步所有 stream
    EXPECT_NO_THROW(mgr.synchronize_all());
    // 越界同步应抛异常
    EXPECT_THROW(mgr.synchronize(2), std::out_of_range);
}

// 双向 event 同步测试：stream 0 → event 0 → stream 1 → event 1 → stream 0
// 验证 event 可重用且双向同步正确
TEST(GpuStreamManagerTest, BidirectionalEventSync) {
    auto& mgr = GpuStreamManager::instance();
    cudaStream_t s0 = mgr.get_stream(0);
    cudaStream_t s1 = mgr.get_stream(1);

    int* d_a = nullptr;
    ASSERT_EQ(cudaMallocAsync(&d_a, sizeof(int), s0), cudaSuccess);
    int zero = 0;
    ASSERT_EQ(cudaMemcpyAsync(d_a, &zero, sizeof(int),
                              cudaMemcpyHostToDevice, s0), cudaSuccess);
    // stream 0: d_a[0] += 10
    set_value_kernel<<<1, 1, 0, s0>>>(d_a, 1, 10);
    // event 0 在 stream 0
    EXPECT_NO_THROW(mgr.record_event(0, 0));
    // stream 1 等 event 0
    EXPECT_NO_THROW(mgr.wait_event(1, 0));
    // stream 1: d_a[0] += 5（在 10 基础上）
    add_one_kernel<<<1, 1, 0, s1>>>(d_a, 1);
    add_one_kernel<<<1, 1, 0, s1>>>(d_a, 1);
    add_one_kernel<<<1, 1, 0, s1>>>(d_a, 1);
    add_one_kernel<<<1, 1, 0, s1>>>(d_a, 1);
    add_one_kernel<<<1, 1, 0, s1>>>(d_a, 1);
    // event 1 在 stream 1
    EXPECT_NO_THROW(mgr.record_event(1, 1));
    // stream 0 等 event 1（形成回环）
    EXPECT_NO_THROW(mgr.wait_event(0, 1));
    // 在 stream 0 上读回
    int result = -1;
    ASSERT_EQ(cudaMemcpyAsync(&result, d_a, sizeof(int),
                              cudaMemcpyDeviceToHost, s0), cudaSuccess);
    EXPECT_NO_THROW(mgr.synchronize(0));

    // 10 + 5 = 15
    EXPECT_EQ(result, 15);

    cudaFreeAsync(d_a, s0);
    EXPECT_NO_THROW(mgr.synchronize_all());
}

}  // namespace lightningdb
