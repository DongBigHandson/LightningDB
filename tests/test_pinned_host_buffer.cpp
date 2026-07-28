// Task 1 (gpu-chunk-pipeline): PinnedHostBuffer 单元测试
//
// 测试覆盖：
//   1. AllocAndSize           — 构造函数分配正确，size() 符合预期
//   2. DefaultConstructor      — 默认构造为空 buffer（ptr=nullptr, size=0）
//   3. DataReadWrite           — data() 指针可读写，数据正确
//   4. ResizeGrow              — resize 从小到大触发重新分配
//   5. ResizeNoShrink          — resize 到 <= size_ 时不缩容（容量不变）
//   6. MoveConstructor         — 移动构造后源对象置空，目标对象接管资源
//   7. MoveAssign              — 移动赋值语义正确
//   8. H2DCopyCorrectness      — pinned memory 作为 cudaMemcpy 源，拷贝到 GPU 后读回一致
//   9. LargeAllocation         — 分配较大 buffer（64MB）验证不报错
//
// 说明：
//   - PinnedHostBuffer 是 header-only 模板，测试用 int64_t 实例化
//   - H2D 测试需要分配 GPU 显存，用 cudaMalloc/cudaMemcpy（同步语义）
//   - 链接 lightningdb_gpu 以引入 CUDA runtime 依赖

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "gpu/memory/pinned_host_buffer.cuh"

namespace lightningdb {

// ===================== 测试用例 =====================

// 测试构造函数分配 + size() 正确
TEST(PinnedHostBufferTest, AllocAndSize) {
    PinnedHostBuffer<int64_t> buf(1000);
    EXPECT_NE(buf.data(), nullptr);
    EXPECT_EQ(buf.size(), 1000u);
}

// 测试默认构造为空 buffer
TEST(PinnedHostBufferTest, DefaultConstructor) {
    PinnedHostBuffer<int64_t> buf;
    EXPECT_EQ(buf.data(), nullptr);
    EXPECT_EQ(buf.size(), 0u);
}

// 测试 data() 指针可读写，数据正确
TEST(PinnedHostBufferTest, DataReadWrite) {
    PinnedHostBuffer<int32_t> buf(256);
    ASSERT_NE(buf.data(), nullptr);
    // 写入数据
    for (size_t i = 0; i < buf.size(); ++i) {
        buf.data()[i] = static_cast<int32_t>(i * 2);
    }
    // 读回验证
    for (size_t i = 0; i < buf.size(); ++i) {
        EXPECT_EQ(buf.data()[i], static_cast<int32_t>(i * 2));
    }
}

// 测试 resize：从小到大触发重新分配
TEST(PinnedHostBufferTest, ResizeGrow) {
    PinnedHostBuffer<int64_t> buf(100);
    ASSERT_EQ(buf.size(), 100u);
    // 写入标记数据
    for (size_t i = 0; i < buf.size(); ++i) {
        buf.data()[i] = static_cast<int64_t>(i);
    }
    // 扩容到 500
    buf.resize(500);
    EXPECT_EQ(buf.size(), 500u);
    ASSERT_NE(buf.data(), nullptr);
    // 扩容后写入新数据验证可用
    for (size_t i = 0; i < buf.size(); ++i) {
        buf.data()[i] = static_cast<int64_t>(i + 1);
    }
    for (size_t i = 0; i < buf.size(); ++i) {
        EXPECT_EQ(buf.data()[i], static_cast<int64_t>(i + 1));
    }
}

// 测试 resize：n <= size_ 时不缩容
TEST(PinnedHostBufferTest, ResizeNoShrink) {
    PinnedHostBuffer<int64_t> buf(200);
    ASSERT_EQ(buf.size(), 200u);
    int64_t* old_ptr = buf.data();
    ASSERT_NE(old_ptr, nullptr);

    // resize 到更小值：容量应保持不变
    buf.resize(100);
    EXPECT_EQ(buf.size(), 200u);  // size_ 不变（不缩容）
    EXPECT_EQ(buf.data(), old_ptr);  // 指针不变（未重新分配）

    // resize 到相同值：容量不变
    buf.resize(200);
    EXPECT_EQ(buf.size(), 200u);
    EXPECT_EQ(buf.data(), old_ptr);
}

// 测试移动构造函数
TEST(PinnedHostBufferTest, MoveConstructor) {
    PinnedHostBuffer<int64_t> buf(500);
    ASSERT_NE(buf.data(), nullptr);
    ASSERT_EQ(buf.size(), 500u);
    int64_t* old_ptr = buf.data();

    // 写入数据
    for (size_t i = 0; i < buf.size(); ++i) {
        buf.data()[i] = static_cast<int64_t>(i + 7);
    }

    // 移动构造
    PinnedHostBuffer<int64_t> moved(std::move(buf));
    // 目标对象接管资源
    EXPECT_EQ(moved.size(), 500u);
    EXPECT_EQ(moved.data(), old_ptr);  // 指针转移
    // 源对象置空
    EXPECT_EQ(buf.data(), nullptr);
    EXPECT_EQ(buf.size(), 0u);

    // 验证数据完整
    for (size_t i = 0; i < moved.size(); ++i) {
        EXPECT_EQ(moved.data()[i], static_cast<int64_t>(i + 7));
    }
}

// 测试移动赋值
TEST(PinnedHostBufferTest, MoveAssign) {
    PinnedHostBuffer<int64_t> buf(300);
    ASSERT_NE(buf.data(), nullptr);
    ASSERT_EQ(buf.size(), 300u);
    int64_t* old_ptr = buf.data();

    for (size_t i = 0; i < buf.size(); ++i) {
        buf.data()[i] = static_cast<int64_t>(i * 3);
    }

    PinnedHostBuffer<int64_t> target;
    ASSERT_EQ(target.data(), nullptr);
    ASSERT_EQ(target.size(), 0u);

    // 移动赋值
    target = std::move(buf);
    EXPECT_EQ(target.size(), 300u);
    EXPECT_EQ(target.data(), old_ptr);
    EXPECT_EQ(buf.data(), nullptr);
    EXPECT_EQ(buf.size(), 0u);

    // 验证数据完整
    for (size_t i = 0; i < target.size(); ++i) {
        EXPECT_EQ(target.data()[i], static_cast<int64_t>(i * 3));
    }
}

// 测试移动赋值的自赋值安全
TEST(PinnedHostBufferTest, MoveSelfAssign) {
    PinnedHostBuffer<int64_t> buf(100);
    ASSERT_NE(buf.data(), nullptr);
    int64_t* old_ptr = buf.data();

    // 自赋值应安全（noexcept 路径）
    buf = std::move(buf);
    // 自赋值后对象仍应有效（指针未释放）
    EXPECT_NE(buf.data(), nullptr);
    EXPECT_EQ(buf.size(), 100u);
}

// 测试 H2D 拷贝：pinned memory 作为 cudaMemcpy 源，拷到 GPU 再读回
TEST(PinnedHostBufferTest, H2DCopyCorrectness) {
    const size_t N = 4096;
    PinnedHostBuffer<int64_t> host_buf(N);
    ASSERT_NE(host_buf.data(), nullptr);

    // 写入测试数据
    for (size_t i = 0; i < N; ++i) {
        host_buf.data()[i] = static_cast<int64_t>(i * i);
    }

    // 分配 GPU 显存
    int64_t* d_buf = nullptr;
    ASSERT_EQ(cudaMalloc(&d_buf, N * sizeof(int64_t)), cudaSuccess);

    // H2D 拷贝（pinned memory 作为源）
    ASSERT_EQ(cudaMemcpy(d_buf, host_buf.data(), N * sizeof(int64_t),
                         cudaMemcpyHostToDevice), cudaSuccess);

    // 分配接收 buffer（pinned，便于 D2H）
    PinnedHostBuffer<int64_t> recv_buf(N);
    ASSERT_NE(recv_buf.data(), nullptr);

    // D2H 拷贝
    ASSERT_EQ(cudaMemcpy(recv_buf.data(), d_buf, N * sizeof(int64_t),
                         cudaMemcpyDeviceToHost), cudaSuccess);

    // 验证数据一致
    for (size_t i = 0; i < N; ++i) {
        EXPECT_EQ(recv_buf.data()[i], static_cast<int64_t>(i * i));
    }

    cudaFree(d_buf);
}

// 测试较大分配（64MB）不报错
TEST(PinnedHostBufferTest, LargeAllocation) {
    const size_t N = 8 * 1024 * 1024;  // 8M 个 int64_t = 64MB
    PinnedHostBuffer<int64_t> buf(N);
    EXPECT_NE(buf.data(), nullptr);
    EXPECT_EQ(buf.size(), N);

    // 简单写入/读取首尾元素验证可用
    buf.data()[0] = 0x123456789ABCDEF0LL;
    buf.data()[N - 1] = 0xFEDCBA9876543210LL;
    EXPECT_EQ(buf.data()[0], 0x123456789ABCDEF0LL);
    EXPECT_EQ(buf.data()[N - 1], 0xFEDCBA9876543210LL);
}

}  // namespace lightningdb
