// Task 1 (gpu-data-residency): GpuBufferPool 显存驻留池单元测试
// Task 2 (gpu-data-residency): GpuScanOperator 驻留测试追加在文件末尾
// Task 3 (gpu-data-residency): GpuAggOperator 驻留测试追加在文件末尾
//
// 测试覆盖：
//   1. TestLoadAndGet      — load_column 后 get_column_gpu_ptr 返回非 nullptr 且指针一致
//   2. TestHitMiss          — 首次 load 是 miss，二次 load/get 是 hit
//   3. TestEvict            — evict_column 后 get 返回 nullptr
//   4. TestPin              — pin 的列不被 LRU 淘汰
//   5. TestLRU              — 容量满时淘汰最久未用列
//   6. TestCorrectness      — load 后 GPU 数据与 host 一致（D2H 拷回验证）
//   7. TestSingleton        — 单例可用
// Task 2 追加：
//   8. TestScanResidencyCold    — 首次 Scan 触发 load_column（miss），H2D 发生
//   9. TestScanResidencyHot     — 二次 Scan 命中驻留（hit），无 H2D
//  10. TestScanCorrectness      — 驻留模式下 Scan 结果与原路径一致
//  11. TestScanResidencyDisabled — use_residency=false 不触发 load_column
// Task 3 追加：
//  12. TestAggQ1ResidencyCold — 首次 Q1（SUM/COUNT/MIN/MAX）触发 load，结果正确
//  13. TestAggQ1ResidencyHot  — 二次 Q1 命中驻留，结果正确，无 H2D（miss_count=0）
//  14. TestAggQ2ResidencyHot  — Q2（GROUP BY）命中驻留，结果正确
//  15. TestAggQ3ResidencyHot  — Q3（Filter+GROUP BY）命中驻留，结果正确
//
// 说明：
//   - 每条测试构造独立 GpuBufferPool 实例（小容量）以隔离，避免单例污染
//   - 链接 lightningdb_gpu 引入 CUDA runtime + GpuMemoryPool
//   - 数据类型 int64_t（与 Q1 amount 列一致）

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <vector>

#include <cuda_runtime.h>

#include "executor/agg/gpu_agg_operator.cuh"
#include "executor/expr/expr.h"
#include "executor/filter/gpu_filter_operator.h"
#include "executor/scan/gpu_scan_operator.h"
#include "gpu/memory/gpu_buffer_pool.cuh"
#include "storage/column/column.h"
#include "storage/table/table.h"

namespace lightningdb {

// 每列 1024 个 int64_t = 8192 字节，便于用小容量触发淘汰
static constexpr size_t kRowsPerCol = 1024;
static constexpr size_t kBytesPerCol = kRowsPerCol * sizeof(int64_t);
// 容量设为 2.5 列：可驻留 2 列，第 3 列触发 LRU 淘汰
static constexpr size_t kSmallCapacity = kBytesPerCol * 2 + kBytesPerCol / 2;

// 构造测试用 host 数据
static std::vector<int64_t> make_host_data(size_t n, int64_t base) {
    std::vector<int64_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = base + static_cast<int64_t>(i);
    return v;
}

// ===================== 测试用例 =====================

// 测试 load_column 后可 get 到同一非空指针
TEST(GpuBufferPoolTest, TestLoadAndGet) {
    GpuBufferPool pool(kSmallCapacity);
    auto data = make_host_data(kRowsPerCol, 100);
    int64_t* ptr = pool.load_column(1, 1, data.data(), kRowsPerCol);
    ASSERT_NE(ptr, nullptr);
    int64_t* ptr2 = pool.get_column_gpu_ptr(1, 1);
    EXPECT_EQ(ptr2, ptr);  // 同一列返回同一指针
    EXPECT_EQ(pool.resident_count(), 1u);
    EXPECT_EQ(pool.total_resident_bytes(), kBytesPerCol);
}

// 测试命中/未命中统计：首次 load=miss，二次 load/get=hit
TEST(GpuBufferPoolTest, TestHitMiss) {
    GpuBufferPool pool(kSmallCapacity);
    auto data = make_host_data(kRowsPerCol, 0);
    pool.reset_stats();

    // 首次 load：未命中
    int64_t* p1 = pool.load_column(1, 1, data.data(), kRowsPerCol);
    ASSERT_NE(p1, nullptr);
    EXPECT_EQ(pool.miss_count(), 1u);
    EXPECT_EQ(pool.hit_count(), 0u);

    // 二次 load 同一列：命中，跳过 H2D
    int64_t* p2 = pool.load_column(1, 1, data.data(), kRowsPerCol);
    EXPECT_EQ(p2, p1);
    EXPECT_EQ(pool.miss_count(), 1u);
    EXPECT_EQ(pool.hit_count(), 1u);

    // get 已驻留列：命中
    int64_t* p3 = pool.get_column_gpu_ptr(1, 1);
    EXPECT_EQ(p3, p1);
    EXPECT_EQ(pool.hit_count(), 2u);

    // get 不存在的列：未命中，返回 nullptr
    int64_t* p4 = pool.get_column_gpu_ptr(1, 2);
    EXPECT_EQ(p4, nullptr);
    EXPECT_EQ(pool.miss_count(), 2u);
}

// 测试 evict_column 主动淘汰
TEST(GpuBufferPoolTest, TestEvict) {
    GpuBufferPool pool(kSmallCapacity);
    auto data = make_host_data(kRowsPerCol, 0);
    int64_t* ptr = pool.load_column(1, 1, data.data(), kRowsPerCol);
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(pool.resident_count(), 1u);

    pool.evict_column(1, 1);
    EXPECT_EQ(pool.resident_count(), 0u);
    EXPECT_EQ(pool.total_resident_bytes(), 0u);
    EXPECT_EQ(pool.get_column_gpu_ptr(1, 1), nullptr);

    // 淘汰不存在的列：无操作，不报错
    pool.evict_column(9, 9);
    EXPECT_EQ(pool.resident_count(), 0u);
}

// 测试 pin 的列不被 LRU 淘汰
TEST(GpuBufferPoolTest, TestPin) {
    GpuBufferPool pool(kSmallCapacity);
    auto d1 = make_host_data(kRowsPerCol, 10);
    auto d2 = make_host_data(kRowsPerCol, 20);
    auto d3 = make_host_data(kRowsPerCol, 30);

    // 加载 col1 并 pin，再加载 col2（满 2 列）
    int64_t* p1 = pool.load_column(1, 1, d1.data(), kRowsPerCol);
    ASSERT_NE(p1, nullptr);
    pool.pin_column(1, 1);
    int64_t* p2 = pool.load_column(1, 2, d2.data(), kRowsPerCol);
    ASSERT_NE(p2, nullptr);
    EXPECT_EQ(pool.total_resident_bytes(), kBytesPerCol * 2);

    // 加载 col3：容量不足需淘汰。col1 被 pin，故淘汰次新的 col2
    int64_t* p3 = pool.load_column(1, 3, d3.data(), kRowsPerCol);
    ASSERT_NE(p3, nullptr);

    EXPECT_NE(pool.get_column_gpu_ptr(1, 1), nullptr);  // col1 仍在（pinned）
    EXPECT_EQ(pool.get_column_gpu_ptr(1, 2), nullptr);  // col2 被淘汰
    EXPECT_NE(pool.get_column_gpu_ptr(1, 3), nullptr);  // col3 在
    EXPECT_EQ(pool.total_resident_bytes(), kBytesPerCol * 2);
}

// 测试 LRU：容量满时淘汰最久未用列；访问某列会提升其 recency 使其免于淘汰
TEST(GpuBufferPoolTest, TestLRU) {
    GpuBufferPool pool(kSmallCapacity);
    auto d1 = make_host_data(kRowsPerCol, 1);
    auto d2 = make_host_data(kRowsPerCol, 2);
    auto d3 = make_host_data(kRowsPerCol, 3);

    // 顺序加载 col1、col2（满 2 列），col1 最久未用
    ASSERT_NE(pool.load_column(1, 1, d1.data(), kRowsPerCol), nullptr);
    ASSERT_NE(pool.load_column(1, 2, d2.data(), kRowsPerCol), nullptr);
    EXPECT_EQ(pool.resident_count(), 2u);

    // 加载 col3：容量不足，淘汰 LRU 尾部 col1（最久未用）
    ASSERT_NE(pool.load_column(1, 3, d3.data(), kRowsPerCol), nullptr);
    EXPECT_EQ(pool.resident_count(), 2u);  // 淘汰 1 + 加载 1 = 仍 2 列

    // col1 被淘汰。注意：对不存在列调用 get 是 miss，不影响驻留列的 LRU 顺序
    EXPECT_EQ(pool.get_column_gpu_ptr(1, 1), nullptr);

    // 此时驻留 col2、col3，LRU 顺序：col3（最近）、col2（最久）。
    // 访问 col2 使其变为最近使用，col3 变为最久未用。
    ASSERT_NE(pool.get_column_gpu_ptr(1, 2), nullptr);  // 命中，col2 移到头部

    // 加载 col1：容量不足，淘汰最久未用的 col3（col2 因刚被访问而保留）
    auto d1b = make_host_data(kRowsPerCol, 11);
    ASSERT_NE(pool.load_column(1, 1, d1b.data(), kRowsPerCol), nullptr);
    EXPECT_EQ(pool.resident_count(), 2u);

    EXPECT_EQ(pool.get_column_gpu_ptr(1, 3), nullptr);  // col3 被淘汰
    EXPECT_NE(pool.get_column_gpu_ptr(1, 1), nullptr);  // col1 在
    EXPECT_NE(pool.get_column_gpu_ptr(1, 2), nullptr);  // col2 因被访问过而保留
}

// 测试数据正确性：load 后 GPU 数据与 host 一致（D2H 拷回验证）
TEST(GpuBufferPoolTest, TestCorrectness) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);  // 2GB 默认容量
    const size_t N = 4096;
    std::vector<int64_t> host(N);
    for (size_t i = 0; i < N; ++i) host[i] = static_cast<int64_t>(i * i - 7);

    int64_t* gpu_ptr = pool.load_column(7, 3, host.data(), N);
    ASSERT_NE(gpu_ptr, nullptr);

    // D2H 拷回验证
    std::vector<int64_t> recv(N, 0);
    cudaError_t err = cudaMemcpy(recv.data(), gpu_ptr, N * sizeof(int64_t),
                                 cudaMemcpyDeviceToHost);
    ASSERT_EQ(err, cudaSuccess);

    for (size_t i = 0; i < N; ++i) {
        EXPECT_EQ(recv[i], host[i]) << "数据不一致 @ index " << i;
    }
}

// 测试单例 instance() 可用且稳定
TEST(GpuBufferPoolTest, TestSingleton) {
    GpuBufferPool& a = GpuBufferPool::instance();
    GpuBufferPool& b = GpuBufferPool::instance();
    EXPECT_EQ(&a, &b);  // 同一实例
    EXPECT_GE(a.capacity_bytes(), 1u);
}

// ===================== Task 2: GpuScanOperator 驻留测试 =====================
//
// 测试 GpuScanOperator 在 use_residency=true 时：
//   - 首次 next() 触发 load_column（miss），把 INT64 列加载到 GpuBufferPool
//   - 二次 Scan 命中驻留（hit），不再 load
//   - 驻留模式下 Scan 输出与原路径一致（向后兼容）
//   - use_residency=false 时池中无驻留（走原 H2D 路径）

// 测试用辅助：构造 INT64 列测试表
// schema: {id INT64, v INT64}
// id 列填 0..n-1，v 列填 base..base+n-1
static std::unique_ptr<Table> make_int64_test_table(size_t n, int64_t base) {
    Schema schema({{"id", TypeId::INT64}, {"v", TypeId::INT64}});
    auto table = std::make_unique<Table>("t", std::move(schema));
    for (size_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, static_cast<int64_t>(i));
        c->append_int64(1, base + static_cast<int64_t>(i));
    }
    return table;
}

// TestScanResidencyCold: 首次 Scan 触发 load_column（miss），H2D 发生
// 验证：
//   - 首次 next() 后，id 和 v 列都已驻留到 GpuBufferPool
//   - miss_count 增加（id 和 v 各 miss 一次）
TEST(GpuScanResidencyTest, TestScanResidencyCold) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);
    pool.reset_stats();

    auto table = make_int64_test_table(1024, 100);
    const uint32_t tid = 42;
    GpuScanOperator scan(table.get(), table->schema(), &pool,
                         /*use_residency=*/true, tid);

    // 首次 next() 触发 ensure_resident：v 列未驻留 → load_column (miss + H2D)
    Batch b = scan.next();
    ASSERT_FALSE(b.empty());
    EXPECT_EQ(b.num_rows, 1024u);

    // v 列应已驻留到 GpuBufferPool（col_id=1）
    int64_t* v_ptr = pool.get_column_gpu_ptr(tid, /*col_id=*/1);
    ASSERT_NE(v_ptr, nullptr);
    // id 列也应驻留（col_id=0）
    int64_t* id_ptr = pool.get_column_gpu_ptr(tid, /*col_id=*/0);
    ASSERT_NE(id_ptr, nullptr);

    // 驻留列数：id 和 v 共 2 列
    EXPECT_EQ(pool.resident_count(), 2u);

    // ensure_resident 内部对每列先 get_column_gpu_ptr（miss, +1）再 load_column（miss, +1）。
    // 2 列 × 2 次 miss = 4 次 miss。
    // 之后测试代码显式 get_column_gpu_ptr 2 次（命中）= 2 次 hit。
    EXPECT_EQ(pool.miss_count(), 4u);
    EXPECT_GE(pool.hit_count(), 2u);  // 至少 2 次（上方显式 get）
}

// TestScanResidencyHot: 二次 Scan 命中驻留（hit），无 H2D
// 验证：
//   - 第一次 Scan 后，列已驻留
//   - 第二次 Scan 时，ensure_resident 内 get_column_gpu_ptr 全部命中
//   - 不再触发 load_column（miss_count 不增加）
TEST(GpuScanResidencyTest, TestScanResidencyHot) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);

    auto table = make_int64_test_table(1024, 100);
    const uint32_t tid = 43;
    GpuScanOperator scan(table.get(), table->schema(), &pool,
                         /*use_residency=*/true, tid);

    // 第一次 Scan：触发 load_column（cold）
    Batch b1 = scan.next();
    ASSERT_FALSE(b1.empty());
    scan.reset();

    // 此时 id 和 v 都已驻留。reset_stats 后统计第二次 Scan 的命中情况
    pool.reset_stats();

    // 第二次 Scan：所有列已驻留，ensure_resident 内 get_column_gpu_ptr 命中
    Batch b2 = scan.next();
    ASSERT_FALSE(b2.empty());

    // 命中应增加，未命中应为 0（不再触发新的 load_column）
    EXPECT_EQ(pool.miss_count(), 0u);
    // id 和 v 各命中 1 次（ensure_resident 内 get_column_gpu_ptr）
    EXPECT_GE(pool.hit_count(), 2u);
}

// TestScanCorrectness: 驻留模式下 Scan 结果与原路径一致
// 验证：
//   - use_residency=true 和 use_residency=false 两种 Scan 返回的列数据完全一致
//   - 驻留模式不改变 Scan 输出（向后兼容）
TEST(GpuScanResidencyTest, TestScanCorrectness) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);

    auto table = make_int64_test_table(2048, 500);
    const uint32_t tid = 44;

    // 驻留模式 Scan
    GpuScanOperator resident_scan(table.get(), table->schema(), &pool,
                                  /*use_residency=*/true, tid);
    std::vector<int64_t> resident_id;
    std::vector<int64_t> resident_v;
    while (true) {
        Batch b = resident_scan.next();
        if (b.empty()) break;
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* v_col = static_cast<Int64Column*>(b.columns[1]);
        for (size_t i = 0; i < b.num_rows; i++) {
            resident_id.push_back(id_col->get(i));
            resident_v.push_back(v_col->get(i));
        }
    }

    // 非驻留模式 Scan（use_residency=false）
    GpuScanOperator plain_scan(table.get(), table->schema(),
                               /*buffer_pool=*/nullptr,
                               /*use_residency=*/false, /*table_id=*/0);
    std::vector<int64_t> plain_id;
    std::vector<int64_t> plain_v;
    while (true) {
        Batch b = plain_scan.next();
        if (b.empty()) break;
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* v_col = static_cast<Int64Column*>(b.columns[1]);
        for (size_t i = 0; i < b.num_rows; i++) {
            plain_id.push_back(id_col->get(i));
            plain_v.push_back(v_col->get(i));
        }
    }

    // 结果行数一致
    ASSERT_EQ(resident_id.size(), plain_id.size());
    ASSERT_EQ(resident_v.size(), plain_v.size());
    ASSERT_EQ(resident_id.size(), 2048u);
    // 逐行一致
    for (size_t i = 0; i < resident_id.size(); i++) {
        EXPECT_EQ(resident_id[i], plain_id[i]) << "id 行 " << i << " 不一致";
        EXPECT_EQ(resident_v[i], plain_v[i]) << "v 行 " << i << " 不一致";
        // 数据正确性检查
        EXPECT_EQ(resident_id[i], static_cast<int64_t>(i));
        EXPECT_EQ(resident_v[i], 500 + static_cast<int64_t>(i));
    }
}

// TestScanResidencyDisabled: use_residency=false 时不触发 load_column
// 验证：
//   - 非驻留模式下 Scan 仍能正常工作
//   - GpuBufferPool 中无任何驻留列（resident_count=0）
TEST(GpuScanResidencyTest, TestScanResidencyDisabled) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);
    pool.reset_stats();

    auto table = make_int64_test_table(1024, 0);
    const uint32_t tid = 45;
    GpuScanOperator scan(table.get(), table->schema(), &pool,
                         /*use_residency=*/false, tid);

    Batch b = scan.next();
    ASSERT_FALSE(b.empty());
    EXPECT_EQ(b.num_rows, 1024u);

    // 未启用驻留：池中应无任何驻留列
    EXPECT_EQ(pool.resident_count(), 0u);
    EXPECT_EQ(pool.miss_count(), 0u);
    EXPECT_EQ(pool.hit_count(), 0u);

    // get_column_gpu_ptr 也应返回 nullptr
    EXPECT_EQ(pool.get_column_gpu_ptr(tid, 0), nullptr);
    EXPECT_EQ(pool.get_column_gpu_ptr(tid, 1), nullptr);
}

// ===================== Task 3: GpuAggOperator 驻留测试 =====================
//
// 测试 GpuAggOperator 在 scan 开启 use_residency=true 时：
//   - Q1（标量聚合，CUB 路径）：检测 amount 列驻留，命中跳过 H2D，直接用 GPU 指针做 reduction
//   - Q2（GROUP BY，chunk 流水线路径）：检测 group_keys/agg_value 列驻留，命中单 kernel 处理整列
//   - Q3（Filter+GROUP BY，Fused 路径）：检测 group_keys/agg_value/filter 列驻留，命中单 kernel 处理整列
//   - cold（首次）：pool 初始空，scan.ensure_resident 触发 load_column（miss）
//   - hot（二次）：pool 已驻留，scan.ensure_resident 全命中，agg 跳过 H2D（miss_count=0）

// ----- 辅助：构造 orders 表（customer_id INT64, amount INT64）-----
// 多 chunk（100000 行 / 65536 ≈ 2 chunk），保证 chunk 流水线路径触发
// customer_id ∈ [0, num_customers-1]，amount ∈ [100, 100+amount_range)
static uint64_t g_agg_lcg_state = 12345;
static uint64_t agg_lcg_rand(uint64_t range) {
    if (range == 0) return 0;
    g_agg_lcg_state = g_agg_lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (g_agg_lcg_state >> 32) % range;
}

static std::unique_ptr<Table> make_orders_table_for_agg(int num_rows,
                                                          int num_customers,
                                                          int amount_base = 100,
                                                          int amount_range = 9900) {
    Schema schema({{"customer_id", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    g_agg_lcg_state = 12345;  // 固定种子，保证可复现
    for (int i = 0; i < num_rows; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, static_cast<int64_t>(agg_lcg_rand(num_customers)));
        chunk->append_int64(1, amount_base + static_cast<int64_t>(agg_lcg_rand(amount_range)));
    }
    return table;
}

// ----- 辅助：构造 COLUMN_REF 表达式 -----
static std::unique_ptr<Expr> make_col_expr(const std::string& name) {
    auto e = std::make_unique<Expr>(Expr::COLUMN_REF);
    e->name = name;
    return e;
}

// ----- 辅助：构造 COUNT(*) 占位表达式（nullptr 占位，与 pipeline.cpp 一致） -----
// COUNT 在 GpuAggOperator 中不读参数列，agg_args 用 nullptr 占位

// ----- 辅助：构造比较谓词 <col> <op> <int_literal> -----
static std::unique_ptr<Expr> make_int_predicate(const std::string& col,
                                                  const std::string& op,
                                                  int64_t lit) {
    auto pred = std::make_unique<Expr>(Expr::BINARY_OP);
    pred->str_val = op;
    pred->children.push_back(make_col_expr(col));
    auto lit_expr = std::make_unique<Expr>(Expr::LITERAL_INT);
    lit_expr->int_val = lit;
    pred->children.push_back(std::move(lit_expr));
    return pred;
}

// ----- 辅助：CPU 基准 Q1（SUM/COUNT/MIN/MAX）-----
struct Q1Baseline {
    int64_t sum = 0;
    int64_t count = 0;
    int64_t min = INT64_MAX;
    int64_t max = INT64_MIN;
};
static Q1Baseline compute_q1_baseline(Table* table) {
    Q1Baseline r;
    for (const auto& chunk : table->chunks()) {
        const auto* amt_col = static_cast<Int64Column*>(chunk->column(1));
        for (size_t i = 0; i < amt_col->size(); i++) {
            int64_t v = amt_col->get(i);
            r.sum += v;
            r.count += 1;
            if (v < r.min) r.min = v;
            if (v > r.max) r.max = v;
        }
    }
    return r;
}

// ----- 辅助：CPU 基准 Q2/Q3（GROUP BY customer_id → SUM(amount)）-----
// filter_threshold <= 0 表示无 filter（Q2），否则仅累加 amount > threshold 的行（Q3）
static std::map<int64_t, int64_t> compute_q2q3_baseline(Table* table,
                                                          int64_t filter_threshold) {
    std::map<int64_t, int64_t> results;
    for (const auto& chunk : table->chunks()) {
        const auto* cid_col = static_cast<Int64Column*>(chunk->column(0));
        const auto* amt_col = static_cast<Int64Column*>(chunk->column(1));
        for (size_t i = 0; i < cid_col->size(); i++) {
            int64_t cid = cid_col->get(i);
            int64_t amt = amt_col->get(i);
            if (filter_threshold > 0 && amt <= filter_threshold) continue;
            results[cid] += amt;
        }
    }
    return results;
}

// ----- 辅助：从 Q2/Q3 batch 结果收集到 map -----
static std::map<int64_t, int64_t> collect_q2q3_results(const std::vector<Batch>& batches) {
    std::map<int64_t, int64_t> results;
    for (const auto& b : batches) {
        // 注意：本辅助函数返回非 void，不能用 ASSERT_*（其展开为 return;）
        if (b.columns.size() < 2) continue;
        auto* cid_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        for (size_t i = 0; i < b.num_rows; i++) {
            results[cid_col->get(i)] += sum_col->get(i);
        }
    }
    return results;
}

// 构造 Q1 输出 schema：{SUM(amount) INT64, COUNT(*) INT64, MIN(amount) INT64, MAX(amount) INT64}
static Schema make_q1_output_schema() {
    return Schema({{"SUM(amount)", TypeId::INT64},
                   {"COUNT(*)", TypeId::INT64},
                   {"MIN(amount)", TypeId::INT64},
                   {"MAX(amount)", TypeId::INT64}});
}

// 构造 Q2/Q3 输出 schema：{customer_id INT64, SUM(amount) INT64}
static Schema make_q2q3_output_schema() {
    return Schema({{"customer_id", TypeId::INT64},
                   {"SUM(amount)", TypeId::INT64}});
}

// ----- 辅助：构造 Q1 算子链（scan → agg），返回 agg 与 scan（供 reset） -----
struct Q1Pipeline {
    std::unique_ptr<GpuScanOperator> scan;
    std::unique_ptr<GpuAggOperator> agg;
};
static Q1Pipeline build_q1(Table* table, GpuBufferPool* pool,
                            uint32_t tid) {
    auto scan = std::make_unique<GpuScanOperator>(table, table->schema(),
                                                    pool, /*use_residency=*/true, tid);
    std::vector<AggFunc> funcs = {AggFunc::SUM, AggFunc::COUNT,
                                  AggFunc::MIN, AggFunc::MAX};
    std::vector<std::unique_ptr<Expr>> args;
    args.push_back(make_col_expr("amount"));   // SUM(amount)
    args.push_back(nullptr);                   // COUNT(*) 占位
    args.push_back(make_col_expr("amount"));   // MIN(amount)
    args.push_back(make_col_expr("amount"));   // MAX(amount)
    std::vector<std::unique_ptr<Expr>> empty_group_by;  // Q1 无 GROUP BY
    auto agg = std::make_unique<GpuAggOperator>(
        std::move(scan), std::move(empty_group_by),
        std::move(funcs), std::move(args), make_q1_output_schema());
    // 重新拿回 scan 指针（已被 move 进 agg 的 child_）
    Q1Pipeline p;
    p.scan = nullptr;  // agg 内部持有 scan，通过 agg->reset() 间接 reset scan
    p.agg = std::move(agg);
    return p;
}

// ----- 辅助：构造 Q2 算子链（scan → agg） -----
static std::unique_ptr<GpuAggOperator> build_q2(Table* table, GpuBufferPool* pool,
                                                  uint32_t tid) {
    auto scan = std::make_unique<GpuScanOperator>(table, table->schema(),
                                                    pool, /*use_residency=*/true, tid);
    std::vector<AggFunc> funcs = {AggFunc::SUM};
    std::vector<std::unique_ptr<Expr>> args;
    args.push_back(make_col_expr("amount"));
    std::vector<std::unique_ptr<Expr>> group_by;
    group_by.push_back(make_col_expr("customer_id"));
    return std::make_unique<GpuAggOperator>(
        std::move(scan), std::move(group_by),
        std::move(funcs), std::move(args), make_q2q3_output_schema());
}

// ----- 辅助：构造 Q3 算子链（scan → filter → agg） -----
static std::unique_ptr<GpuAggOperator> build_q3(Table* table, GpuBufferPool* pool,
                                                  uint32_t tid, int64_t threshold) {
    auto scan = std::make_unique<GpuScanOperator>(table, table->schema(),
                                                    pool, /*use_residency=*/true, tid);
    auto filter = std::make_unique<GpuFilterOperator>(
        std::move(scan), make_int_predicate("amount", ">", threshold),
        table->schema());
    std::vector<AggFunc> funcs = {AggFunc::SUM};
    std::vector<std::unique_ptr<Expr>> args;
    args.push_back(make_col_expr("amount"));
    std::vector<std::unique_ptr<Expr>> group_by;
    group_by.push_back(make_col_expr("customer_id"));
    return std::make_unique<GpuAggOperator>(
        std::move(filter), std::move(group_by),
        std::move(funcs), std::move(args), make_q2q3_output_schema());
}

// ----- 辅助：拉取 agg 所有 batch -----
static std::vector<Batch> drain_agg(GpuAggOperator* agg) {
    std::vector<Batch> out;
    while (true) {
        Batch b = agg->next();
        if (b.empty()) break;
        out.push_back(std::move(b));
    }
    return out;
}

// ===================== 测试用例 =====================

// TestAggQ1ResidencyCold: 首次 Q1 触发 load，结果正确
// 验证：
//   - pool 初始空，首次 next() 后 amount 列已驻留
//   - miss_count > 0（cold load 发生）
//   - SUM/COUNT/MIN/MAX 与 CPU 基准一致
TEST(GpuAggResidencyTest, TestAggQ1ResidencyCold) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);
    pool.reset_stats();

    const int N = 100'000;
    const int NUM_CUSTOMERS = 5'000;  // 值域 5000 ≤ 2^20，触发 Perfect 路径
    auto table = make_orders_table_for_agg(N, NUM_CUSTOMERS);
    const uint32_t tid = 200;

    // CPU 基准
    Q1Baseline baseline = compute_q1_baseline(table.get());

    // 构造 Q1 算子链并执行
    auto pipeline = build_q1(table.get(), &pool, tid);
    auto batches = drain_agg(pipeline.agg.get());

    // Q1 应返回 1 行
    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches[0].num_rows, 1u);
    int64_t gpu_sum   = static_cast<Int64Column*>(batches[0].columns[0])->get(0);
    int64_t gpu_count = static_cast<Int64Column*>(batches[0].columns[1])->get(0);
    int64_t gpu_min   = static_cast<Int64Column*>(batches[0].columns[2])->get(0);
    int64_t gpu_max   = static_cast<Int64Column*>(batches[0].columns[3])->get(0);

    EXPECT_EQ(gpu_sum,   baseline.sum);
    EXPECT_EQ(gpu_count, baseline.count);
    EXPECT_EQ(gpu_min,   baseline.min);
    EXPECT_EQ(gpu_max,   baseline.max);

    // amount 列（col_id=1）应已驻留
    EXPECT_NE(pool.get_column_gpu_ptr(tid, /*col_id=*/1), nullptr);
    // cold load：miss_count > 0
    EXPECT_GT(pool.miss_count(), 0u);
}

// TestAggQ1ResidencyHot: 二次 Q1 命中驻留，结果正确，无 H2D
// 验证：
//   - 第一次 Q1 后列已驻留
//   - reset + 二次 Q1：miss_count=0（无 H2D）
//   - SUM/COUNT/MIN/MAX 与 CPU 基准一致
TEST(GpuAggResidencyTest, TestAggQ1ResidencyHot) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);

    const int N = 100'000;
    const int NUM_CUSTOMERS = 5'000;
    auto table = make_orders_table_for_agg(N, NUM_CUSTOMERS);
    const uint32_t tid = 201;
    Q1Baseline baseline = compute_q1_baseline(table.get());

    // 第一次 Q1（cold load）
    {
        auto pipeline = build_q1(table.get(), &pool, tid);
        auto batches = drain_agg(pipeline.agg.get());
        ASSERT_EQ(batches.size(), 1u);
        int64_t gpu_sum = static_cast<Int64Column*>(batches[0].columns[0])->get(0);
        EXPECT_EQ(gpu_sum, baseline.sum);
    }

    // 二次 Q1（hot）：列已驻留，无 H2D
    pool.reset_stats();
    {
        auto pipeline = build_q1(table.get(), &pool, tid);
        auto batches = drain_agg(pipeline.agg.get());
        ASSERT_EQ(batches.size(), 1u);
        ASSERT_EQ(batches[0].num_rows, 1u);
        int64_t gpu_sum   = static_cast<Int64Column*>(batches[0].columns[0])->get(0);
        int64_t gpu_count = static_cast<Int64Column*>(batches[0].columns[1])->get(0);
        int64_t gpu_min   = static_cast<Int64Column*>(batches[0].columns[2])->get(0);
        int64_t gpu_max   = static_cast<Int64Column*>(batches[0].columns[3])->get(0);

        EXPECT_EQ(gpu_sum,   baseline.sum);
        EXPECT_EQ(gpu_count, baseline.count);
        EXPECT_EQ(gpu_min,   baseline.min);
        EXPECT_EQ(gpu_max,   baseline.max);
    }

    // hot 路径：scan.ensure_resident 全命中，无新 load
    EXPECT_EQ(pool.miss_count(), 0u);
}

// TestAggQ2ResidencyHot: Q2（GROUP BY）命中驻留，结果正确
// 验证：
//   - 第一次 Q2 后 group_keys/agg_value 列已驻留
//   - reset + 二次 Q2：miss_count=0（无 H2D），agg 走驻留热路径（单 kernel 整列）
//   - 每个 group 的 SUM 与 CPU 基准一致
TEST(GpuAggResidencyTest, TestAggQ2ResidencyHot) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);

    const int N = 100'000;
    const int NUM_CUSTOMERS = 5'000;  // 值域 5000 ≤ 2^20，触发 Perfect 路径
    auto table = make_orders_table_for_agg(N, NUM_CUSTOMERS);
    const uint32_t tid = 202;
    auto baseline = compute_q2q3_baseline(table.get(), /*filter_threshold=*/0);

    // 第一次 Q2（cold load）
    {
        auto agg = build_q2(table.get(), &pool, tid);
        auto batches = drain_agg(agg.get());
        auto gpu_results = collect_q2q3_results(batches);
        EXPECT_EQ(gpu_results.size(), baseline.size());
    }

    // 二次 Q2（hot）：列已驻留，无 H2D
    pool.reset_stats();
    {
        auto agg = build_q2(table.get(), &pool, tid);
        auto batches = drain_agg(agg.get());
        auto gpu_results = collect_q2q3_results(batches);

        EXPECT_EQ(gpu_results.size(), baseline.size());
        for (const auto& [cid, cpu_sum] : baseline) {
            auto it = gpu_results.find(cid);
            ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
            EXPECT_EQ(it->second, cpu_sum) << "SUM 不一致 cid=" << cid;
        }
    }

    // hot 路径：无新 load
    EXPECT_EQ(pool.miss_count(), 0u);
}

// TestAggQ3ResidencyHot: Q3（Filter+GROUP BY）命中驻留，结果正确
// 验证：
//   - 第一次 Q3 后 group_keys/agg_value/filter 列已驻留
//   - reset + 二次 Q3：miss_count=0（无 H2D），agg 走驻留热路径（单 fused kernel 整列）
//   - 每个 group 的 SUM 与 CPU 基准一致
TEST(GpuAggResidencyTest, TestAggQ3ResidencyHot) {
    GpuBufferPool pool(2ULL * 1024 * 1024 * 1024);

    const int N = 100'000;
    const int NUM_CUSTOMERS = 5'000;
    auto table = make_orders_table_for_agg(N, NUM_CUSTOMERS);
    const uint32_t tid = 203;
    const int64_t threshold = 5000;
    auto baseline = compute_q2q3_baseline(table.get(), threshold);

    // 第一次 Q3（cold load）
    {
        auto agg = build_q3(table.get(), &pool, tid, threshold);
        auto batches = drain_agg(agg.get());
        auto gpu_results = collect_q2q3_results(batches);
        EXPECT_EQ(gpu_results.size(), baseline.size());
    }

    // 二次 Q3（hot）：列已驻留，无 H2D
    pool.reset_stats();
    {
        auto agg = build_q3(table.get(), &pool, tid, threshold);
        auto batches = drain_agg(agg.get());
        auto gpu_results = collect_q2q3_results(batches);

        EXPECT_EQ(gpu_results.size(), baseline.size());
        for (const auto& [cid, cpu_sum] : baseline) {
            auto it = gpu_results.find(cid);
            ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
            EXPECT_EQ(it->second, cpu_sum) << "SUM 不一致 cid=" << cid;
        }
    }

    // hot 路径：无新 load
    EXPECT_EQ(pool.miss_count(), 0u);
}

}  // namespace lightningdb
