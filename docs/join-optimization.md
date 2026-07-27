# M7 GPU Hash Join 优化对比报告

> 阶段：M7 — GPU Hash Join（V1 基础版 + V2 共享内存优化版）
> 日期：2026-07-27
> 硬件：NVIDIA RTX 5060 Ti 16GB（Blackwell, SM 12.0）
> 编译选项：`USE_GPU=ON`、`USE_V2_SHARED_MEM=ON`、MSVC `/O2`、CUDA `-O3`

---

## 1. 实现概述

### 1.1 V1 — 基础 GPU Hash Join

**算法**：经典 Build/Probe 两阶段，开放寻址 + 分离链式。

| 阶段 | 实现 | 关键点 |
|------|------|--------|
| Build | GPU kernel `build_hash_table_kernel` | `atomicCAS` 占用空 slot，`atomicExch` 维护链表头，50% 负载因子（`num_slots = num_build * 2`） |
| Probe (count) | `probe_count_kernel_inner/left` | 每个 probe 线程统计匹配数，`atomicAdd` 到全局 counter |
| Probe (write) | `probe_write_kernel_inner/left` | 重新探测，`atomicAdd` 获取输出位置，写入 `(left_idx, right_idx)` |
| Output | CPU 组装 | 把 GPU 端 `(left_idx, right_idx)` 拷回 host，按原始 batch 拼装输出列 |

**支持**：INNER JOIN、LEFT JOIN、一对多匹配（build side 重复 key 通过 `build_next` 链表）。

**关键文件**：
- `gpu/kernels/hash_join_common.cuh`：`HashSlot`、`hash_func`、kernel 声明
- `gpu/kernels/hash_join_common.cu`：kernel 定义（独立 .cu 避免 ODR 冲突）
- `executor/join/gpu_hash_join_v1.{h,cu}`：V1 算子

### 1.2 V2 — Shared Memory 优化版

**优化思路**：Build 阶段与 V1 完全一致；Probe 阶段根据哈希表大小决定是否启用共享内存优化。

```
num_slots ≤ kV2MaxSharedSlots (8000)  →  shared memory probe
num_slots > kV2MaxSharedSlots          →  fallback to V1 global probe
```

**启用条件**（小 build side，1K–4K rows）：
- 哈希表大小 ≤ 8000 slots（约 96KB）
- Block 内所有线程协作加载哈希表到 shared memory
- Probe 时直接读 shared memory，减少 global memory 延迟

**Fallback 条件**（大 build side，> 4K rows）：
- 哈希表超出 shared memory 限制
- 自动退回 V1 的 global memory probe kernel

**关键文件**：
- `gpu/kernels/hash_join_v2.cuh`：4 个 `*_shared_*` kernel（inner/left × count/write）
- `executor/join/gpu_hash_join_v2.{h,cu}`：V2 算子，运行时根据 `num_slots_` 选择路径

---

## 2. 正确性验证

### 2.1 测试套件

测试程序：`lightningdb_gpu_join_test.exe`（7 个测试，全部通过）

| 测试 | 场景 | 结果 | 耗时 |
|------|------|------|------|
| `V1CorrectnessInner` | 100×10 INNER JOIN，结果 vs CPU | ✅ PASS | 77 ms |
| `V1OneToMany` | 50×15 一对多匹配（每个 key 重复 3 次） | ✅ PASS | 0 ms |
| `V1LeftJoin` | 10×4 LEFT JOIN（2 行未命中） | ✅ PASS | 0 ms |
| `V1OneMillionRows` | 1M×1K INNER JOIN | ✅ PASS | 57 ms |
| `V2VsV1Performance` | V1 vs V2 性能对比（1M×1K） | ✅ PASS | V1: 55ms, V2: 53ms |
| `V2CorrectnessMatchesV1` | 1000×100 V2 结果 vs V1 | ✅ PASS | 0 ms |
| `V1ViaSqlExecutor` | 通过 SQL 执行器跑 JOIN | ✅ PASS | 0 ms |

### 2.2 正确性策略

由于 GPU 线程并发执行顺序不确定（`atomicAdd`/`atomicExch` 顺序不固定），输出行顺序与 CPU 版本不同。验证方法：

1. 收集 GPU 输出的所有 `(left_id, right_val)` 行
2. 收集 CPU 输出的所有行
3. 对两者分别排序
4. 逐行对比

所有测试通过此方式验证，确认 V1 和 V2 的结果集与 CPU 版本完全一致。

---

## 3. 性能基准测试

### 3.1 测试方法

测试程序：`gpu_join_bench.exe`
参数：`--benchmark_min_time=1 --benchmark_repetitions=3`（取 3 次均值）
数据规模：1M×1K、1M×10K、10M×1K、10M×10K（left × right）

### 3.2 结果汇总

| 数据规模 (left × right) | CPU (ms) | V1 (ms) | V2 (ms) | V1/CPU | V2/CPU | V2/V1 |
|------------------------|----------|---------|---------|--------|--------|-------|
| 1M × 1K | 29.7 | 39.2 | 39.0 | 0.76x | 0.76x | 1.00x |
| 1M × 10K | 44.4 | 40.8 | 40.0 | 1.09x | 1.11x | 1.02x |
| 10M × 1K | 255 | 357 | 423 | 0.71x | 0.60x | 0.85x |
| 10M × 10K | 365 | 416 | 401 | 0.88x | 0.91x | 1.04x |

> 数值 < 1.0 表示 GPU 比 CPU 慢；> 1.0 表示 GPU 比 CPU 快。

### 3.3 关键观察

#### 观察 1：CPU 在小数据规模上更快

- **1M×1K**：CPU 29.7ms vs V1 39.2ms vs V2 39.0ms — CPU 快约 24%
- **原因**：GPU 数据传输开销（CPU→GPU→CPU）+ kernel launch 开销，在数据量不大时主导总时间

#### 观察 2：GPU 在 1M×10K 上首次超越 CPU

- **1M×10K**：CPU 44.4ms vs V1 40.8ms vs V2 40.0ms — V2 快约 11%
- **原因**：build side 变大（10K rows → 20K slots），CPU `std::unordered_map` 的随机访问劣势开始显现；GPU 的并行 build 优势开始体现

#### 观察 3：CPU 在 10M 大规模上重新领先

- **10M×1K**：CPU 255ms vs V1 357ms vs V2 423ms — CPU 快约 28%
- **原因**：probe side 极大（10M 行），GPU 输出阶段成为瓶颈：
  - `atomicAdd` 在 `out_count` 上的全局竞争严重（10M 个原子加）
  - 输出 buffer 写入产生大量全局内存访问
  - CPU 版本的逐行 probe 虽然串行，但 cache 友好且无原子开销

#### 观察 4：V2 在 10M×1K 上比 V1 慢 18%

- **10M×1K**：V1 357ms vs V2 423ms
- **原因**：V2 启用了 shared memory 优化（1K build → 2000 slots ≤ 8000 阈值），但：
  - 每个 block 都要协作加载哈希表到 shared memory
  - 10M probe 行 → 约 39K 个 block，每个 block 重复加载同一份哈希表
  - 共享内存优化针对的是哈希表访问延迟，但此场景瓶颈在输出阶段的原子操作
  - 协作加载 + `__syncthreads()` 的开销超过了减少 global memory 访问的收益

#### 观察 5：V2 在 1M×1K 上与 V1 持平

- **1M×1K**：V1 39.2ms vs V2 39.0ms — V2 快 0.5%（噪声范围内）
- **原因**：probe side 较小（1M 行），原子竞争不剧烈，shared memory 优化的收益与协作加载开销基本抵消

---

## 4. 分析与结论

### 4.1 V2 Shared Memory 优化效果评估

**预期收益**：shared memory 延迟（~20 cycles）远低于 global memory（~200-400 cycles），理论上 probe kernel 应有 2-10x 加速。

**实际结果**：

| 场景 | V2 相对 V1 | 原因分析 |
|------|-----------|----------|
| 1M × 1K（小 probe + 小 build） | +0.5% | 收益 ≈ 开销，抵消 |
| 1M × 10K（小 probe + 大 build，fallback） | +2% | fallback 到 V1，几乎无差异 |
| 10M × 1K（大 probe + 小 build） | **-18%** | 协作加载开销 × 39K blocks > 收益 |
| 10M × 10K（大 probe + 大 build，fallback） | +4% | fallback 到 V1，差异在噪声内 |

**结论**：在当前实现下，shared memory 优化**未能带来预期收益**。根本原因是 probe kernel 的瓶颈不在哈希表读取，而在输出阶段的原子操作。

### 4.2 GPU vs CPU 整体对比

| 维度 | CPU 优势 | GPU 优势 |
|------|---------|---------|
| 小数据（1M） | 数据传输开销小，cache 友好 | — |
| 大数据（10M） | 无原子竞争，逐行处理 cache 友好 | — |
| 大 build side（10K） | `std::unordered_map` 随机访问变慢 | 并行 build 快 |
| 1M×10K 场景 | 44.4ms | 40.0ms（V2 快 11%） |

**关键发现**：GPU 的优势在大 build side 上才显现，因为 build 阶段可以充分并行化；但 probe 阶段受限于原子操作的串行化点，无法发挥 SIMT 优势。

### 4.3 性能瓶颈定位

通过分析 probe kernel 的执行流程，瓶颈在于：

1. **`atomicAdd(out_count, 1ULL)`**：每个匹配执行一次，所有线程竞争同一地址。10M probe × 1 match = 10M 次原子加，串行化严重。
2. **输出 buffer 写入**：`out_left_idx[pos]` 和 `out_right_idx[pos]` 是非合并的全局内存写入（pos 由原子操作决定，不连续）。
3. **数据传输**：probe keys (CPU→GPU) + 输出 (GPU→CPU) 的 PCIe 往返。

---

## 5. 改进方向（未来工作）

### 5.1 短期优化（M7 后续）

1. **Partition-based probe**：把 probe 数据按 hash 分区，每个 block 只处理一个分区，减少原子竞争
2. **Warp-level reduction**：先在 warp 内统计匹配数，再 warp 级原子加，减少全局原子操作
3. **预分配 + 紧凑化**：用两阶段 count + write（已实现），但 write 阶段改用 warp scan 计算局部 offset

### 5.2 中期优化（M8+）

1. **GDS (GPUDirect Storage)**：数据直接从 NVMe 到 GPU，跳过 CPU 中转（HeavyDB 集成思路）
2. **Perfect Hashing**：当 key 范围已知且紧凑时，用数组替代 hash table，O(1) 访问
3. **Radix Partition**：大 build side 时分区到 shared memory 可容纳的块

### 5.3 长期优化（M9+）

1. **CPU/GPU 自适应切换**：cost model 根据 build/probe 数据量自动选择路径
2. **向量化 probe**：每个 warp 处理多个 probe row，提高 SM 利用率
3. **NVLink 优化**：多 GPU 场景下用 NVLink 减少 PCIe 瓶颈

---

## 6. 求职素材提取

### 6.1 可写入简历的要点

- **独立实现 GPU Hash Join**：Build/Probe 两阶段，开放寻址 + 分离链式，支持 INNER/LEFT JOIN 和一对多匹配
- **CUDA kernel 优化**：原子操作保证并发正确性，两阶段 count+write 避免预分配过大 buffer
- **Shared Memory 优化**：实现共享内存加载哈希表的 probe kernel，opt-in 动态 shared memory（> 48KB）
- **性能分析**：定位原子操作串行化为瓶颈，提出 partition-based probe 改进方向
- **工程实践**：CMake 编译选项控制 V1/V2 切换，单元测试 + benchmark 完整覆盖

### 6.2 面试可讲述的技术细节

- 为什么用 `atomicCAS` 而不是 `atomicExch` 占用 slot？（需要同时检查"是否为空"和"是否同 key"）
- 为什么 build_next 用链表而不是 vector？（避免动态数组扩容，GPU 不适合动态内存）
- 为什么 shared memory 优化在 10M×1K 场景下反而变慢？（瓶颈在原子操作，不在哈希表读取）
- 为什么 CPU 在 1M 数据量上比 GPU 快？（PCIe 数据传输 + kernel launch 开销主导）

---

## 7. 测试与可复现性

### 7.1 复现步骤

```powershell
# 编译（在 LightningDB 目录下）
cmake -B build -S . -G "Visual Studio 17 2022" -A x64 -T "version=14.44,cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" -DUSE_GPU=ON -DUSE_V2_SHARED_MEM=ON
cmake --build build --config Release --target gpu_join_bench lightningdb_gpu_join_test

# 运行正确性测试
.\build\bin\Release\lightningdb_gpu_join_test.exe

# 运行性能 benchmark
.\build\bin\Release\gpu_join_bench.exe --benchmark_min_time=1 --benchmark_repetitions=3
```

### 7.2 数据文件

- 原始 benchmark 输出：`results/gpu_join_benchmark_raw.txt`
- 测试源码：`tests/test_gpu_join.cpp`
- 基准源码：`bench/gpu_join_bench.cpp`

---

## 8. 总结

M7 GPU Hash Join 已完成 V1 基础版和 V2 共享内存优化版的实现与对比。

**正确性**：V1 和 V2 通过全部 7 个单元测试，结果与 CPU 版本一致。

**性能**：在当前工作负载下，GPU 整体未能在所有数据规模上超越 CPU，主要受限于：
1. Probe 阶段的 `atomicAdd` 全局竞争
2. 小数据量时 PCIe 数据传输开销主导
3. Shared memory 优化在原子瓶颈下收益不明显

**最大亮点**：1M×10K 场景下 V2 比 CPU 快 11%，证明 GPU 在 build side 较大时能发挥并行优势。

**核心收获**：定位到 probe kernel 的原子操作是主要瓶颈，为后续 M8/M9 的 partition-based probe 优化指明方向。
