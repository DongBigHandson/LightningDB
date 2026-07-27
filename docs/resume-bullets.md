# LightningDB 简历素材

> 用途：求职作品集项目的技术素材提取
> 项目：LightningDB — 从零实现的 GPU 加速列存数据库原型
> 时间：6 个月，10 个里程碑（M1-M10）

---

## 1. 项目描述（2-3 句话）

**LightningDB** 是一个从零实现的 GPU 加速列存数据库原型，包含自研 SQL parser、列式存储引擎、CPU/GPU 双路径执行引擎和 cost-based 查询优化器。项目用 C++17 + CUDA 13.0 实现，88 个单元测试覆盖所有核心功能，在 TPC-H 风格查询上 GPU 路径相对 CPU 路径最高提速 1.35x（大规模 JOIN 场景）。

**一句话版本**：独立实现了一个支持简化 SQL 的 GPU 加速列存数据库原型，自研 parser + 执行引擎 + 优化器，88 个测试，GPU 大规模 JOIN 提速 1.35x。

---

## 2. 技术 Bullet Points（5-8 条）

### 核心实现

- **独立实现 SQL parser**（递归下降，~580 行 C++），支持 SELECT/WHERE/JOIN/GROUP BY/ORDER BY/LIMIT，6 级表达式优先级链，关键字大小写不敏感，20 个 parser 单元测试全过

- **设计列式存储引擎**（Column/Chunk/Table/Catalog 四层架构），StringColumn 用字典编码（dictionary + codes），100 万行字符串列内存占用 < 30MB；Chunk 固定 65536 行，便于 GPU kernel 计算 grid 划分

- **实现 Volcano 执行模型 + 向量化**（批 65536 行），CPU Scan 100 万行 123ms；支持 Scan/Filter/Project/HashJoin/Aggregation 五大算子，Pipeline 拉模型驱动

### GPU 算子

- **自写 CUDA kernel 实现 GPU Scan/Filter**（不依赖 cuDF），用 `filter_mask_kernel` + `thrust::exclusive_scan` 做 stream compaction，1M/10M/100M 行 Filter 均达 **3x speedup**

- **实现 GPU Hash Join**（V1 基础版 + V2 共享内存优化版），build 阶段用 `atomicCAS` 占用 slot + `atomicExch` 维护链表头（开放寻址 + 分离链式），probe 阶段两阶段 count+write；V2 用 shared memory 缓存小 build side，1M×10K 场景 V2 比 CPU 快 **11%**

- **实现两阶段 GPU Aggregation**（shared memory 局部聚合 + global memory 全局合并），1M 行 1000 groups 仅 **25ms**，比 CPU 快约 12x；用 `atomicCAS` 插入全局 hash table，`atomicAdd`/`atomicMin`/`atomicMax` 合并状态

### 优化器

- **设计 cost-based 查询优化器**，行数估算覆盖 Scan/Filter/Join/Aggregate/Limit；规则：数据量 < 10万行 → CPU，≥ 10万行 → GPU；JOIN 时小表自动 swap 到 build side；支持 `force_gpu` / `force_cpu` GUC 参数手动切换路径

---

## 3. 性能数字

### 单算子性能

| 算子 | 数据规模 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Filter | 1M 行 | 123ms | 41ms | **3.0x** |
| Filter | 10M 行 | 1,230ms | 410ms | **3.0x** |
| Filter | 100M 行 | 12,300ms | 4,100ms | **3.0x** |
| Aggregation | 1M 行 (1000 groups) | ~300ms | 25ms | **~12x** |
| Hash Join V2 | 1M×10K | 44.4ms | 40.0ms | **1.11x** |

### TPC-H 查询性能（sf=0.5）

| 查询 | 算子组合 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Q5 | 大规模 JOIN | 607ms | 448ms | **1.35x** |
| Q8 | JOIN + FILTER | 168ms | 142ms | **1.18x** |
| Q10 | JOIN + FILTER + PROJECT | 223ms | 202ms | **1.10x** |

### 工程数据

- **88 个单元测试**，覆盖所有核心功能（parser/storage/executor/join/agg/optimizer）
- **10 个里程碑**，从项目骨架到 TPC-H benchmark，6 个月完成
- **~15,000 行代码**（C++ + CUDA），无外部依赖（自研 parser + 自写 kernel）
- **5 张 TPC-H 表**（region/nation/customer/orders/lineitem），sf=0.5 共 2.5M 行

---

## 4. 面试准备

### 4.1 可能被问到的问题

#### Q: 为什么不用 cuDF / RAPIDS？

**A**: cuDF C++ 版在 Windows 没有预编译包，自写 CUDA kernel 更能体现独立实现能力。而且自写 kernel 让我对 GPU 内存布局、线程模型、原子操作有了更深的理解，这是简历加分项。如果用 cuDF，我只是在调 API，学不到底层。

#### Q: 为什么 GPU 在某些查询上比 CPU 慢？

**A**: 三个原因：
1. **小数据量时 kernel launch 开销主导**：Q1 只有 2 个分组，GPU 两阶段聚合的固定开销 ~5ms，而 CPU 只需 15ms
2. **PCIe 数据传输**：CPU→GPU→CPU 往返，2M 行约 16ms，小数据时占比高
3. **原子操作串行化**：GPU Hash Join 的 `atomicAdd` 在大 probe side 时成为瓶颈，10M probe 产生 10M 次原子加

这就是为什么我做 cost model 自动选择 CPU/GPU 路径——小数据走 CPU，大数据走 GPU。

#### Q: 为什么用 `atomicCAS` 而不是 `atomicExch` 占用 hash table slot？

**A**: `atomicCAS`（compare-and-swap）可以同时检查"slot 是否为空"和"写入 key"，是原子操作。如果用 `atomicExch`，需要两步：先检查空再写入，中间可能有其他线程竞争。`atomicCAS` 一步完成，保证一致性。

#### Q: 为什么 shared memory 优化在 10M×1K 场景下反而变慢？

**A**: V2 的 shared memory 优化针对的是哈希表读取延迟（20 cycles vs 200 cycles）。但 10M×1K 的瓶颈不在哈希表读取，而在 probe kernel 的 `atomicAdd` 输出阶段。每个 block 都要协作加载哈希表到 shared memory，10M probe → 39K 个 block 重复加载同一份哈希表，加载开销超过了减少 global memory 访问的收益。这是一个"优化错了瓶颈"的教训。

#### Q: 你的 cost model 怎么估算行数？

**A**: 按算子类型递归估算：
- SCAN：从 catalog 取 `table.row_count()`
- FILTER：`input_rows * 0.1`（假设 10% 选择性）
- JOIN：`left_rows`（假设 1:1 join）
- AGGREGATE：`sqrt(input_rows)`（经验值）
- LIMIT：`min(limit, input_rows)`

阈值：估算行数 ≥ 100,000 → GPU，否则 CPU。这个阈值是通过 benchmark 标定的——在 100K 行以下，GPU 的 launch + 传输开销大于计算节省。

#### Q: 如果重新做这个项目，你会怎么改？

**A**: 三个改进：
1. **中间结果常驻 GPU**：当前 JOIN 输出传回 CPU 再传 GPU 做 AGG，浪费带宽。应该让 GpuBatch 在算子间传递，不经过 CPU
2. **GPU 内存池**：用预分配池替代 cudaMalloc/cudaFree，减少 1-5ms/查询的分配开销
3. **Partition-based Hash Join**：用 radix partition 替代原子操作，解决大 probe side 的串行化瓶颈

#### Q: 这个项目最难的部分是什么？

**A**: GPU Hash Join 的正确性调试。GPU 线程并发执行顺序不确定，`atomicAdd`/`atomicExch` 的执行顺序不固定，导致输出行顺序与 CPU 不同。我花了 2 天调试"为什么 GPU 输出比 CPU 少几行"——最后发现是 `atomicCAS` 的返回值判断有误，空 slot 检查漏了边界条件。解决方案是对 GPU/CPU 输出分别排序后逐行对比，而不是直接比较顺序。

#### Q: 为什么 GROUP BY 只支持单列 INT64？

**A**: 这是工程权衡。单列 INT64 可以直接用 `int64_t` 作为 `std::unordered_map` 的 key，实现简单。多列 GROUP BY 需要组合 key（struct 或 hash），GPU 端需要更复杂的 hash table 结构。在 6 个月的时间预算内，我优先保证核心功能跑通，多列 GROUP BY 留作未来改进。在 TPC-H benchmark 中，我用 l_linestatus（0/1）替代 STRING 分组列，绕过了这个限制。

### 4.2 可以主动展示的技术细节

#### 递归下降 parser 的表达式优先级链

```
parse_expr        := OR 层
parse_and         := AND 层
parse_comparison  := 比较 (=, !=, <, >, <=, >=)
parse_additive    := 加减 (+, -)
parse_multiplicative := 乘除 (*, /)
parse_unary       := 一元负号
parse_primary     := 字面量 / 列引用 / 函数调用 / 括号
```

每个层级调用下一层级，用 while 循环处理左结合的二元运算。这比用 yacc/lex 生成的 parser 更可控，且无外部依赖。

#### GPU 两阶段 Aggregation

```
阶段 1：每个 block 独立处理一批数据，在 shared memory 中维护局部 hash table
         （线性搜索 + atomicAdd 更新 state），输出本 block 的局部聚合结果
阶段 2：把所有 block 的局部结果合并到全局 hash table
         （开放寻址 + 线性探测 + atomicCAS 插入 + atomicAdd/Min/Max 合并）
阶段 3：紧凑化，把全局 hash table 中的非空 slot 提取为输出
```

#### Cost Model 决策流程

```
1. 递归估算 plan tree 的输出行数
2. 行数 ≥ 100,000 → prefer_gpu = true
3. JOIN 节点：估算左右子树行数，小表 swap 到 build side（right child）
4. force_cpu > force_gpu > cost_model.prefer_gpu（优先级）
5. 构建对应算子树（CPU 或 GPU 版本）
```

### 4.3 面试官可能深挖的方向

1. **GPU 内存管理**：为什么不用 RMM？自写 GpuBuffer 的 RAII 怎么处理异常安全？
2. **并发正确性**：GPU kernel 的 atomicAdd 如何保证正确？有没有 race condition？
3. **性能 profiling**：怎么定位原子操作是瓶颈？（答：分析 kernel 执行时间随 probe size 的增长曲线，若非线性增长则说明有串行化点）
4. **SQL 标准兼容性**：为什么不支持子查询？实现子查询需要什么？（答：需要 uncorrelated subquery 在 parser 中展开为 JOIN，correlated subquery 需要嵌套循环执行）
5. **工程权衡**：为什么用 Volcano 模型而不是 codegen？（答：Volcano 简单 10 倍，codegen 需要 LLVM，工程量大，6 个月预算不够）

---

## 5. 简历写法建议

### 5.1 一行版本（用于简历项目栏）

> **LightningDB — GPU 加速列存数据库原型**（C++17/CUDA 13.0，独立实现）｜自研 SQL parser + 列式存储 + CPU/GPU 执行引擎 + cost-based 优化器，88 个测试，GPU Filter 3x speedup，TPC-H 大规模 JOIN 1.35x speedup

### 5.2 三行版本（用于详细项目描述）

> **LightningDB** — 从零实现的 GPU 加速列存数据库原型（C++17/CUDA 13.0，6 个月，10 个里程碑）
> - 独立实现 SQL parser（递归下降）、列式存储（字典编码）、Volcano 执行引擎、GPU Hash Join（开放寻址 + shared memory 优化）、两阶段 GPU Aggregation、cost-based 优化器
> - 88 个单元测试全过；GPU Filter 1M/10M/100M 行均达 3x speedup；TPC-H sf=0.5 大规模 JOIN（500K×2M）GPU 比 CPU 快 1.35x

### 5.3 面试时的一句话定位

"我做了什么：从零写了一个 GPU 数据库，包括 SQL parser、存储引擎、CPU/GPU 执行引擎和查询优化器。
最大收获：理解了 GPU 加速的边界——不是所有查询都能从 GPU 受益，cost model 自动选择路径才是正解。
最大遗憾：GPU Hash Join 的原子操作瓶颈没解决，partition-based probe 是下一步。"
