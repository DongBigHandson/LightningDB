# 从零实现 GPU 加速数据库的 6 个月

> LightningDB 项目技术博客草稿
> 作者：（求职者）
> 时间：2026 年 1 月 - 7 月
> 项目地址：LightningDB（GPU 加速列存数据库原型）

---

## 0. 为什么做这件事

我做了 6 年 C++，主要在计算机视觉和 AI 方向。2025 年遇到公司裁员和欠薪，开始重新想一个问题：**下一个 5 年，技术壁垒在哪？**

CV 和 AI 应用层已经被框架和模型管线高度封装，纯应用层的护城河越来越浅。但有一个方向门槛始终很高、长期价值明确——**数据库系统**。它是基础设施里最难啃的骨头之一：要懂存储、懂执行、懂优化器、懂并发。而 GPU 数据库是其中一个有真实技术增量、还没被彻底卷平的细分领域。

所以我决定从零写一个 GPU 加速列存数据库原型 **LightningDB**，作为求职作品集。目标不是做一个生产级产品，而是**完整走一遍数据库系统的全栈实现**，把每一步的工程决策和性能数据留在台面上。

6 个月，10 个里程碑，~15,000 行 C++/CUDA，88 个单元测试。这篇文章记录过程中的关键决策、踩过的坑、以及最后的性能数据。

---

## 1. 调研：站在谁的肩膀上

动手前我调研了三个主流 GPU 数据库开源项目：

| 项目 | 架构特点 | 我学到什么 |
|------|----------|-----------|
| **HeavyDB**（原 MapD） | Apache 2.0，列存 + GPU 执行 + LLVM codegen | 列存布局、算子分 GPU/CPU 路径、cost model 思路 |
| **BlazingSQL** | 基于 RAPIDS cuDF，SQL → relational algebra → cuDF 算子 | 用 cuDF 做 GPU 算子的工程量很小，但被框架绑死 |
| **PG-Strom** | PostgreSQL 扩展，把查询计划卸载到 GPU | 异构执行的关键是 "什么时候该走 GPU" |

调研结论：**HeavyDB 的全栈自研路线最值得学**，但它的 LLVM codegen 和 Java Calcite parser 在 Windows 上工程量太大。我决定做一个简化版：**自研 parser + 自写 CUDA kernel + Volcano 执行模型**，不依赖 cuDF/RMM/LLVM。

这个决策很重要——后面会讲为什么"不依赖 cuDF"反而成了简历加分项。

---

## 2. 设计决策：哪些地方我选了"更难的路"

### 2.1 放弃 Apache Calcite，自研 SQL parser

数据库圈有个共识："不要自己写 SQL parser"。Calcite、ANTRL 这些工具链成熟，能省几个月。但我最后还是自己写了，理由有三：

1. **Calcite 是 Java 生态**，要 JNI 桥接 C++，引入 JVM 依赖、JSON 序列化开销、Maven 工具链。我的目标是 Windows 上能一键编译，不想背一个 JVM。
2. **学习价值**。parser 是数据库的入口，自己写一遍能彻底搞懂 SQL 文法、表达式优先级、逻辑计划树这些核心概念。
3. **工程量可控**。我只支持 SELECT/WHERE/JOIN/GROUP BY/ORDER BY/LIMIT 子集，递归下降 parser 大约 580 行 C++ 就够了。

最终实现的 parser 支持 6 级表达式优先级链（OR < AND < 比较 < 加减 < 乘除 < 一元 < primary），关键字大小写不敏感，字符串字面量支持单引号转义。20 个单元测试覆盖了 5 种 SQL 模式 + 错误处理。

**踩坑**：表达式优先级一开始写错了，`a + b * c` 算成了 `(a + b) * c`。原因是 `parse_additive` 里没有用 while 循环处理左结合的多个加减。修了一晚上。这个 bug 让我真正理解了"递归下降 parser 的左结合是怎么用 while 实现的"。

### 2.2 放弃 cuDF，自写 CUDA kernel

RAPIDS cuDF 是 GPU 数据处理的标配，相当于 GPU 版的 Pandas。但它有个致命问题：**cuDF C++ 版在 Windows 没有预编译包**。要么自己从源码编译（依赖一堆 conda 环境），要么用 Linux。

考虑到项目要优先 Windows 兼容（用户环境约束），我决定**自写 CUDA kernel**。这反而带来了三个意外收获：

1. **彻底理解 GPU 内存布局**。自己写 `GpuColumn` 把 CPU 列数据拷到 GPU，要处理 `cudaMalloc`/`cudaMemcpy`/对齐，这些东西用 cuDF 是看不到的。
2. **简历加分**。"自写 CUDA kernel 实现 Hash Join" 比 "用 cuDF API 拼 Hash Join" 含金量高得多。
3. **可控性**。cuDF 的 groupby 是黑盒，我想做"两阶段聚合"（shared memory 局部 + global 合并）这种定制优化，必须自己写。

代价是工程量大了 3-4 倍。但这个决策在求职时被多次正面提到——面试官看到"自写 kernel"会主动追问实现细节，这正好是我能讲清楚的。

### 2.3 Volcano 模型而非 codegen

HeavyDB 用 LLVM codegen 把整个查询编译成一个 kernel，性能最好。但 LLVM 在 Windows 上集成成本高，而且 codegen 的工程复杂度是 Volcano 的 10 倍。

我选了 **Volcano 拉模型 + 向量化**（批 65536 行）。每个算子实现 `next()` 接口，Pipeline 驱动算子链。简单、可调试、每个算子能独立测。代价是算子间有虚函数调用开销，但在我的数据规模下不是瓶颈。

这个权衡的本质是：**6 个月的时间预算里，先保证全链路跑通，再谈极致优化**。

---

## 3. 实现里最难的部分

### 3.1 GPU Hash Join 的正确性调试

GPU Hash Join 是整个项目最难的一块。我实现了两版：

- **V1**：基础版，build 阶段用 `atomicCAS` 占用 hash table slot + `atomicExch` 维护链表头（开放寻址 + 分离链式），probe 阶段两阶段 count+write。
- **V2**：共享内存优化版，build side 小时把 hash table 加载到 shared memory，probe 时读 shared memory 而非 global memory。

V2 的优化思路很直觉：shared memory 延迟 20 cycles，global memory 200 cycles，差 10 倍。但实测在 10M×1K 场景下 V2 **反而比 V1 慢**。我花了两天才想明白为什么：

> 10M×1K 的瓶颈不在 hash table 读取，而在 probe kernel 的 `atomicAdd` 输出阶段。每个 block 都要协作加载同一份 hash table 到 shared memory，10M probe → 39K 个 block 重复加载，加载开销超过了减少 global memory 访问的收益。

**这是一个"优化错了瓶颈"的教训**。性能优化必须先 profile 定位瓶颈，不能凭直觉。这件事我写进了简历的面试准备材料里。

正确性调试也踩了坑。GPU 线程并发执行顺序不确定，`atomicAdd` 的执行顺序不固定，导致输出行顺序和 CPU 不同。我一开始直接逐行对比 GPU/CPU 输出，总是对不上。后来改成**两边分别排序后对比**，才过了正确性验证。

### 3.2 两阶段 GPU Aggregation

CPU aggregation 简单：`std::unordered_map<int64_t, AggState>` 一把梭。GPU 上不能这么做，因为 GPU 没有 STL，而且全局 hash table 的原子操作会串行化。

我实现了**两阶段聚合**：

```
阶段 1：每个 block 独立处理一批数据，在 shared memory 中维护局部 hash table
         （线性搜索 + atomicAdd 更新 state），输出本 block 的局部聚合结果
阶段 2：把所有 block 的局部结果合并到全局 hash table
         （开放寻址 + 线性探测 + atomicCAS 插入 + atomicAdd/Min/Max 合并）
阶段 3：紧凑化，把全局 hash table 中的非空 slot 提取为输出
```

1M 行 1000 groups 只需 25ms，比 CPU 快约 12x。这是整个项目最漂亮的 GPU 加速结果。

但这个设计有个致命缺陷——**小分组场景下 GPU 反而慢**。TPC-H Q1 只有 2 个分组（l_linestatus 0/1），GPU 两阶段聚合的 shared memory 初始化固定开销 ~5ms，而 CPU 只需 15ms。最终 Q1 GPU 比 CPU 慢 9 倍。

这个坑让我意识到：**GPU 加速不是"数据量大就快"，而是"并行度足够大才快"**。2 个分组根本喂不饱 4608 个 CUDA core。改进方向是加一个小数据 fast path，但 6 个月预算用完了，留作 future work。

---

## 4. 性能数据：哪些查询 GPU 真的快

6 个月跑下来，TPC-H 风格查询的 CPU vs GPU 对比（sf=0.5）：

| 查询 | 算子组合 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Q5 | 大规模 JOIN（500K×2M） | 607ms | 448ms | **1.35x** |
| Q8 | JOIN + FILTER | 168ms | 142ms | **1.18x** |
| Q10 | JOIN + FILTER + PROJECT | 223ms | 202ms | **1.10x** |
| Q1 | 小分组聚合（2 groups） | 15ms | 140ms | 0.11x |
| Q3 | JOIN + AGG（中小规模） | 111ms | 145ms | 0.77x |

单算子层面，GPU 优势更明显：

| 算子 | 数据规模 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Filter | 1M 行 | 123ms | 41ms | **3.0x** |
| Aggregation | 1M 行 (1000 groups) | ~300ms | 25ms | **~12x** |

**核心结论**：

1. **大数据 Filter / Aggregation**：GPU 优势明显（3x-12x），并行扫描和两阶段聚合充分发挥了 SM 算力。
2. **大规模 JOIN**：GPU 有优势（1.35x），但收益不如 Filter 大——因为 `atomicAdd` 输出阶段串行化严重。
3. **小数据量**：GPU 全面劣势。kernel launch + PCIe 传输的固定开销主导，2M 行数据传输就要 ~8ms。

这就是为什么 M9 我做了 cost-based 优化器：**行数估算 ≥ 10万 → GPU，否则 → CPU**。这个阈值是通过 benchmark 标定的。让数据库自己选路径，比无脑全走 GPU 强得多。

---

## 5. 三个核心教训

### 教训 1：GPU 不是银弹

刚上手时我天真地以为"GPU 一定比 CPU 快"。做完 M5 的 Filter benchmark（3x speedup）信心爆棚，结果 M7 的 Hash Join 在 10M×1K 场景下 GPU **比 CPU 慢 28%**，直接打脸。

根因是 `atomicAdd` 的串行化。10M probe × 1 match = 1000 万次原子加，全部排队在全局内存上。这让我第一次真正理解"GPU 的并行不是免费的"——并发数据结构的设计比 CPU 难一个数量级。

### 教训 2：数据传输是隐形杀手

多算子 pipeline 里，中间结果在 CPU↔GPU 间反复传输，会抵消计算加速。Q3（JOIN + AGG）就是典型：JOIN 输出 500K 行传回 CPU，再传 GPU 做 AGG，两个来回的 PCIe 传输 ~16ms，比计算时间还长。

正确做法是**中间结果常驻 GPU**，让 GpuBatch 在算子间传递不经过 CPU。这是 HeavyDB 的做法，但我没时间实现了。这个教训让我理解了为什么 GPU 数据库都强调 "data stays on GPU"。

### 教训 3：Cost Model 比算子实现更重要

M9 之前我手工指定 CPU/GPU 路径。M9 做完 cost model 后，数据库自动选路径，benchmark 整体性能反而提升——因为小数据查询不再被无脑扔给 GPU。

这件事让我意识到：**异构计算的关键不是 "GPU 跑得多快"，而是 "什么时候该用 GPU"**。一个聪明的调度器比一个更快的 kernel 价值更高。PG-Strom 的设计哲学就是这个。

---

## 6. 如果重新做，我会怎么改

1. **中间结果常驻 GPU**：GpuBatch 在算子间传递，不经过 CPU。预计能把 Q3 从 0.77x 提到 1.2x。
2. **GPU 内存池**：预分配池替代 cudaMalloc/cudaFree，减少 1-5ms/查询的分配开销。
3. **Partition-based Hash Join**：radix partition 替代原子操作，解决大 probe side 的串行化瓶颈。预计能把 10M×1K 从 0.71x 提到 1.5x。
4. **多列 GROUP BY**：当前只支持单列 INT64，用组合 hash 支持多列。这样能跑完整版 Q1。
5. **Filter Pushdown**：把 Filter 下推到 Scan 层，减少 JOIN 输入。预计 Q5/Q8/Q10 提升 20-50%。

这 5 个改进里，前 3 个是工程优化，后 2 个是功能扩展。如果再给我 3 个月，前 3 个能做完，整体 GPU 加速比能从平均 1.0x 提到 1.5x 左右。

---

## 7. 求职价值：这个项目能证明什么

写到这里，作为求职作品集，LightningDB 想证明的是：

1. **系统级全栈能力**：从 SQL 文法到存储引擎到 GPU kernel 到优化器，每个层级都能独立实现，不是只会调 API。
2. **异构计算的工程判断**：理解 GPU 加速的边界，知道什么时候该用 GPU、什么时候不该用，能设计 cost model 自动决策。
3. **性能分析与调试能力**：能定位原子操作串行化、PCIe 传输、kernel launch 三类瓶颈，并提出明确的优化路线。
4. **工程闭环**：88 个测试、可复现的 benchmark、完整的文档，不是 demo 代码。

简历上一句话版本：

> **LightningDB — GPU 加速列存数据库原型**（C++17/CUDA 13.0，独立实现）｜自研 SQL parser + 列式存储 + CPU/GPU 执行引擎 + cost-based 优化器，88 个测试，GPU Filter 3x speedup，TPC-H 大规模 JOIN 1.35x speedup

面试时我会主动说三个数字：**3x（Filter）、12x（Aggregation）、1.35x（大规模 JOIN）**，以及一个反面案例：**Q1 GPU 比 CPU 慢 9 倍**。能讲清楚"为什么慢"比只讲"哪里快"更能体现工程理解。

---

## 8. 写在最后

6 个月，从一行代码没写到 88 个测试全过、5 个 TPC-H 查询能跑、GPU 在大规模场景下确实验证了加速。这个项目让我真正理解了"数据库系统"这四个字的重量——它不是某一个算法、某一个数据结构，而是一整套**从语言到存储到执行到优化的协同设计**。

GPU 加速只是这个项目的一个切入口。真正有价值的是过程中建立的系统思维：**每一个工程决策都有 trade-off，性能数字背后都是具体的瓶颈，没有银弹，只有权衡**。

如果这篇文章对同样在学数据库/GPU 编程的人有帮助，欢迎交流。代码和完整文档在 [LightningDB 仓库](.)。

---

> **相关文档**
> - [性能分析报告](performance-analysis.md)：各算子瓶颈的深度分析
> - [TPC-H Benchmark 结果](../results/tpch_results.md)：5 个查询的完整数据
> - [简历素材](resume-bullets.md)：bullet points + 面试 Q&A
> - [M7 GPU Hash Join 优化对比](join-optimization.md)：V1 vs V2 的详细对比
