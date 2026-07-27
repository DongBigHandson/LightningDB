# LightningDB

从零实现的 GPU 加速列存数据库原型。求职作品集项目。

独立实现 SQL parser、列式存储、CPU/GPU 双路径执行引擎和 cost-based 查询优化器，88 个单元测试，TPC-H 大规模 JOIN 场景 GPU 比 CPU 快 1.35x。

## 技术栈

- **C++17 + CUDA 13.0**，无外部运行时依赖（不依赖 cuDF/RMM）
- **MSVC 19.44**（VS 2022 BuildTools），CMake ≥ 3.20
- **GPU**: NVIDIA RTX 5060 Ti 16GB（Blackwell, SM 12.0, 4608 CUDA cores）
- **测试**: Google Test 1.14 + Google Benchmark 1.8（FetchContent 集成）

## 功能特性

| 模块 | 实现 |
|------|------|
| SQL Parser | 自研递归下降 parser（~580 行 C++），支持 SELECT/WHERE/JOIN/GROUP BY/ORDER BY/LIMIT，6 级表达式优先级 |
| 列式存储 | Column/Chunk/Table/Catalog 四层架构，StringColumn 字典编码，Chunk 固定 65536 行 |
| 执行引擎 | Volcano 拉模型 + 向量化（批 65536 行），Scan/Filter/Project/HashJoin/Aggregation 五大算子 |
| GPU 算子 | 自写 CUDA kernel：Scan/Filter（thrust compaction）、Hash Join（V1 基础 + V2 共享内存优化）、两阶段 Aggregation |
| 优化器 | Cost-based，行数估算 + CPU/GPU 路径自动切换（< 10万行 → CPU，≥ 10万行 → GPU）+ JOIN build side swap |

## 架构

```
SQL 文本
  │
  ▼
┌───────────────┐    递归下降 tokenizer + 语法分析
│  SQL Parser   │    （sql/parser/sql_parser.cpp）
└───────┬───────┘
        │ LogicalPlan
        ▼
┌───────────────┐    行数估算 + CPU/GPU 路径选择 + JOIN swap
│  Optimizer    │    （sql/optimizer/cost_model.cpp）
└───────┬───────┘
        │ PhysicalPlan
        ▼
┌───────────────────────────────────────────────┐
│  Volcano 执行引擎（executor/pipeline/）       │
│  ┌─────┐  ┌───────┐  ┌──────┐  ┌─────┐  ┌───┐ │
│  │Scan │→│Filter │→│Join  │→│Agg  │→│Prj│ │
│  └─────┘  └───────┘  └──────┘  └─────┘  └───┘ │
│     每个算子有 CPU 版 + GPU 版（USE_GPU=ON）   │
└─────────────────────┬─────────────────────────┘
                      │
                      ▼
┌───────────────┐    Column/Chunk/Table/Catalog
│  列式存储      │    （storage/）
│  字典编码      │
└───────────────┘
```

## Quick Start

### 编译

```powershell
cd d:\Code\CPP\Database\LightningDB

cmake -B build -S . -G "Visual Studio 17 2022" -A x64 ^
  -T "version=14.44,cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" ^
  -DUSE_GPU=ON -DUSE_V2_SHARED_MEM=ON

cmake --build build --config Release
```

> 不带 `-DUSE_GPU=ON` 时只编译 CPU 算子（默认），可在无 GPU 环境下运行 CPU 测试。

### 跑测试

```powershell
ctest --test-dir build --build-config Release --output-on-failure
```

或单独跑某个测试套件：

```powershell
.\build\bin\Release\lightningdb_storage_test.exe
.\build\bin\Release\lightningdb_sql_test.exe
.\build\bin\Release\lightningdb_executor_test.exe
.\build\bin\Release\lightningdb_join_test.exe
.\build\bin\Release\lightningdb_agg_test.exe
.\build\bin\Release\lightningdb_optimizer_test.exe
.\build\bin\Release\lightningdb_gpu_test.exe       # 需 USE_GPU=ON
.\build\bin\Release\lightningdb_gpu_join_test.exe  # 需 USE_GPU=ON
```

### 跑 TPC-H Benchmark

```powershell
# sf=0.5 数据集（customer 50K / orders 500K / lineitem 2M），3 次重复
.\build\bin\Release\tpch_bench.exe 0.5 3

# 小数据量快速验证
.\build\bin\Release\tpch_bench.exe 0.05 1
```

数据由内置合成生成器产生（`tools/tpch_data.h`），无需 TPC-H dbgen。详见 [results/tpch_results.md](results/tpch_results.md)。

### 跑单算子 Benchmark

```powershell
.\build\bin\Release\gpu_filter_bench.exe   # 1M/10M/100M 行 Filter
.\build\bin\Release\gpu_join_bench.exe     # GPU Hash Join V1 vs V2
```

## Benchmark 结果摘要

### 单算子

| 算子 | 数据规模 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Filter | 1M 行 | 123ms | 41ms | **3.0x** |
| Filter | 100M 行 | 12,300ms | 4,100ms | **3.0x** |
| Aggregation | 1M 行 (1000 groups) | ~300ms | 25ms | **~12x** |
| Hash Join V2 | 1M×10K | 44.4ms | 40.0ms | **1.11x** |

### TPC-H 查询（sf=0.5）

| 查询 | 算子组合 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Q5 | 大规模 JOIN（500K×2M） | 607ms | 448ms | **1.35x** |
| Q8 | JOIN + FILTER | 168ms | 142ms | **1.18x** |
| Q10 | JOIN + FILTER + PROJECT | 223ms | 202ms | **1.10x** |
| Q1 | 小分组聚合（2 groups） | 15ms | 140ms | 0.11x |
| Q3 | JOIN + AGG（中小规模） | 111ms | 145ms | 0.77x |

**核心结论**：GPU 在大数据 Filter / Aggregation / 大规模 JOIN 场景有明确优势；小数据量时 kernel launch + PCIe 传输开销主导，cost model 自动切换 CPU 路径。详见 [docs/performance-analysis.md](docs/performance-analysis.md)。

## 目录结构

```
LightningDB/
├── sql/                # 自研 SQL parser + 优化器
│   ├── parser/         # 递归下降 parser（tokenizer + 语法分析）
│   ├── plan/           # LogicalPlan / PhysicalPlan
│   └── optimizer/      # Cost-based 优化器（M9）
├── storage/            # 列式存储（Column/Chunk/Table/Catalog）
├── executor/           # Volcano 执行引擎
│   ├── scan/ filter/ join/ agg/ project/   # 算子（CPU + GPU）
│   └── pipeline/       # Pipeline 调度 + Executor 入口
├── gpu/                # CUDA kernel + GpuBuffer/GpuColumn
├── tools/              # TPC-H 数据生成 + 加载
├── bench/              # Google Benchmark 用例
├── tests/              # 88 个单元测试
├── docs/               # 设计文档 + 性能分析 + 求职素材
└── results/            # benchmark 原始输出 + 报告
```

## 设计文档

- [项目 Spec](../.trae/specs/build-gpu-database-from-scratch/spec.md) — 10 个里程碑（M1-M10）完整规划
- [M7 GPU Hash Join 优化对比](docs/join-optimization.md) — V1 基础版 vs V2 共享内存优化
- [M10 性能分析报告](docs/performance-analysis.md) — 各算子瓶颈分析 + 优化方向
- [TPC-H Benchmark 结果](results/tpch_results.md) — 5 个简化查询 CPU vs GPU 对比
- [技术博客草稿](docs/blog-draft.md) — "从零实现 GPU 加速数据库的 6 个月"
- [简历素材](docs/resume-bullets.md) — bullet points + 面试准备
- [HeavyDB 调研](../research/heavydb-architecture.md) | [BlazingSQL 调研](../research/blazingsql-architecture.md) | [PG-Strom 调研](../research/pgstrom-architecture.md)

## 里程碑

| 里程碑 | 内容 | 状态 |
|--------|------|------|
| M1 | 项目骨架 + CMake | ✅ |
| M2 | 列式存储（Column/Chunk/Table/Catalog） | ✅ |
| M3 | 自研 SQL parser（递归下降） | ✅ |
| M4 | CPU 执行引擎 + Scan/Filter/Project | ✅ |
| M5 | GPU Scan + Filter（自写 CUDA kernel） | ✅ |
| M6 | CPU Hash Join | ✅ |
| M7 | GPU Hash Join（V1 + V2 共享内存优化） | ✅ |
| M8 | Aggregation（CPU + GPU 两阶段） | ✅ |
| M9 | Cost-based 查询优化器 | ✅ |
| M10 | TPC-H benchmark + 性能分析 + 求职素材 | ✅ |

## License

Apache License 2.0
