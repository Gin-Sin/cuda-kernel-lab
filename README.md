# CUDA Kernel Lab

一个面向性能工程的 CUDA 经典题教程仓库。它借鉴 LeetGPU 的练习形式，但把重点放在“为什么更快”：每个算子都保留多个可单独测量的 CUDA 优化阶段、一个 TileLang 实现、一个 PyTorch 参考实现，以及一份中文 HTML 分析文档。

## 首批算子

| 目录 | 核心问题 | 优化主线 |
|---|---|---|
| `01_vector_add` | 向量加 | 合并访问 → `float4` → grid-stride + ILP |
| `02_reduce_sum` | 求和规约 | 原子争用 → shared tree → warp shuffle → 向量化 |
| `03_transpose` | 矩阵转置 | 非合并写 → shared tile → padding 消除 bank conflict |
| `04_softmax` | 行 Softmax | 串行行处理 → block reduction → warp → 寄存器缓存 |
| `05_layernorm` | LayerNorm | 多遍统计 → block reduction → Welford → 向量化融合 |
| `06_gemm` | SGEMM | 每元素全局访存 → shared tiling → register tiling |

## 快速开始

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
python tools/run_all.py --build-dir build --output results/b300.json
python tools/roofline.py results/b300.json --hbm-gbps <实测值> --compute-tflops <实测值>
```

Python 版本：

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python operators/04_softmax/pytorch_impl.py
python operators/04_softmax/tilelang_impl.py
```

直接打开 [`docs/index.html`](docs/index.html) 阅读教程。站点是无构建依赖的静态 HTML，便于在离线 GPU 机器上查看。当前 B300 的六段式分析见 [`docs/b300-report.html`](docs/b300-report.html)。

## 统一测量协议

1. 明确数学边界、dtype、shape、布局、阶段的 launch 数与缓存假设。
2. JIT/AOT 与输入初始化不计时；先 warm-up，再用 CUDA event 记录 100 次，报告 median/p10/p90。
3. 同时报 `useful FLOPs`、ideal compulsory HBM bytes、ideal AI；NCU 数据存在时再报 actual DRAM bytes 与 executed work，三者不能混用。
4. Roofline 的 HBM/compute roof 必须来自独立的饱和微基准；没有校准值时不伪造，只输出 provisional 模型。
5. 用 Little's Law 检查并发需求：`required_in_flight_bytes ~= latency_seconds * target_bandwidth_Bps`。occupancy 只表示 resident warps，不等价于 eligible warps 或有效 ILP。
6. NCU 结论至少由一个 throughput counter 和一个 mechanism counter 共同支持。

更完整的命令和字段说明见 [`docs/measurement.html`](docs/measurement.html)。

## 约定

- FMA = 2 FLOPs。
- CUDA benchmark 默认 FP32；GEMM 的 TileLang 版本使用 FP16 输入、FP32 累加以展示 Tensor Core 路径，文档中单独标注，不能与 SGEMM 点直接比较。
- benchmark 输出 JSON Lines；`tools/run_all.py` 聚合为 JSON。
- 设置 `LAB_STAGE=03_float4_load` 可只运行/剖析某个阶段。
- 默认 shape 适合数据中心 GPU，可用各 binary 的位置参数缩小问题。
- 所有阶段先做正确性检查，再报告性能。

## B300 运行

本仓库位于共享路径，可在 GPU workload 容器中运行：

```bash
ssh -p "$SSHD_PORT" root@127.0.0.1
cd /kl_infra_infer_alg/xianjianwen/b300-zp-mega-pack/cuda-kernel-lab
CUDA_VISIBLE_DEVICES=0 CUDACXX=/usr/local/cuda/bin/nvcc cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=103
CUDA_VISIBLE_DEVICES=0 cmake --build build -j
CUDA_VISIBLE_DEVICES=0 python tools/run_all.py --build-dir build --output results/b300.json
```

复现单阶段 NCU：

```bash
CUDA_VISIBLE_DEVICES=0 tools/profile_stage.sh \
  ./build/gemm_bench 03_float4_load 'gemm_stage3::kernel' 11 gemm_float4
```

## 当前 B300 快照

- 所有 23 个 CUDA stage 通过正确性检查；6 个 TileLang 实现均已 JIT 并与 PyTorch 对照通过。
- 独立 HBM copy roof：6.779 TB/s；严格 FP32 cuBLAS roof：68.525 TFLOP/s；ridge：10.109 FLOP/byte。
- 最佳阶段相对最初阶段：Vector 1.75×、Reduction 1325×、Transpose 3.94×、Softmax 9.40×、LayerNorm 10.12×、SGEMM 3.91×。
- 原始时延、校准与 NCU 摘要在 [`results/`](results/)；HTML 报告不会把 NCU duration 混入 event timing。

## 参考资料

- [LeetGPU Challenges](https://leetgpu.com/challenges/)
- [TileLang 官方仓库与示例](https://github.com/tile-ai/tilelang/)
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA Nsight Compute Profiling Guide: Roofline](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)
