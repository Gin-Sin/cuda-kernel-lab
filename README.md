# CUDA Kernel Lab

一个面向性能工程的 CUDA 经典题教程仓库。它借鉴 LeetGPU 的练习形式，但把重点放在“为什么更快”：每个算子都保留多个可单独测量的 CUDA 优化阶段、一个 TileLang 实现、一个 PyTorch 参考实现，以及一份中文 HTML 分析文档。

## 算子课程

| 目录 | 核心问题 | 优化主线 |
|---|---|---|
| `01_vector_add` | 向量加 | 合并访问 → `float4` / ILP → `cp.async` 负对照 |
| `02_reduce_sum` | 求和规约 | shared / shuffle → 两阶段规约 → cluster / DSMEM 单 launch |
| `03_transpose` | 矩阵转置 | shared tile → padding / XOR swizzle → `cp.async` |
| `04_softmax` | 行 Softmax | register cache → online pair / 128-bit I/O → wide-row cluster |
| `05_layernorm` | LayerNorm | sum/sumsq / Welford → register reload → cluster Welford |
| `06_gemm` | GEMM | FP32 tiling → WMMA → Blackwell 2-SM TMA / UMMA / TMEM |
| `07_topk` | Row Top-K | register/radix 对照 → warp k-way merge → shape dispatch |
| `08_prefix_sum` | Row + Device Prefix | reusable inclusive/exclusive → device look-back → compaction/radix fusion |
| `09_rmsnorm` | Fused Residual RMSNorm | FP16 I/O + FP32 reduce → shuffle → half2 register residency |
| `10_rope` | GQA RoPE | split/interleaved layout → cached table → half2 + cache offset |
| `11_quantization` | INT8 / FP8 | per-channel pack4 → W8A8 DP4A → E4M3 KV cache |

## 快速开始

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
python tools/run_all.py --build-dir build --output results/b300.json
python tools/run_extended.py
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

直接打开 [`docs/index.html`](docs/index.html) 阅读教程。Transpose 提供“预测 → 局部改码 → B300 实测回放 → 因果复盘”的交互实验，覆盖 padding、XOR swizzle 与 `cp.async`。[`docs/interview-track.html`](docs/interview-track.html) 对照 18 个经典 CUDA 主题，提供搜索、筛选、随机练习、计时器、掌握度和本地草稿；RoPE 与 Quantization 已转为 measured，Attention/decode 与完整 Sort 保持公开 gap。[`docs/foundations.html`](docs/foundations.html) 补齐地址映射、collectives、ArgMax 语义、同步与正确性地基。学习状态仅保存在浏览器本地。

推荐在仓库根目录启动静态服务器，以便浏览器稳定保存学习进度：

```bash
python3 -m http.server 8765
# 打开 http://127.0.0.1:8765/operators/03_transpose/tutorial.html
```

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
- CUDA benchmark 主边界默认 FP32。GEMM 的 WMMA track 使用 TF32 input / FP32 accumulate；Blackwell track 使用 FP16 input/output / FP32 accumulate。三条路径使用不同校准 roof，不能连成同一条加速折线。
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

Blackwell GEMM 是可选 target，需要 CUTLASS headers；CMake 会依次检查仓库 third-party、PyTorch 的 CUTLASS 与 NVIDIA MathDx 路径，也可显式传入 `-DCUTLASS_INCLUDE_DIR=/path/to/cutlass/include`。该 target 使用 `-arch=sm_103a`。

复现单阶段 NCU：

```bash
CUDA_VISIBLE_DEVICES=0 tools/profile_stage.sh \
  ./build/gemm_bench 03_float4_load 'gemm_stage3::kernel' 11 gemm_float4
```

## 当前 B300 快照

- 73 个可执行 CUDA stages/variants：69 个主边界点与 4 个额外 cross-boundary stages；本轮主表 69/69、扩展 sweep 50/50 正确。
- 独立 roofs：HBM copy 6.795 TB/s、严格 FP32 68.517 TFLOP/s、TF32 TensorOp 946.432 TFLOP/s、FP16 TensorOp 1973.393 TFLOP/s。
- Blackwell 2-SM TMA/UMMA/TMEM GEMM 在 4096³ 达约 1.52 PFLOP/s；NCU Tensor pipe 77.2%，SASS 确认 TMA multicast、two-CTA UMMA 与 TMEM load。
- Transpose `cp.async`、Reduce/Softmax/LayerNorm 的 cluster 路线及 Vector `cp.async` 负对照都保留为可运行实验。Top-K 通过 rows sweep 分派；Prefix Sum 已进入 compaction/radix consumer；RoPE 覆盖 GQA/layout/cache offset；量化覆盖 per-channel INT8、DP4A 与 FP8 KV cache。
- 原始时延、校准与 NCU 摘要在 [`results/`](results/)；HTML 报告不会把 NCU duration 混入 event timing。

## 参考资料

- [LeetGPU Challenges](https://leetgpu.com/challenges/)
- [CUDA Operator Interview 对照课程](https://kkcocoa.github.io/cuda-operator-interview/)
- [TileLang 官方仓库与示例](https://github.com/tile-ai/tilelang/)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
- [QuACK](https://github.com/Dao-AILab/quack)
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA Nsight Compute Profiling Guide: Roofline](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)
