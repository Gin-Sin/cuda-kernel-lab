(function () {
  "use strict";

  const main = (window.KERNEL_LAB_DATA || {}).records || [];
  const extended = (window.KERNEL_LAB_EXTENDED || {}).records || [];
  const ncu = window.KERNEL_LAB_NCU || {};

  const stages = [
    { op: "Vector Add", key: "vector_add", stage: "10_cp_async_shared_negative", mechanism: "cp.async G→S→register", verdict: "negative", note: "无复用，多绕一次 shared；作为“不该异步化”的对照。" },
    { op: "Reduce", key: "reduce_sum", stage: "10_cluster_dsmem_single_launch", mechanism: "8-CTA cluster + DSMEM", verdict: "negative", profiled: true, note: "消掉 global partial 与第二次 launch，但默认 shape 只有一个 cluster。" },
    { op: "Transpose", key: "transpose", stage: "10_cp_async_padded", mechanism: "cp.async + 32×33 tile", verdict: "best", profiled: true, note: "真实异步搬运；默认 shape 成为本轮最快阶段。" },
    { op: "Softmax", key: "softmax", stage: "10_online_float4", mechanism: "online (m,d) + 128-bit I/O", verdict: "tradeoff", note: "稳定、可合并且 register resident；1024 列不及双遍 register cache。" },
    { op: "Softmax", key: "softmax", stage: "11_cluster_wide_row", mechanism: "wide-row cluster + DSMEM", verdict: "negative", extendedShape: { rows: 1024, cols: 8192 }, note: "8192 列真实 cluster path；通信成本高于单 CTA。" },
    { op: "LayerNorm", key: "layernorm", stage: "10_welford_register_x", mechanism: "Welford + register-resident X", verdict: "tradeoff", note: "把稳定统计与少一次 X reload 合并；与不稳定 sum/sumsq 分开比较。" },
    { op: "LayerNorm", key: "layernorm", stage: "11_cluster_wide_row", mechanism: "wide-row cluster Welford", verdict: "negative", extendedShape: { rows: 1024, cols: 8192 }, note: "跨 CTA Welford 可运行，但默认 wide-row sweep 不占优。" },
    { op: "RMSNorm", key: "rmsnorm", stage: "03_half2_register", mechanism: "fused residual + FP32 reduce + half2 + register residency", verdict: "best", profiled: true, note: "移除第二遍 X/Residual 读取；event ideal payload 4.31 TB/s，NCU actual/ideal bytes 约 1.004×。" },
    { op: "GEMM", key: "gemm", stage: "10_persistent_cta", mechanism: "persistent tile scheduler", verdict: "negative", note: "保留 FP32 CUDA-core contract；调度开销未被 tile 数摊薄。" },
    { op: "GEMM", key: "gemm", stage: "11_wmma_tf32_tensor_core", mechanism: "WMMA TF32", verdict: "negative", note: "Tensor Core 入门负例：没有 shared reuse，不能靠指令名称获得性能。" },
    { op: "GEMM", key: "gemm", stage: "12_wmma_shared_reuse", mechanism: "WMMA + 64×64 shared reuse", verdict: "best-classic", note: "同一 TF32/FP32-accumulate 边界下修复复用，成为经典 track 最快点。" },
    { op: "GEMM", key: "gemm", stage: "20_cutlass_sm100_tma_umma_2sm", mechanism: "2-SM TMA + UMMA + TMEM + warp specialization", verdict: "best", profiled: true, extendedShape: { m: 4096, n: 4096, k: 4096 }, note: "独立 FP16/FP32-accumulate contract；不是把 FP32 SGEMM 偷换精度。" },
    { op: "Top-K", key: "topk", stage: "10_warp_kway_merge", mechanism: "warp k-way head merge", verdict: "conditional", extendedShape: { rows: 8192, cols: 1024, k: 8 }, note: "行数较少时缩短单行关键路径；默认 32768 行时通信收益消失。" },
    { op: "Top-K", key: "topk", stage: "11_shape_dispatch", mechanism: "measured shape dispatch", verdict: "conditional", note: "用 sweep 选择 serial 或 warp k-way，而非全局宣称一个版本最佳。" },
    { op: "Prefix Sum", key: "prefix_sum", stage: "10_vectorized_warp_scan", mechanism: "4 items/thread + two-level warp scan", verdict: "tradeoff", note: "完全自写的层次 scan；默认 shape 略慢于 CUB BlockScan。" },
    { op: "Prefix Sum", key: "prefix_sum", stage: "11_reusable_inclusive_exclusive", mechanism: "generic warpScan/blockScan + explicit semantics", verdict: "tradeoff", note: "可复用模板显式返回 inclusive/exclusive；默认 shape 只比 CUB 慢约 2.5%。" },
    { op: "Scan application", key: "scan_application", stage: "31_fused_compaction", mechanism: "predicate + BlockScan + stable scatter", verdict: "best", note: "将 flag/offset 中间数组留在寄存器/shared，单 kernel 比三段式快 6.27×。" },
    { op: "Scan application", key: "scan_application", stage: "32_fused_radix_split", mechanism: "exclusive zero scan + stable one-bit partition", verdict: "conditional", note: "真实的一位 radix pass primitive；不冒充完整排序。" },
    { op: "Device Scan", key: "prefix_sum_device", stage: "20_device_serial", mechanism: "single-thread baseline", verdict: "baseline", extendedShape: { elements: 16777216 }, note: "新的 device-wide 边界。" },
    { op: "Device Scan", key: "prefix_sum_device", stage: "21_cub_device_scan", mechanism: "CUB decoupled look-back", verdict: "best", extendedShape: { elements: 16777216 }, note: "生产级库参照。" },
    { op: "Device Scan", key: "prefix_sum_device", stage: "22_decoupled_lookback", mechanism: "custom decoupled look-back + acquire/release", verdict: "tradeoff", extendedShape: { elements: 16777216 }, note: "真实跨 CTA 状态协议；用于学习 memory ordering，性能不冒充 CUB。" },
    { op: "RoPE", key: "rope", stage: "02_cached_split_half2", mechanism: "GQA + explicit positions + cached split-half half2", verdict: "best", profiled: true, note: "两组旋转/thread；NCU 4.43 TB/s DRAM、2.17 eligible warps/scheduler。" },
    { op: "INT8 quant", key: "quantization", stage: "02_per_row_half2_pack4", mechanism: "per-channel scale + register residency + pack4 store", verdict: "best", profiled: true, note: "四个 FP16 跨归约留在寄存器，同契约下比 shared/reread 阶段快 2.27×。" },
    { op: "W8A8 GEMV", key: "quant_dp4a_gemv", stage: "11_warp_dp4a", mechanism: "warp-row IDP.4A.S8.S8 + post-reduce dequant", verdict: "best", profiled: true, note: "SASS 确认 DP4A；默认 shape 比 scalar INT8 MAC 快 4.96×。" },
    { op: "FP8 KV", key: "quant_fp8_kv", stage: "21_warp_per_vector", mechanism: "warp max + scalar E4M3 conversion", verdict: "best", profiled: true, note: "修复 thread-per-vector 依赖链，默认 shape 快 10.6×。" },
    { op: "FP8 KV", key: "quant_fp8_kv", stage: "22_warp_half2_fp8x2", mechanism: "half2 load + fp8x2 store", verdict: "negative", note: "同一 warp mapping 下反而慢 16.9%，保留为 vector type 负例。" }
  ];

  const remaining = [
    ["Vector Add", "与 producer/consumer fusion；alignment/shape dispatch"],
    ["Reduce", "多 cluster / multi-tile persistent reduction 与规模分派"],
    ["Transpose", "TMA tensor descriptor、multistage pipeline、生产级 tensor-layout swizzle"],
    ["Softmax / Norm", "mbarrier/TMA pipeline、register/SMEM/GMEM reload 自动配置"],
    ["GEMM", "自写 CuTe UMMA 教学分解、PDL 与 fused epilogue"],
    ["Top-K", "multi-CTA radix select、index bit packing、fused Top-K softmax/sampling"],
    ["Prefix Sum", "全数组 compaction、multi-pass radix histogram、sampling CDF fusion"],
    ["Inference operators", "prefill/FlashAttention、decode/paged attention、GEMV split-K/shape dispatch"],
    ["Sort / Quantization", "bitonic/完整 radix sort、group-wise weight packing、FP8 attention consumer"]
  ];

  function sameShape(a, b) {
    return Object.entries(b || {}).every(([key, value]) => a && a[key] === value);
  }

  function recordFor(stage) {
    const source = stage.extendedShape ? extended : main;
    return source.find(record => record.op === stage.key && record.stage === stage.stage && (!stage.extendedShape || sameShape(record.shape, stage.extendedShape)));
  }

  function badge(label, state) {
    return `<span class="status-badge ${state ? "is-on" : "is-off"}">${state ? "✓" : "○"} ${label}</span>`;
  }

  function formatResult(record) {
    if (!record) return "等待重新测量";
    const rate = record.useful_tflops > 0
      ? `${record.useful_tflops.toFixed(1)} TFLOP/s`
      : `${record.ideal_payload_gbps.toFixed(0)} GB/s ideal`;
    const shape = record.shape ? `<small>${Object.values(record.shape).join("×")}</small>` : "";
    return `<strong>${record.median_ms.toFixed(4)} ms</strong> · ${rate}${shape}`;
  }

  function renderRows(filter) {
    const tbody = document.querySelector("#modern-stage-body");
    if (!tbody) return;
    const visible = stages.filter(stage => filter === "all" || (filter === "profiled" && stage.profiled) || (filter === "negative" && stage.verdict === "negative") || (filter === "competitive" && ["best", "best-classic", "conditional"].includes(stage.verdict)));
    tbody.innerHTML = visible.map(stage => {
      const record = recordFor(stage);
      const correct = Boolean(record && record.valid);
      const measured = Boolean(record);
      const competitive = ["best", "best-classic", "conditional"].includes(stage.verdict);
      return `<tr data-verdict="${stage.verdict}"><td><strong>${stage.op}</strong><br><code>${stage.stage}</code></td><td>${stage.mechanism}<p class="cell-note">${stage.note}</p></td><td>${formatResult(record)}</td><td><div class="status-stack">${badge("源码", true)}${badge("正确", correct)}${badge("实测", measured)}${badge("NCU", Boolean(stage.profiled))}${badge("有竞争力", competitive)}</div></td><td><span class="verdict ${stage.verdict}">${stage.verdict}</span></td></tr>`;
    }).join("");
    document.querySelector("#visible-count").textContent = `${visible.length} / ${stages.length} 个现代阶段`;
  }

  document.querySelectorAll("[data-modern-filter]").forEach(button => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-modern-filter]").forEach(item => item.classList.toggle("is-active", item === button));
      renderRows(button.dataset.modernFilter);
    });
  });
  renderRows("all");

  const roadmap = document.querySelector("#roadmap-body");
  if (roadmap) roadmap.innerHTML = remaining.map(([op, item]) => `<tr><td><strong>${op}</strong></td><td>${item}</td><td><span class="status-badge is-off">○ capability roadmap</span></td></tr>`).join("");

  function topkChart() {
    const body = document.querySelector("#topk-shape-body");
    if (!body) return;
    const rows = [...new Set(extended.filter(r => r.op === "topk" && r.shape && r.shape.cols === 1024).map(r => r.shape.rows))].sort((a, b) => a - b);
    body.innerHTML = rows.map(count => {
      const get = stage => extended.find(r => r.op === "topk" && r.stage === stage && r.shape && r.shape.rows === count);
      const serial = get("00_serial_insertion");
      const kway = get("10_warp_kway_merge");
      const dispatch = get("11_shape_dispatch");
      if (!serial || !kway || !dispatch) return "";
      const winner = Math.min(serial.median_ms, kway.median_ms) === serial.median_ms ? "serial" : "k-way";
      return `<tr><td>${count}</td><td>${serial.median_ms.toFixed(4)}</td><td>${kway.median_ms.toFixed(4)}</td><td>${dispatch.median_ms.toFixed(4)}</td><td><strong>${winner}</strong></td></tr>`;
    }).join("");
  }
  topkChart();

  const blackwell = extended.find(r => r.op === "gemm" && r.stage === "20_cutlass_sm100_tma_umma_2sm" && r.shape && r.shape.m === 4096);
  const gemmSummary = document.querySelector("#blackwell-summary");
  if (gemmSummary && blackwell) {
    const fp16Roof = ((window.KERNEL_LAB_DATA || {}).calibration || {}).fp16_compute_tflops;
    const efficiency = fp16Roof ? blackwell.useful_tflops / fp16Roof * 100 : null;
    gemmSummary.innerHTML = `<strong>${blackwell.useful_tflops.toFixed(1)} TFLOP/s</strong><span>4096³ · ${blackwell.median_ms.toFixed(4)} ms</span><span>${efficiency ? `${efficiency.toFixed(1)}% calibrated FP16 roof` : "独立 FP16 roof boundary"}</span><span>NCU Tensor pipe 77.2%</span>`;
  }
})();
