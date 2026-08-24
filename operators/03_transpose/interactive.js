(function () {
  "use strict";

  const STORAGE_KEY = "cuda-kernel-lab.transpose.v1";
  const PHASES = ["observe", "predict", "patch", "evidence", "explain"];
  const PHASE_LABELS = {
    observe: "OBSERVE",
    predict: "PREDICT",
    patch: "PATCH",
    evidence: "EVIDENCE",
    explain: "EXPLAIN"
  };

  const sharedTileLang = `# 仓库当前提供最终的 padded TileLang 实现
@tilelang.jit
def transpose(A, block=32):
    M, N = T.const("M, N")
    A: T.Tensor([M, N], T.float32)
    B = T.empty([N, M], T.float32)
    with T.Kernel(T.ceildiv(N, block), T.ceildiv(M, block),
                  threads=256) as (bx, by):
        tile = T.alloc_shared([block, block + 1], T.float32)
        for i, j in T.Parallel(block, block):
            tile[i, j] = A[by * block + i, bx * block + j]
        T.sync_threads()
        for i, j in T.Parallel(block, block):
            B[bx * block + j, by * block + i] = tile[i, j]
    return B`;

  const swizzledTileLang = `# 同一逻辑 tile，物理列使用 XOR bijection
# TileLang 0.1.13 的 race checker 会对该符号下标保守告警；
# 本仓库保留告警，并用 PyTorch 结果验证实际输出。
@tilelang.jit
def transpose_swizzle(A, block=32):
    M, N = T.const("M, N")
    A: T.Tensor([M, N], T.float32)
    B = T.empty([N, M], T.float32)
    with T.Kernel(T.ceildiv(N, block), T.ceildiv(M, block),
                  threads=256) as (bx, by):
        tile = T.alloc_shared([block, block], T.float32)
        for i, j in T.Parallel(block, block):
            tile[i, j ^ i] = A[by * block + i, bx * block + j]
        T.sync_threads()
        for i, j in T.Parallel(block, block):
            B[bx * block + j, by * block + i] = tile[i, j ^ i]
    return B`;

  const pytorchReference = `# 语义与正确性参考；计时版本会物化输出
x = torch.randn(8192, 8192, device="cuda")
expected = x.T.contiguous()

# CUDA / TileLang 结果都与 expected 对照
torch.testing.assert_close(actual, expected)`;

  const STAGES = [
    {
      id: 0,
      slug: "00_naive_strided_store",
      rail: "Baseline",
      railDetail: "定位跨行写",
      title: {
        observe: "先判断：慢在哪里？",
        predict: "在看到数字前，锁定你的假设",
        evidence: "用独立 ceiling 判断离上限有多远",
        explain: "把地址映射与性能差距连起来"
      },
      summary: {
        observe: "同一个 warp 连续读取输入，却把结果写到相隔 8192 个 float 的地址。先从访问模式建立假设。",
        predict: "选择一个主要瓶颈。之后的实测证据要么支持它，要么迫使我们修改模型。",
        evidence: "转置没有合理 FLOP 计数，因此用 ideal payload throughput 对照独立 HBM copy roof。",
        explain: "当前没有 naive 阶段的 NCU 报告，所以机制结论必须保留为模型推断，而不是 profiler 事实。"
      },
      phases: ["observe", "predict", "evidence", "explain"],
      code: {
        cuda: `__global__ void kernel(const float* in, float* out,
                       int rows, int cols) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < cols && y < rows)
    out[(size_t)x * rows + y] = in[(size_t)y * cols + x];
}`,
        tilelang: sharedTileLang,
        pytorch: pytorchReference
      },
      prediction: {
        prompt: "哪个假设最值得优先验证？",
        correct: "strided",
        choices: [
          ["compute", "计算吞吐不足", "转置索引包含乘法，ALU 会先达到上限。"],
          ["strided", "跨行写使 transaction 利用率低", "读取连续，但相邻线程的输出地址相隔一整行。"],
          ["saturated", "HBM 已经饱和", "只要算子属于 memory 区域，当前实现就必然接近 copy roof。"]
        ]
      },
      chain: ["stride", "transactions", "payload", "latency"],
      chainLabels: {
        stride: "相邻线程跨行写",
        transactions: "global store 难以合并",
        payload: "transaction 有效载荷低",
        latency: "event payload BW 仅为 copy roof 的 18.2%"
      },
      chainScramble: ["payload", "stride", "latency", "transactions"]
    },
    {
      id: 1,
      slug: "01_shared_32x32",
      rail: "Shared tile",
      railDetail: "重排访存",
      title: {
        observe: "用片上 tile 改写 transaction 形态",
        predict: "shared memory 会改变哪一层流量？",
        patch: "补全一次协作重排",
        evidence: "合并写改善了，但新瓶颈出现",
        explain: "从代码修改推导出剩余瓶颈"
      },
      summary: {
        observe: "先合并读入 shared memory，再交换 block 坐标并从 tile 的转置方向读取，使全局写也连续。",
        predict: "区分 compulsory HBM payload、实际 transaction 和片上 shared-memory traffic。",
        patch: "只修改高亮区域。这里做结构匹配，不会把任意代码伪装成已经在 GPU 上编译。",
        evidence: "CUDA event 显示 kernel 更快；当前阶段的 NCU 报告又暴露了大量 shared-load bank conflicts。",
        explain: "shared tile 解决了全局地址问题，但 tile[tx][ty] 的列访问为下一阶段留下了片上串行化。"
      },
      phases: ["observe", "predict", "patch", "evidence", "explain"],
      code: {
        cuda: `__global__ void kernel(const float* in, float* out,
                       int rows, int cols) {
  __shared__ float tile[32][32];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;

  for (int j = 0; j < 32; j += 8)
    tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];
  __syncthreads();

  x = blockIdx.y * 32 + threadIdx.x;
  y = blockIdx.x * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8)
    out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}`,
        tilelang: sharedTileLang,
        pytorch: pytorchReference
      },
      prediction: {
        prompt: "加入 shared tile 后，哪个变化最准确？",
        correct: "coalesced",
        choices: [
          ["half", "ideal HBM bytes 减半", "数据被复用，因此 compulsory read/write payload 只剩一半。"],
          ["coalesced", "全局写变得连续，但 ideal HBM bytes 不变", "tile 改变 transaction 形态，不改变每个元素必须读写一次的下界。"],
          ["allfixed", "memory stall 会被完全消除", "只要读写都合并，shared memory 就不会再产生等待。"]
        ]
      },
      patchDefault: `__shared__ float tile[32][32];

tile[threadIdx.y + j][threadIdx.x] =
    in[(size_t)(y + j) * cols + x];

/* TODO 1: 等待整个 tile 装载完成 */

out[(size_t)(y + j) * rows + x] =
    tile[threadIdx.y + j][threadIdx.x]; /* TODO 2: 转置读取 */`,
      hints: [
        "所有线程都写完 shared tile 后，才能安全地从转置方向读取。",
        "第一处 TODO 需要一个 block 级 barrier：__syncthreads();",
        "第二处把 shared 下标交换为 tile[threadIdx.x][threadIdx.y + j]。"
      ],
      chain: ["load", "swap", "faster", "conflict"],
      chainLabels: {
        load: "协作合并读取到 shared tile",
        swap: "交换 block 坐标后合并写回 HBM",
        faster: "event payload BW 提升到 1.98 TB/s",
        conflict: "shared 列访问暴露 32-way bank conflict"
      },
      chainScramble: ["conflict", "load", "faster", "swap"]
    },
    {
      id: 2,
      slug: "02_shared_32x33",
      rail: "Padding",
      railDetail: "消除 bank conflict",
      title: {
        observe: "同一份 tile，为什么 stride 32 会冲突？",
        predict: "先用 bank 映射公式作出预测",
        patch: "只改一个数字",
        evidence: "+1 padding 让 warp 再次可发射",
        explain: "完成吞吐与机制证据链"
      },
      summary: {
        observe: "固定 ty 时，warp 沿 tile[tx][ty] 读取一列。选择 stride 32 或 33，观察 32 个线程如何映射到 32 个 bank。",
        predict: "padding 不减少 compulsory HBM payload；它改变的是 shared-memory 地址到 bank 的映射。",
        patch: "把 shared row stride 改成与 32 互素的值。V1 只匹配已经预录的 32×33 实现。",
        evidence: "阶段 01 与 02 都有同策略的 NCU 报告，可以把吞吐变化与 mechanism counter 直接联系起来。",
        explain: "这里不仅看到更快，还看到 bank conflict、eligible warps 和 issued-instruction 周期一致改善。"
      },
      phases: ["observe", "predict", "patch", "evidence", "explain"],
      code: {
        cuda: `__global__ void kernel(const float* in, float* out,
                       int rows, int cols) {
  __shared__ float tile[32][33];
  // cooperative load is unchanged
  tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];
  __syncthreads();
  // column read now advances one bank per thread
  out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}`,
        tilelang: sharedTileLang,
        pytorch: pytorchReference
      },
      prediction: {
        prompt: "把 shared stride 从 32 改为 33，最直接的机制变化是什么？",
        correct: "banks",
        choices: [
          ["global", "global-memory payload 下降", "padding 会让每个输出元素少一次 HBM 访问。"],
          ["banks", "同一 warp 的列读取分散到不同 bank", "bank = (tx × stride + ty) mod 32。"],
          ["slower", "shared footprint 增加，所以一定更慢", "任何额外 shared-memory 字节都会主导延迟。"]
        ]
      },
      patchDefault: `// 只修改第二维；其余 kernel 保持不变
__shared__ float tile[32][/* TODO */];`,
      hints: [
        "固定 ty 时：bank = (tx × stride + ty) mod 32。",
        "需要让 tx=0…31 映射到 32 个不同的余数。",
        "将第二维从 32 改为 33。"
      ],
      chain: ["padding", "banks", "conflicts", "eligible", "latency"],
      chainLabels: {
        padding: "[32][33] 改变 shared row stride",
        banks: "相邻线程映射到不同 bank",
        conflicts: "shared-load bank conflicts 约下降 259×",
        eligible: "eligible warps / scheduler 从 0.52 升到 3.93",
        latency: "event latency 从 0.2706 ms 降到 0.1107 ms"
      },
      chainScramble: ["eligible", "padding", "latency", "banks", "conflicts"]
    },
    {
      id: 3,
      slug: "03_xor_swizzle_32x32",
      rail: "XOR swizzle",
      railDetail: "保留 32×32 footprint",
      title: {
        observe: "不用 padding，也能打散 bank 吗？",
        predict: "swizzle 与 padding 的代价并不相同",
        patch: "把逻辑坐标映射到物理 bank",
        evidence: "性能近似持平，但资源账本改变了",
        explain: "把 swizzle 写成可逆布局变换"
      },
      summary: {
        observe: "XOR swizzle 不增加 shared pitch，而是把逻辑 (row,col) 映射为物理 (row,col XOR row)。读写两侧必须使用同一可逆映射。",
        predict: "它与 +1 padding 都能让列访问覆盖 32 个 bank；区别在 shared footprint、地址指令和与后续 tensor layout 的组合方式。",
        patch: "补齐 XOR 映射及其逆向读取。本实验仍只匹配仓库中已经编译、实测的结构。",
        evidence: "B300 event timing 与 padding 近似持平；fresh NCU 与独立 bank-counter capture 用同一 launch shape 验证资源和冲突行为。",
        explain: "swizzle 的核心不是“XOR 总会更快”，而是一个无额外 padding 的 bijection，可继续推广到更复杂的 shared-memory layout。"
      },
      phases: ["observe", "predict", "patch", "evidence", "explain"],
      code: {
        cuda: `__device__ int swizzle_col(int row, int col) {
  return col ^ row;
}

__global__ void kernel(const float* in, float* out,
                       int rows, int cols) {
  __shared__ float tile[32][32];
  // logical (r,c) -> physical (r,c^r)
  tile[ty + j][swizzle_col(ty + j, tx)] = in[(y + j) * cols + x];
  __syncthreads();
  // XOR is its own inverse
  out[(y + j) * rows + x] = tile[tx][swizzle_col(tx, ty + j)];
}`,
        tilelang: swizzledTileLang,
        pytorch: pytorchReference
      },
      prediction: {
        prompt: "与 32×33 padding 相比，XOR swizzle 最合理的先验是什么？",
        correct: "tradeoff",
        choices: [
          ["faster", "一定更快", "只要用了 swizzle，地址计算与流水线成本都可以忽略。"],
          ["tradeoff", "bank 映射同样无冲突，但 footprint 与地址指令不同", "是否更快必须由目标架构、shape 与实测决定。"],
          ["conflict", "仍是 32-way conflict", "32×32 的物理数组必然让列访问落在同一 bank。"]
        ]
      },
      patchDefault: `__device__ int swizzle_col(int row, int col) {
  return /* TODO 1: reversible XOR mapping */;
}

tile[logical_row][swizzle_col(logical_row, threadIdx.x)] = value;
out = tile[threadIdx.x][/* TODO 2: map logical_col */];`,
      hints: [
        "映射需要在 0…31 上一一对应，而且最好自身可逆。",
        "写入物理列使用 col ^ row。",
        "读取逻辑 (tx, logical_col) 时也使用 swizzle_col(tx, logical_col)。"
      ],
      chain: ["xor", "bijection", "banks", "footprint", "parity"],
      chainLabels: {
        xor: "physical_col = logical_col XOR row",
        bijection: "写入与读取使用同一可逆映射",
        banks: "固定逻辑列时 32 行覆盖 32 个 bank",
        footprint: "shared footprint 从 4224 B 回到 4096 B",
        parity: "B300 event latency 与 padding 基本持平"
      },
      chainScramble: ["parity", "banks", "xor", "footprint", "bijection"]
    },
    {
      id: 4,
      slug: "10_cp_async_padded",
      rail: "cp.async",
      railDetail: "异步搬运实验",
      title: {
        observe: "padding 解决 bank 后，搬运还能怎样推进？",
        predict: "异步指令不是自动加速器",
        patch: "把同步 load 改成 cp.async",
        evidence: "event 更快，NCU 给出调度边界",
        explain: "区分机制存在与机制收益"
      },
      summary: {
        observe: "保持 32×33 layout，只把 global→shared 的 4-byte copy 改成真实 cp.async，并显式 commit/wait。",
        predict: "cp.async 省去 register 中转并允许 copy pipeline；单 tile、短流水下收益可能很小，必须实测。",
        patch: "补齐 async copy 的 commit 与 wait，再用 block barrier 保证所有线程看到完整 tile。",
        evidence: "B300 event time 从 padding 的 0.1105 ms 降到 0.1061 ms；NCU 说明 occupancy 高，但仍是 latency-sensitive。",
        explain: "这个阶段可确认 cp.async 被执行且有小幅收益，但不能外推 TMA 或多 stage pipeline 的收益。"
      },
      phases: ["observe", "predict", "patch", "evidence", "explain"],
      code: {
        cuda: `__global__ void kernel(const float* in, float* out,
                       int rows, int cols) {
  __shared__ float tile[32][33];
  // each thread issues 4-byte global -> shared async copies
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::
               "r"(shared_addr), "l"(global_ptr));
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  // padded transposed read and coalesced global store
  out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}`,
        tilelang: sharedTileLang,
        pytorch: pytorchReference
      },
      prediction: {
        prompt: "在已经使用 32×33 tile 的基础上，cp.async 最合理的先验是什么？",
        correct: "measure",
        choices: [
          ["huge", "一定获得数量级提升", "异步 copy 会自动把 HBM latency 完全隐藏。"],
          ["measure", "可能小幅改善，也可能被 commit/wait 抵消", "当前只有单 tile pipeline，收益取决于指令与调度。"],
          ["bytes", "ideal HBM bytes 减半", "异步 copy 会让每个元素不再需要读写各一次。"]
        ]
      },
      patchDefault: `asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::
             "r"(shared_addr), "l"(global_ptr));

/* TODO 1: commit this async-copy group */
/* TODO 2: wait until all pending groups complete */
__syncthreads();`,
      hints: [
        "cp.async 需要先提交当前 group，再等待需要的数据。",
        "第一处使用 asm volatile(\"cp.async.commit_group;\");。",
        "第二处使用 asm volatile(\"cp.async.wait_group 0;\");。"
      ],
      chain: ["async", "wait", "samebytes", "scheduler", "speed"],
      chainLabels: {
        async: "global→shared 使用 cp.async，省去 register 中转",
        wait: "commit/wait 与 block barrier 建立可见性",
        samebytes: "ideal HBM payload 仍为 8MN bytes",
        scheduler: "NCU: 87.5% achieved occupancy、1.68 eligible warps/scheduler",
        speed: "event latency 0.1105 → 0.1061 ms"
      },
      chainScramble: ["speed", "samebytes", "async", "scheduler", "wait"]
    }
  ];

  const FALLBACK_MEASUREMENTS = [
    { median: 0.435952, p10: 0.434518, p90: 0.437606, payload: 1231.491 },
    { median: 0.270592, p10: 0.269920, p90: 0.271619, payload: 1984.061,
      ncuDuration: 482.85, dram: 1.12, conflicts: 66024182, eligible: 0.52, warpCycles: 68.10 },
    { median: 0.110688, p10: 0.109786, p90: 0.111507, payload: 4850.308,
      ncuDuration: 138.59, dram: 3.89, conflicts: 254708, eligible: 3.93, warpCycles: 17.55,
      actualDramBytes: 537088256 },
    { median: 0.110176, p10: 0.109280, p90: 0.111072, payload: 4872.848,
      ncuDuration: 148.768, dram: 3.6237, conflicts: 164173, storeConflicts: 108037,
      eligible: 4.673, warpCycles: 16.662, actualDramBytes: 539086848 },
    { median: 0.106144, p10: 0.105728, p90: 0.106816, payload: 5057.949,
      ncuDuration: 122.944, computeMemoryPct: 57.894, smPct: 51.363,
      eligible: 1.682, occupancy: 87.512, issueActive: 0.537 }
  ];
  const recordedResults = window.KERNEL_LAB_DATA || { records: [] };
  const transposeRecords = (recordedResults.records || []).filter(record => record.op === "transpose");
  const MEASUREMENTS = FALLBACK_MEASUREMENTS.map((fallback, index) => {
    const record = transposeRecords.find(item => item.stage === STAGES[index].slug);
    if (!record) return fallback;
    return Object.assign({}, fallback, {
      median: record.median_ms,
      p10: record.p10_ms,
      p90: record.p90_ms,
      payload: record.ideal_payload_gbps
    });
  });
  const COPY_ROOF_GBPS = recordedResults.calibration ? recordedResults.calibration.hbm_gbps : 6778.673;
  const IDEAL_BYTES = 536870912;

  function defaultStageProgress(index) {
    return {
      prediction: null,
      predictionLocked: false,
      patch: STAGES[index].patchDefault || "",
      patchPassed: false,
      hintLevel: 0,
      evidenceSeen: false,
      chain: [],
      complete: false
    };
  }

  function loadState() {
    const fresh = {
      stage: 0,
      phase: "observe",
      language: "cuda",
      bankStride: 32,
      progress: STAGES.map((_, index) => defaultStageProgress(index))
    };
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
      if (!saved || !Array.isArray(saved.progress)) return fresh;
      fresh.stage = Number.isInteger(saved.stage) && saved.stage >= 0 && saved.stage < STAGES.length ? saved.stage : 0;
      fresh.phase = PHASES.includes(saved.phase) ? saved.phase : "observe";
      fresh.language = ["cuda", "tilelang", "pytorch"].includes(saved.language) ? saved.language : "cuda";
      fresh.bankStride = saved.bankStride === 33 ? 33 : 32;
      fresh.progress = fresh.progress.map((item, index) => Object.assign(item, saved.progress[index] || {}));
      return fresh;
    } catch (error) {
      return fresh;
    }
  }

  let state = loadState();
  const surface = document.querySelector("#primary-surface");
  const notebook = document.querySelector("#notebook-content");
  const nextButton = document.querySelector("#next-action");
  const prevButton = document.querySelector("#prev-action");
  const feedback = document.querySelector("#action-feedback");

  function saveState() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (error) { /* local progress is optional */ }
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>]/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[char]);
  }

  function currentStage() { return STAGES[state.stage]; }
  function currentProgress() { return state.progress[state.stage]; }

  function nextPhase(stage, phase) {
    const index = stage.phases.indexOf(phase);
    return stage.phases[Math.min(index + 1, stage.phases.length - 1)];
  }

  function previousPhase(stage, phase) {
    const index = stage.phases.indexOf(phase);
    return stage.phases[Math.max(index - 1, 0)];
  }

  function canAccess(phase) {
    const stage = currentStage();
    const progress = currentProgress();
    if (!stage.phases.includes(phase)) return false;
    if (phase === "observe" || phase === "predict") return true;
    if (phase === "patch") return progress.predictionLocked;
    if (phase === "evidence") return progress.predictionLocked && (!stage.patchDefault || progress.patchPassed);
    if (phase === "explain") return progress.evidenceSeen;
    return false;
  }

  function languageTabs() {
    return `<div class="language-tabs" role="tablist" aria-label="实现语言">
      ${["cuda", "tilelang", "pytorch"].map(language => `<button class="language-tab ${state.language === language ? "is-active" : ""}" type="button" data-language="${language}" aria-selected="${state.language === language}">${language === "cuda" ? "CUDA" : language === "tilelang" ? "TileLang" : "PyTorch"}</button>`).join("")}
    </div>`;
  }

  function markedCode(stage) {
    let value = escapeHtml(stage.code[state.language]);
    if (state.language !== "cuda") return value;
    if (stage.id === 0) {
      value = value.replace(
        "out[(size_t)x * rows + y] = in[(size_t)y * cols + x];",
        '<span class="code-line-hot">out[(size_t)x * rows + y] = in[(size_t)y * cols + x];</span>'
      );
    } else if (stage.id === 1) {
      value = value.replace("__shared__ float tile[32][32];", '<span class="code-line-hot">__shared__ float tile[32][32];</span>');
      value = value.replace("out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];", '<span class="code-line-hot">out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];</span>');
    } else if (stage.id === 2) {
      value = value.replace("__shared__ float tile[32][33];", '<span class="code-line-hot">__shared__ float tile[32][33];</span>');
    } else if (stage.id === 3) {
      value = value.replace("return col ^ row;", '<span class="code-line-hot">return col ^ row;</span>');
      value = value.replace("__shared__ float tile[32][32];", '<span class="code-line-hot">__shared__ float tile[32][32];</span>');
    } else {
      value = value.replace('asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::', '<span class="code-line-hot">asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::</span>');
      value = value.replace('asm volatile("cp.async.wait_group 0;");', '<span class="code-line-hot">asm volatile("cp.async.wait_group 0;");</span>');
    }
    return value;
  }

  function renderMemoryStory(stageId) {
    if (stageId === 0) {
      return `<div class="memory-story" aria-label="一个 warp 的输入读取和输出写入地址示意">
        <div class="memory-lane"><h4>GLOBAL READ · 连续</h4><div class="cell-row">${Array.from({length: 8}, (_, i) => `<span class="memory-cell">${i}</span>`).join("")}</div><div class="transaction-note">线程 0–7 访问相邻 FP32</div></div>
        <div class="lane-arrow" aria-hidden="true">→</div>
        <div class="memory-lane"><h4>GLOBAL WRITE · stride = rows</h4><div class="cell-row">${Array.from({length: 8}, (_, i) => `<span class="memory-cell strided">${i}M</span>`).join("")}</div><div class="transaction-note">相邻线程相隔 8192 个 float</div></div>
      </div>`;
    }
    return `<div class="pebble-flow" aria-label="shared tile 数据移动路径">
      <div class="memory-tier blue-tier"><span>BLUE · HBM</span><strong>coalesced read</strong><small>ideal: 4MN bytes</small></div>
      <div class="flow-arrow" aria-hidden="true">↓</div>
      <div class="memory-tier red-tier"><span>RED · SHARED</span><strong>32 × ${stageId === 2 || stageId === 4 ? "33" : "32"} tile</strong><small>${stageId === 4 ? "cp.async staging" : "on-chip rearrangement"}</small></div>
      <div class="flow-arrow" aria-hidden="true">↓</div>
      <div class="memory-tier blue-tier"><span>BLUE · HBM</span><strong>coalesced write</strong><small>ideal: 4MN bytes</small></div>
    </div><p class="model-caption"><span class="evidence-label model">Red–Blue 模型</span> compulsory HBM 下界仍是 8MN bytes；tile 改善 transaction 利用率，并没有让元素少读或少写一次。</p>`;
  }

  function renderBankMap(stride) {
    const banks = Array.from({ length: 32 }, () => []);
    for (let thread = 0; thread < 32; thread += 1) banks[(thread * stride) % 32].push(thread);
    const activeBanks = banks.filter(group => group.length).length;
    return `<div class="bank-toolbar"><div><span class="evidence-label model">地址模型</span><strong>shared row stride = ${stride}</strong></div><div class="segmented-control"><button type="button" data-bank-stride="32" aria-pressed="${stride === 32}" class="${stride === 32 ? "is-active" : ""}">32</button><button type="button" data-bank-stride="33" aria-pressed="${stride === 33}" class="${stride === 33 ? "is-active" : ""}">33</button></div></div>
      <div class="bank-grid" aria-label="stride ${stride} 时 32 个线程到 shared-memory bank 的映射">${banks.map((threads, bank) => `<div class="bank-cell ${threads.length > 1 ? "has-conflict" : threads.length ? "has-thread" : ""}"><span>B${bank}</span><strong>${threads.length > 4 ? `T0…31` : threads.map(t => `T${t}`).join(" ") || "—"}</strong></div>`).join("")}</div>
      <div class="bank-result"><strong>${activeBanks} / 32 banks active</strong><span>${stride === 32 ? "模型预测：32-way conflict" : "模型预测：每线程一个 bank"}</span></div>`;
  }

  function bankCells(mapping) {
    const banks = Array.from({ length: 32 }, () => []);
    for (let row = 0; row < 32; row += 1) banks[mapping(row)].push(row);
    return `<div class="bank-grid">${banks.map((rows, bank) => `<div class="bank-cell ${rows.length > 1 ? "has-conflict" : "has-thread"}"><span>B${bank}</span><strong>${rows.length > 4 ? "R0…31" : rows.map(row => `R${row}`).join(" ") || "—"}</strong></div>`).join("")}</div>`;
  }

  function renderSwizzleCompare() {
    const logicalCol = 0;
    return `<div class="swizzle-compare">
      <section><span class="evidence-label model">Padding layout</span><h4>bank = (row × 33 + col) mod 32</h4>${bankCells(row => (row * 33 + logicalCol) % 32)}<div class="bank-result"><strong>32 / 32 banks</strong><span>4224 B shared tile</span></div></section>
      <section><span class="evidence-label model">XOR layout</span><h4>bank = (col XOR row) mod 32</h4>${bankCells(row => (logicalCol ^ row) % 32)}<div class="bank-result"><strong>32 / 32 banks</strong><span>4096 B shared tile</span></div></section>
    </div><p class="model-caption">固定 logical_col=0。两种映射都是 0…31 的 permutation；这只预测 bank 行为，不预测最终时延。</p>`;
  }

  function renderObserve() {
    const stage = currentStage();
    if (stage.id === 2) {
      surface.innerHTML = `<div class="surface-title"><div><h3>探索 bank 映射</h3><p>固定 ty=0，查看 bank = (tx × stride + ty) mod 32。</p></div>${languageTabs()}</div>${renderBankMap(state.bankStride)}<details class="code-disclosure"><summary>查看当前实现</summary><pre class="code-view compact"><code>${markedCode(stage)}</code></pre></details>`;
    } else if (stage.id === 3) {
      surface.innerHTML = `<div class="surface-title"><div><h3>比较两个 bijection</h3><p>固定逻辑列，观察 padding 与 XOR 如何把 32 行映射到 bank。</p></div>${languageTabs()}</div>${renderSwizzleCompare()}<details class="code-disclosure"><summary>查看当前实现</summary><pre class="code-view compact"><code>${markedCode(stage)}</code></pre></details>`;
    } else {
      surface.innerHTML = `<div class="surface-title"><div><h3>${stage.id === 0 ? "观察地址映射" : "观察数据驻留路径"}</h3><p>PyTorch 定义语义，CUDA 承担性能推理，TileLang 展示同一策略的高层表达。</p></div>${languageTabs()}</div><pre class="code-view"><code>${markedCode(stage)}</code></pre>${renderMemoryStory(stage.id)}`;
    }

    if (stage.id === 0) {
      notebook.innerHTML = `<p>转置没有合理 FLOP 计数。这里先问：</p><ul><li>一个 warp 的地址能否合并成少量 transaction？</li><li>理论必须搬运的 payload 是否发生变化？</li></ul><div class="notebook-formula">B_ideal = read + write<br>= 2 × 4 × M × N<br>= 536,870,912 bytes</div><p><span class="evidence-label model">模型</span> 比较 byte throughput，不把 AI=0 的点硬塞进 FLOP Roofline。</p>`;
    } else if (stage.id === 1) {
      notebook.innerHTML = `<p>Red–Blue Pebble Game 在这里帮助区分：</p><ul><li>蓝色 HBM 数据必须读写各一次。</li><li>红色 shared tile 用额外片上流量换取合并访问。</li><li>优化目标是 transaction 质量，而不是虚构更少的 compulsory bytes。</li></ul><div class="notebook-formula">I/O lower bound = 8MN bytes<br>shared traffic ≠ HBM traffic</div>`;
    } else if (stage.id === 2) {
      notebook.innerHTML = `<p>对 tile[tx][ty] 的列读取，固定 ty：</p><div class="notebook-formula">bank(tx) = (tx × stride + ty) mod 32</div><ul><li>stride 32：所有线程同余。</li><li>stride 33：相当于 tx mod 32。</li></ul><p><span class="evidence-label model">模型</span> 这只是地址预测，稍后仍需 NCU counter 验证。</p>`;
    } else if (stage.id === 3) {
      notebook.innerHTML = `<p>把逻辑坐标与 shared 物理地址分开：</p><div class="notebook-formula">physical_col = logical_col XOR row<br>logical_col = physical_col XOR row</div><ul><li>XOR 是自身的逆。</li><li>固定 logical_col 时，row=0…31 映射为 32 个不同 bank。</li><li>数组仍是 32×32。</li></ul>`;
    } else {
      notebook.innerHTML = `<p>异步 copy 的正确性契约：</p><div class="notebook-formula">issue cp.async<br>→ commit_group<br>→ wait_group 0<br>→ __syncthreads()</div><ul><li>copy 不经通用 register。</li><li>ideal HBM bytes 不变。</li><li>单 stage 是否值得，必须由 event timing 与 scheduler counter 判断。</li></ul>`;
    }
  }

  function renderPredict() {
    const stage = currentStage();
    const progress = currentProgress();
    surface.innerHTML = `<div class="prompt-box"><span class="evidence-label model">先预测</span><h3>${stage.prediction.prompt}</h3><p>${progress.predictionLocked ? "预测已锁定；现在可以进入下一步，或继续复查模型。" : "提交前不会显示实测结果。"}</p></div><div class="choice-list">${stage.prediction.choices.map(([id, title, detail], index) => `<button class="choice-button ${progress.prediction === id ? "is-selected" : ""}" type="button" data-choice="${id}" aria-pressed="${progress.prediction === id}" ${progress.predictionLocked ? "disabled" : ""}><span>${index + 1}</span><div><strong>${title}</strong><small>${detail}</small></div></button>`).join("")}</div>`;
    const note = stage.id === 0
      ? "“memory-side”只说明相关 ceiling，不代表 HBM 已饱和。"
      : stage.id === 1
        ? "区分 unique payload、actual HBM traffic 和 shared traffic；三者不能相加或互换。"
        : "预测应该同时覆盖吞吐变化与 mechanism counter 变化。";
    notebook.innerHTML = `<p>${note}</p><div class="notebook-formula">effective payload BW<br>= ideal payload / event time</div><p>一个好假设应当能预测至少一个吞吐指标和一个机制指标。</p>`;
  }

  function patchChecks(stage, value) {
    const sourceOnly = value.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    const compact = sourceOnly.replace(/\s+/g, "");
    if (stage.id === 1) {
      return [
        ["存在 block 级同步", /__syncthreads\(\);/.test(compact)],
        ["从 shared tile 的转置方向读取", /tile\[threadIdx\.x\]\[threadIdx\.y\+j\]/.test(compact)]
      ];
    }
    if (stage.id === 2) {
      return [
        ["shared tile 第一维保持 32", /tile\[32\]\[33\]/.test(compact)],
        ["第二维 padding 为 33", /__shared__floattile\[32\]\[33\];/.test(compact)]
      ];
    }
    if (stage.id === 4) {
      return [
        ["提交 async-copy group", /cp\.async\.commit_group;/.test(sourceOnly)],
        ["等待 pending group 完成", /cp\.async\.wait_group\s+0;/.test(sourceOnly)],
        ["shared 可见性由 block barrier 收口", /__syncthreads\(\);/.test(compact)]
      ];
    }
    return [
      ["XOR 映射使用 col ^ row", /returncol\^row;/.test(compact)],
      ["读取侧复用同一映射", /tile\[threadIdx\.x\]\[swizzle_col\(threadIdx\.x,logical_col\)\]/.test(compact)]
    ];
  }

  function checksMarkup(stage, value) {
    return patchChecks(stage, value).map(([label, passed]) => `<li class="${passed ? "check-pass" : ""}"><span>${passed ? "✓" : "○"}</span>${label}</li>`).join("");
  }

  function renderPatch() {
    const stage = currentStage();
    const progress = currentProgress();
    const hint = progress.hintLevel ? stage.hints[progress.hintLevel - 1] : "先尝试根据模型完成局部修改。";
    surface.innerHTML = `<div class="surface-title"><div><h3>局部 CUDA 修改</h3><p>只检查当前优化契约；通过后映射到仓库中的预录实现。</p></div><span class="evidence-label model">静态匹配</span></div><label class="editor-label" for="patch-editor">可编辑区域</label><textarea id="patch-editor" class="patch-editor" spellcheck="false" aria-describedby="patch-disclaimer">${escapeHtml(progress.patch)}</textarea><div class="editor-meta"><span id="patch-disclaimer">不会执行任意代码，也不会生成估算性能。</span><button class="quiet-button hint-button" type="button" data-hint>${progress.hintLevel >= stage.hints.length ? "已显示最终提示" : "给我一条提示"}</button></div><div class="hint-line">${escapeHtml(hint)}</div>`;
    notebook.innerHTML = `<p>通过条件：</p><ul class="check-list" id="patch-checks">${checksMarkup(stage, progress.patch)}</ul><div class="notebook-formula">匹配成功 → recorded variant<br>匹配失败 → 仅静态反馈</div><p>${progress.patchPassed ? '<span class="evidence-label observed">已匹配预录实现</span>' : '<span class="evidence-label model">尚未匹配</span>'}</p>`;
  }

  function renderByteRoof(uptoStage) {
    return `<div class="byte-roof"><div class="roof-heading"><div><span class="evidence-label derived">派生</span><strong>Ideal payload throughput</strong></div><span>copy roof = ${(COPY_ROOF_GBPS / 1000).toFixed(3)} TB/s</span></div><div class="roof-bars">${MEASUREMENTS.slice(0, uptoStage + 1).map((measurement, index) => {
      const efficiency = measurement.payload / COPY_ROOF_GBPS * 100;
      return `<div class="roof-row"><span>0${index}</span><div class="roof-track"><div class="roof-fill" style="width:${efficiency.toFixed(2)}%"></div><i class="roof-limit" aria-hidden="true"></i></div><strong>${(measurement.payload / 1000).toFixed(2)} TB/s</strong><small>${efficiency.toFixed(1)}% roof</small></div>`;
    }).join("")}</div><p>分子是 536.9 MB ideal payload，分母是未加 profiler 的 CUDA-event median；不是 NCU actual DRAM throughput。</p></div>`;
  }

  function predictionResult(stage, progress) {
    const selected = stage.prediction.choices.find(choice => choice[0] === progress.prediction);
    const correct = progress.prediction === stage.prediction.correct;
    return `<div class="prediction-result ${correct ? "prediction-supported" : "prediction-revised"}"><span>${correct ? "预测得到支持" : "预测需要修正"}</span><strong>${selected ? selected[1] : "未作预测"}</strong><p>${correct ? "结果方向与模型一致；继续检查证据是否足以支持机制归因。" : "性能实验的价值之一就是推翻直觉。对照下面的吞吐和机制证据更新模型。"}</p></div>`;
  }

  function metric(value, label, provenance, delta) {
    return `<div class="metric-tile"><span class="evidence-label ${provenance === "实测" ? "observed" : "derived"}">${provenance}</span><strong>${value}</strong><small>${label}</small>${delta ? `<em>${delta}</em>` : ""}</div>`;
  }

  function renderEvidence() {
    const stage = currentStage();
    const progress = currentProgress();
    progress.evidenceSeen = true;
    saveState();
    const m = MEASUREMENTS[stage.id];
    let metrics = "";
    let profiler = "";
    if (stage.id === 0) {
      metrics = metric(`${m.median.toFixed(4)} ms`, "CUDA-event median", "实测") + metric(`${m.payload.toFixed(0)} GB/s`, "ideal payload / event time", "派生") + metric(`${(m.payload / COPY_ROOF_GBPS * 100).toFixed(1)}%`, "calibrated copy roof efficiency", "派生");
      profiler = `<div class="evidence-caveat"><span class="evidence-label model">证据缺口</span><p>本数据集没有 naive kernel 的 NCU report。跨行写解释来自地址映射模型，并由低吞吐支持，但还没有 global-store transaction counter 闭环，因此标记为 <strong>provisional</strong>。</p></div>`;
    } else if (stage.id === 1) {
      metrics = metric(`${m.median.toFixed(4)} ms`, "CUDA-event median", "实测", "vs 00: 1.61×") + metric(`${(m.payload / 1000).toFixed(2)} TB/s`, "ideal payload throughput", "派生", `${(m.payload / COPY_ROOF_GBPS * 100).toFixed(1)}% roof`) + metric("66.0 M", "shared-load bank conflicts", "实测") + metric(m.eligible.toFixed(2), "eligible warps / scheduler", "实测");
      profiler = `<div class="profiler-strip"><div><span>NCU duration</span><strong>${m.ncuDuration.toFixed(2)} μs</strong></div><div><span>NCU DRAM throughput</span><strong>${m.dram.toFixed(2)} TB/s</strong></div><div><span>warp cycles / issued inst.</span><strong>${m.warpCycles.toFixed(2)}</strong></div></div><div class="evidence-caveat"><span class="evidence-label observed">NCU · warm</span><p>NCU duration 只用于 profiler rate，不能替换 0.2706 ms 的未加 profiler event timing。大量 bank conflicts 给下一阶段提供了可检验的机制假设。</p></div>`;
    } else if (stage.id === 2) {
      const conflictDrop = MEASUREMENTS[1].conflicts / m.conflicts;
      const trafficAmplification = m.actualDramBytes / IDEAL_BYTES;
      metrics = metric(`${m.median.toFixed(4)} ms`, "CUDA-event median", "实测", "vs 01: 2.44×") + metric(`${(m.payload / 1000).toFixed(2)} TB/s`, "ideal payload throughput", "派生", `${(m.payload / COPY_ROOF_GBPS * 100).toFixed(1)}% roof`) + metric(`${conflictDrop.toFixed(0)}× ↓`, "shared-load bank conflicts", "实测") + metric(`${MEASUREMENTS[1].eligible.toFixed(2)} → ${m.eligible.toFixed(2)}`, "eligible warps / scheduler", "实测");
      profiler = `<div class="counter-compare"><div><span>shared32</span><strong>66,024,182</strong><small>bank conflicts</small></div><div class="compare-arrow">→</div><div><span>shared33</span><strong>254,708</strong><small>bank conflicts</small></div></div><div class="profiler-strip"><div><span>NCU duration</span><strong>${MEASUREMENTS[1].ncuDuration.toFixed(2)} → ${m.ncuDuration.toFixed(2)} μs</strong></div><div><span>NCU DRAM</span><strong>${MEASUREMENTS[1].dram.toFixed(2)} → ${m.dram.toFixed(2)} TB/s</strong></div><div><span>cycles / issued inst.</span><strong>${MEASUREMENTS[1].warpCycles.toFixed(2)} → ${m.warpCycles.toFixed(2)}</strong></div></div><div class="evidence-caveat"><span class="evidence-label observed">NCU · warm</span><p>actual DRAM bytes = ${(m.actualDramBytes / 1e6).toFixed(1)} MB，traffic amplification = ${trafficAmplification.toFixed(4)}×。它与 ideal payload 接近，但仍属于不同定义。</p></div>`;
    } else if (stage.id === 3) {
      const padded = MEASUREMENTS[2];
      const ratio = padded.median / m.median;
      metrics = metric(`${m.median.toFixed(4)} ms`, "CUDA-event median", "实测", `padding ratio: ${ratio.toFixed(3)}×`) + metric(`${(m.payload / 1000).toFixed(2)} TB/s`, "ideal payload throughput", "派生", `${(m.payload / COPY_ROOF_GBPS * 100).toFixed(1)}% roof`) + metric("4096 B", "static shared / CTA", "实测", "padding: 4224 B") + metric("164,173", "shared-load bank conflicts", "实测", "padding fresh: 252,931");
      profiler = `<div class="counter-compare"><div><span>32×33 padding</span><strong>${padded.median.toFixed(4)} ms</strong><small>252,931 load conflicts · 28 regs/thread</small></div><div class="compare-arrow">≈</div><div><span>32×32 XOR</span><strong>${m.median.toFixed(4)} ms</strong><small>164,173 load conflicts · 26 regs/thread</small></div></div><div class="profiler-strip"><div><span>NCU duration</span><strong>137.50 → ${m.ncuDuration.toFixed(2)} μs</strong></div><div><span>eligible warps / scheduler</span><strong>3.98 → ${m.eligible.toFixed(2)}</strong></div><div><span>cycles / issued inst.</span><strong>17.63 → ${m.warpCycles.toFixed(2)}</strong></div></div><div class="evidence-caveat"><span class="evidence-label observed">fresh NCU</span><p>冲突计数来自独立 1-pass targeted report；throughput/scheduler 来自 16-pass section report。两种布局都把 stage 01 的 66.0 M 冲突降到残余量级。NCU replay duration 不替换未剖析 event timing。</p></div>`;
    } else {
      const padded = MEASUREMENTS[2];
      const speedup = padded.median / m.median;
      metrics = metric(`${m.median.toFixed(4)} ms`, "CUDA-event median", "实测", `vs padding: ${speedup.toFixed(3)}×`) + metric(`${(m.payload / 1000).toFixed(2)} TB/s`, "ideal payload throughput", "派生", `${(m.payload / COPY_ROOF_GBPS * 100).toFixed(1)}% roof`) + metric(`${m.occupancy.toFixed(1)}%`, "achieved occupancy", "实测") + metric(m.eligible.toFixed(2), "eligible warps / scheduler", "实测");
      profiler = `<div class="counter-compare"><div><span>32×33 synchronous</span><strong>${padded.median.toFixed(4)} ms</strong><small>same layout · register-mediated load</small></div><div class="compare-arrow">→</div><div><span>32×33 cp.async</span><strong>${m.median.toFixed(4)} ms</strong><small>commit/wait · 24 regs/thread</small></div></div><div class="profiler-strip"><div><span>NCU duration</span><strong>${m.ncuDuration.toFixed(2)} μs</strong></div><div><span>compute/memory SOL</span><strong>${m.computeMemoryPct.toFixed(1)}%</strong></div><div><span>issue active / cycle</span><strong>${m.issueActive.toFixed(3)}</strong></div></div><div class="evidence-caveat"><span class="evidence-label observed">NCU · warm</span><p>NCU 给出吞吐和 scheduler 证据；cp.async 机制由源码与 SASS 路径确认。122.94 μs 是 replay duration，不替换 0.1061 ms event timing。</p></div>`;
    }

    surface.innerHTML = `${predictionResult(stage, progress)}${renderByteRoof(stage.id)}<div class="metric-grid">${metrics}</div>${profiler}`;
    if (stage.id === 0) {
      notebook.innerHTML = `<p><span class="evidence-label observed">实测</span> median = 0.435952 ms，p10–p90 = 0.434518–0.437606 ms，100 iterations。</p><div class="notebook-formula">η_byte = 1.231 / 6.779<br>= 18.2%</div><p>远离 copy roof 说明存在巨大利用率空间，但仅凭 Roofline gap 不能唯一确定原因。</p>`;
    } else if (stage.id === 1) {
      notebook.innerHTML = `<p>吞吐证据与机制证据分别回答不同问题：</p><ul><li>event time：用户实际得到的加速。</li><li>NCU bank conflicts：当前 shared32 的片上串行化。</li><li>eligible warps：scheduler 能实际发射的 warp 很少。</li></ul><div class="notebook-formula">speedup₀→₁ = 0.435952 / 0.270592<br>= 1.61×</div>`;
    } else if (stage.id === 2) {
      notebook.innerHTML = `<p>证据链已经同时满足：</p><ul><li>吞吐：event latency ↓，payload BW ↑。</li><li>机制：bank conflicts ↓ 259×。</li><li>调度：eligible warps ↑，cycles / issued instruction ↓。</li></ul><div class="notebook-formula">speedup₀→₂ = 3.94×<br>η_byte = 71.55%</div><p>这比“padding 通常有用”更强：结果和机制 counter 同向变化。</p>`;
    } else if (stage.id === 3) {
      const delta = (m.median / MEASUREMENTS[2].median - 1) * 100;
      notebook.innerHTML = `<p>本阶段最重要的不是追求一个虚假的大加速，而是做资源与证据分层：</p><ul><li>两者 ideal bytes 相同。</li><li>XOR 少 128 B shared/CTA、少 2 registers/thread，但增加 XOR 地址变换。</li><li>event 差异为 ${delta.toFixed(2)}%，属于基本持平。</li><li>targeted NCU load-conflict count 又下降约 35%，eligible warps 略升。</li></ul><div class="notebook-formula">bank model: permutation<br>event result: parity<br>NCU: residual conflicts, no regression</div>`;
    } else {
      notebook.innerHTML = `<p>本阶段的证据边界：</p><ul><li>源码/SASS：异步 global→shared copy 确实存在。</li><li>event：相对 padding 小幅改善，而非数量级提升。</li><li>NCU：occupancy 高，但 eligible warps 只有 1.68，仍存在 latency headroom。</li><li>未实现多 tile overlap，所以不能把收益归因于深流水。</li></ul><div class="notebook-formula">same ideal bytes<br>+ changed copy path<br>+ measured small gain<br>≠ automatic TMA claim</div>`;
    }
  }

  function renderExplain() {
    const stage = currentStage();
    const progress = currentProgress();
    const remaining = stage.chainScramble.filter(id => !progress.chain.includes(id));
    const selectedMarkup = progress.chain.length
      ? progress.chain.map((id, index) => `<span class="chain-node"><b>${index + 1}</b>${stage.chainLabels[id]}</span>`).join('<span class="chain-arrow" aria-hidden="true">→</span>')
      : '<span class="chain-empty">按因果顺序选择下面的证据节点</span>';
    const completionTitle = stage.id === 0 ? "保持 provisional 边界" : stage.id === 1 ? "找到了下一个瓶颈" : stage.id === 2 ? "吞吐与机制证据闭环" : stage.id === 3 ? "比较了两种无冲突布局" : "验证了异步搬运的真实边界";
    const completionText = stage.id === 4 ? "你已经完成 Transpose 样例：从 global transaction、shared bank mapping，到 XOR layout 与 cp.async 的受控实验。" : "进入下一阶段，检验当前解释是否会暴露新的瓶颈。";
    const completion = progress.complete ? `<div class="completion-panel"><span>STAGE ${stage.id === 4 ? "10" : `0${stage.id}`} COMPLETE</span><strong>${completionTitle}</strong><p>${completionText}</p></div>` : "";
    surface.innerHTML = `<div class="surface-title"><div><h3>构建因果链</h3><p>不要从“技巧名称”直接跳到“更快”；补齐中间的硬件行为和观测证据。</p></div><button class="quiet-button" type="button" data-clear-chain>清空</button></div><div class="chain-selection" aria-live="polite">${selectedMarkup}</div><div class="chain-options">${remaining.map(id => `<button type="button" data-chain="${id}">${stage.chainLabels[id]}</button>`).join("")}</div>${completion}`;
    const caveat = stage.id === 0
      ? "naive 缺少 profiler counter，最后一段只能写成“地址模型 + Roofline gap 支持”，不能写成已由 NCU 证明。"
      : stage.id === 1
        ? "一个优化阶段的终点通常是下一个阶段的 baseline：global coalescing 改善后，shared bank conflict 才成为显著问题。"
      : stage.id === 2
        ? "padding 增加 128 bytes shared footprint（3.125%），但这不是 HBM payload；它换回了远大于自身成本的并行发射能力。"
        : stage.id === 3
          ? "XOR swizzle 与 padding 都是 permutation。fresh NCU 已支持其冲突计数处于残余量级，但两份报告的 replay duration 与未剖析 event 有差异，所以最终速度判断仍以 CUDA event 为准。"
          : "cp.async 已通过源码/SASS 与 event 点进入实现证据链；当前只做单 stage commit/wait，不把它夸大成多 stage TMA pipeline。";
    notebook.innerHTML = `<p>${caveat}</p><div class="notebook-formula">source change<br>→ hardware behavior<br>→ mechanism counter<br>→ throughput / latency</div><p>只要缺少其中一环，就把结论标记为 inferred 或 provisional。</p>`;
  }

  function renderHeader() {
    const stage = currentStage();
    const progress = currentProgress();
    document.querySelector("#lesson-kicker").textContent = `STAGE ${stage.id === 4 ? "10" : `0${stage.id}`} · ${PHASE_LABELS[state.phase]}`;
    document.querySelector("#lesson-title").textContent = stage.title[state.phase];
    document.querySelector("#lesson-summary").textContent = stage.summary[state.phase];
    document.querySelector("#stage-status").textContent = progress.complete ? "已完成" : progress.evidenceSeen ? "证据已解锁" : "进行中";
  }

  function renderNavigation() {
    const completedCount = state.progress.filter(item => item.complete).length;
    document.querySelector("#course-progress").textContent = `${completedCount} / ${STAGES.length} 阶段`;
    document.querySelectorAll("[data-stage]").forEach(button => {
      const stageIndex = Number(button.dataset.stage);
      button.classList.toggle("is-active", stageIndex === state.stage);
      button.classList.toggle("is-complete", state.progress[stageIndex].complete);
      if (stageIndex === state.stage) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    document.querySelectorAll("[data-phase]").forEach(button => {
      const selected = button.dataset.phase === state.phase;
      button.setAttribute("aria-selected", String(selected));
      button.disabled = !canAccess(button.dataset.phase);
      if (button.dataset.phase === "patch" && !currentStage().phases.includes("patch")) button.title = "Baseline 阶段不修改代码";
      else button.removeAttribute("title");
    });
  }

  function renderActions() {
    const stage = currentStage();
    const progress = currentProgress();
    const firstPhase = stage.phases[0];
    prevButton.disabled = state.phase === firstPhase;
    if (state.phase === "observe") nextButton.textContent = "作出预测 →";
    else if (state.phase === "predict") nextButton.textContent = progress.predictionLocked ? `${stage.patchDefault ? "进入局部改码" : "查看实测证据"} →` : "锁定预测 →";
    else if (state.phase === "patch") nextButton.textContent = "检查并匹配实测 →";
    else if (state.phase === "evidence") nextButton.textContent = "构建因果链 →";
    else if (progress.complete && stage.id < STAGES.length - 1) nextButton.textContent = `进入 Stage ${stage.id === 3 ? "10" : `0${stage.id + 1}`} →`;
    else if (progress.complete) nextButton.textContent = "样例已完成";
    else nextButton.textContent = "验证因果链 →";
    nextButton.disabled = progress.complete && stage.id === STAGES.length - 1;
  }

  function render() {
    const stage = currentStage();
    if (!stage.phases.includes(state.phase) || !canAccess(state.phase)) state.phase = "observe";
    feedback.textContent = "";
    renderHeader();
    renderNavigation();
    if (state.phase === "observe") renderObserve();
    else if (state.phase === "predict") renderPredict();
    else if (state.phase === "patch") renderPatch();
    else if (state.phase === "evidence") renderEvidence();
    else renderExplain();
    renderActions();
    saveState();
  }

  function validatePatch() {
    const stage = currentStage();
    const progress = currentProgress();
    const checks = patchChecks(stage, progress.patch);
    const passed = checks.every(([, ok]) => ok);
    progress.patchPassed = passed;
    if (passed) {
      feedback.textContent = `已匹配 ${stage.slug} 的预录实现。`;
      state.phase = "evidence";
      render();
    } else {
      feedback.textContent = "还没有满足全部优化契约；可以查看提示。";
      const list = document.querySelector("#patch-checks");
      if (list) list.innerHTML = checksMarkup(stage, progress.patch);
      saveState();
    }
  }

  function validateChain() {
    const stage = currentStage();
    const progress = currentProgress();
    const correct = stage.chain.length === progress.chain.length && stage.chain.every((id, index) => id === progress.chain[index]);
    if (!correct) {
      feedback.textContent = "因果顺序还不完整：先代码变化，再硬件行为，最后才是性能结果。";
      return;
    }
    progress.complete = true;
    feedback.textContent = "证据链成立，阶段完成。";
    render();
  }

  nextButton.addEventListener("click", () => {
    const stage = currentStage();
    const progress = currentProgress();
    if (state.phase === "observe") {
      state.phase = "predict";
      render();
    } else if (state.phase === "predict") {
      if (!progress.prediction) {
        feedback.textContent = "请选择一个假设后再继续。";
        return;
      }
      if (!progress.predictionLocked) {
        progress.predictionLocked = true;
        feedback.textContent = "预测已锁定。";
      }
      state.phase = nextPhase(stage, state.phase);
      render();
    } else if (state.phase === "patch") {
      validatePatch();
    } else if (state.phase === "evidence") {
      state.phase = "explain";
      render();
    } else if (!progress.complete) {
      validateChain();
    } else if (stage.id < STAGES.length - 1) {
      state.stage += 1;
      state.phase = "observe";
      state.language = "cuda";
      render();
    }
  });

  prevButton.addEventListener("click", () => {
    state.phase = previousPhase(currentStage(), state.phase);
    render();
  });

  document.querySelector("#phase-tabs").addEventListener("click", event => {
    const button = event.target.closest("[data-phase]");
    if (!button || button.disabled || !canAccess(button.dataset.phase)) return;
    state.phase = button.dataset.phase;
    render();
  });

  document.querySelector("#stage-list").addEventListener("click", event => {
    const button = event.target.closest("[data-stage]");
    if (!button) return;
    state.stage = Number(button.dataset.stage);
    state.phase = "observe";
    state.language = "cuda";
    render();
  });

  surface.addEventListener("click", event => {
    const language = event.target.closest("[data-language]");
    const choice = event.target.closest("[data-choice]");
    const bankStride = event.target.closest("[data-bank-stride]");
    const hint = event.target.closest("[data-hint]");
    const chain = event.target.closest("[data-chain]");
    const clearChain = event.target.closest("[data-clear-chain]");
    if (language) {
      state.language = language.dataset.language;
      render();
    } else if (choice && !currentProgress().predictionLocked) {
      currentProgress().prediction = choice.dataset.choice;
      render();
    } else if (bankStride) {
      state.bankStride = Number(bankStride.dataset.bankStride);
      render();
    } else if (hint) {
      const stage = currentStage();
      currentProgress().hintLevel = Math.min(currentProgress().hintLevel + 1, stage.hints.length);
      render();
    } else if (chain) {
      currentProgress().chain.push(chain.dataset.chain);
      render();
    } else if (clearChain) {
      currentProgress().chain = [];
      currentProgress().complete = false;
      render();
    }
  });

  surface.addEventListener("input", event => {
    if (event.target.id !== "patch-editor") return;
    const stage = currentStage();
    const progress = currentProgress();
    progress.patch = event.target.value;
    progress.patchPassed = false;
    const list = document.querySelector("#patch-checks");
    if (list) list.innerHTML = checksMarkup(stage, progress.patch);
    document.querySelector("#stage-status").textContent = "修改未验证";
    document.querySelectorAll("[data-phase]").forEach(button => {
      button.disabled = !canAccess(button.dataset.phase);
    });
    saveState();
  });

  document.querySelector("#reset-progress").addEventListener("click", () => {
    if (!window.confirm("清除 Transpose 的本地学习进度并回到 Stage 00？")) return;
    try { localStorage.removeItem(STORAGE_KEY); } catch (error) { /* optional */ }
    state = {
      stage: 0,
      phase: "observe",
      language: "cuda",
      bankStride: 32,
      progress: STAGES.map((_, index) => defaultStageProgress(index))
    };
    render();
  });

  render();
})();
