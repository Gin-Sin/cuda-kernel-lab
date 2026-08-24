(function () {
  "use strict";

  const STORAGE_KEY = "cuda-kernel-lab.scan.v1";
  const PHASES = ["observe", "predict", "patch", "evidence", "explain"];
  const PHASE_LABELS = { observe: "PLAY", predict: "PREDICT", patch: "PATCH", evidence: "EVIDENCE", explain: "EXPLAIN" };
  const DEFAULT_INPUT = [3, -1, 4, 0, 2, -2, 5, 1];

  const TILELANG = `@tilelang.jit
def prefix_sum(X, block_n=1024):
    M, N = T.const("M, N")
    X: T.Tensor([M, N], T.int32)
    Y = T.empty([M, N], T.int32)
    with T.Kernel(M, threads=256) as row:
        tile = T.alloc_shared([block_n], T.int32)
        T.copy(X[row, 0], tile)
        T.cumsum(tile, dim=0)
        T.copy(tile, Y[row, 0])
    return Y

# exclusive: Y[row, col] = 0 if col == 0 else tile[col - 1]`;

  const PYTORCH = `def inclusive_scan(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x, dim=-1, dtype=torch.int32)

def exclusive_scan(x: torch.Tensor) -> torch.Tensor:
    inclusive = inclusive_scan(x)
    return torch.cat((torch.zeros_like(inclusive[..., :1]),
                      inclusive[..., :-1]), dim=-1)`;

  const STAGES = [
    {
      label: "00", rail: "Semantics", railDetail: "inclusive / exclusive",
      title: {
        observe: "先把 Scan 的语义钉死", predict: "输出偏移一位，哪些不变量不能变？",
        patch: "把 inclusive 局部改成 exclusive", evidence: "同一语义边界下比较实现",
        explain: "从语义走到可复用 primitive"
      },
      summary: "修改 8 个输入，切换 inclusive / exclusive，并逐步播放前缀传播。所有后续优化都必须保持这份契约。",
      code: {
        cuda: `// semantic reference for one row
int running = 0;
for (int i = 0; i < N; ++i) {
  running += x[i];
  inclusive[i] = running;
}
// exclusive[i] = identity for i == 0,
// otherwise inclusive[i - 1]`,
        tilelang: TILELANG, pytorch: PYTORCH
      },
      prediction: {
        prompt: "把 inclusive 结果变为 exclusive，正确操作是什么？", correct: "shift",
        choices: [
          ["subtract", "每项减去全局总和", "这会改变所有前缀，而不是只改变是否包含当前元素。"],
          ["shift", "右移一位并在首项放 identity", "exclusive[i] 恰好等于 inclusive[i-1]。"],
          ["reverse", "反转依赖方向", "那会变成 suffix scan。"]
        ]
      },
      patchDefault: `// inclusive[] 已经正确计算
for (int i = 0; i < N; ++i) {
  exclusive[i] = /* TODO: identity or previous inclusive */;
}`,
      hints: ["exclusive[0] 是结合算子的 identity。", "i > 0 时读取 inclusive[i - 1]。", "写成：i == 0 ? 0 : inclusive[i - 1]。"],
      chain: ["contract", "identity", "pair", "reuse"],
      chainLabels: { contract: "固定结合算子与方向", identity: "exclusive 首项使用 identity", pair: "primitive 同时暴露 inclusive / exclusive", reuse: "调用方不再手写 off-by-one" },
      notebook: {
        question: "优化前先固定：运算是否 associative？方向是什么？输出包含当前元素吗？",
        formula: "inclusive[i] = ⊕ x[0..i]\nexclusive[i] = identity ⊕ x[0..i-1]",
        model: "Scan 不是 reduction 的附注。它输出每个中间前缀，因此依赖方向和 identity 都属于 API。"
      }
    },
    {
      label: "01", rail: "Hillis–Steele", railDetail: "短深度，高工作量",
      title: {
        observe: "每轮把可见前缀距离翻倍", predict: "O(log N) 深度的代价藏在哪里？",
        patch: "修复双缓冲轮次", evidence: "比 serial 快，却没有接近 HBM roof",
        explain: "区分 span、work 与实际流量"
      },
      summary: "逐轮播放 offset=1,2,4。依赖深度降为 log₂N，但每轮都对大量元素执行加法并往返 shared memory。",
      code: {
        cuda: `__shared__ int buffer[2][1024];
int src = 0, dst = 1;
for (int offset = 1; offset < 1024; offset <<= 1) {
  int left = col >= offset ? buffer[src][col - offset] : 0;
  buffer[dst][col] = buffer[src][col] + left;
  __syncthreads();
  int tmp = src; src = dst; dst = tmp;
}`,
        tilelang: TILELANG, pytorch: PYTORCH
      },
      prediction: {
        prompt: "Hillis–Steele 的 ideal HBM bytes 与 executed work 如何变化？", correct: "work",
        choices: [
          ["bytes", "HBM compulsory bytes 也放大 log N", "中间轮次留在 shared；输入输出仍各过 HBM 一次。"],
          ["work", "ideal HBM bytes 不变，片上 work/traffic 放大", "Roofline 下界相同，但 executed adds 与 shared traffic 不同。"],
          ["free", "深度变短，所以所有额外工作都是免费的", "barrier 与片上流量依然占周期。"]
        ]
      },
      patchDefault: `int src = 0, dst = 1;
for (int offset = 1; offset < N; offset <<= 1) {
  buffer[/* TODO write buffer */][col] =
      buffer[src][col] + (col >= offset ? buffer[src][col-offset] : 0);
  /* TODO: make the completed round visible */
  /* TODO: swap src and dst */
}`,
      hints: ["本轮不能覆盖仍被别的线程读取的 src。", "写 buffer[dst] 后执行 __syncthreads()。", "最后用临时变量交换 src 与 dst。"],
      chain: ["doubling", "depth", "extra", "barrier", "measured"],
      chainLabels: { doubling: "offset 每轮翻倍", depth: "依赖深度降到 O(log N)", extra: "总工作升到 O(N log N)", barrier: "每轮 shared traffic + barrier", measured: "B300: 0.1414 ms，仍仅 1.90 TB/s ideal payload" },
      notebook: {
        question: "PRAM 里的 depth 变短，并不自动意味着 GPU wall time 更短。额外工作在哪个存储层发生？",
        formula: "depth = log₂N\nwork ≈ N log₂N\nHBM lower bound = read X + write Y",
        model: "Roofline 只计算 compulsory HBM bytes；Hillis 的放大项属于 executed-work 与 on-chip traffic 账本。"
      }
    },
    {
      label: "02", rail: "Blelloch", railDetail: "work-efficient tree",
      title: {
        observe: "先 upsweep，再 downsweep", predict: "work-efficient 为什么可能更慢？",
        patch: "补齐 root identity 与 downsweep 交换", evidence: "少做加法，却多付同步",
        explain: "让 work/depth 模型服从 GPU 调度"
      },
      summary: "观察 reduction tree 如何先聚合总和，再把 exclusive prefix 下传。O(N) work 不等于最低延迟。",
      code: {
        cuda: `// upsweep
for (int stride = 1; stride < N; stride <<= 1) {
  scan[right] += scan[right - stride];
  __syncthreads();
}
if (threadIdx.x == 0) scan[N - 1] = 0;
__syncthreads();
// downsweep
for (int stride = N >> 1; stride >= 1; stride >>= 1) {
  int left = scan[right - stride];
  scan[right - stride] = scan[right];
  scan[right] += left;
  __syncthreads();
}`,
        tilelang: TILELANG, pytorch: PYTORCH
      },
      prediction: {
        prompt: "N=1024 时，Blelloch 可能慢于 Hillis 的首要先验是什么？", correct: "barriers",
        choices: [
          ["adds", "Blelloch 执行更多加法", "它的总加法反而从 O(N log N) 降到了 O(N)。"],
          ["barriers", "upsweep + downsweep 带来约 2log₂N 层 barrier", "work 下降，但同步深度与末层低活跃度可能主导。"],
          ["hbm", "它必须把树节点写回 HBM", "本站实现把树留在 shared memory。"]
        ]
      },
      patchDefault: `// upsweep 已完成，总和位于 scan[N - 1]
if (threadIdx.x == 0) /* TODO: seed exclusive root */;
__syncthreads();

// one downsweep node
int left_value = scan[right - stride];
/* TODO: left child receives parent prefix */
/* TODO: right child receives parent prefix + old left */`,
      hints: ["exclusive scan 的 root seed 是 identity=0。", "先保存旧 left，再令 left=parent。", "right += left_value；对应 scan[N-1]=0、scan[right-stride]=scan[right]。"],
      chain: ["tree", "linearwork", "twophase", "little", "slower"],
      chainLabels: { tree: "upsweep 构造 reduction tree", linearwork: "总 work 降到 O(N)", twophase: "downsweep 再走一遍树", little: "barrier 期间需要其他 resident CTA/warp 隐藏等待", slower: "B300: 0.2020 ms，反而慢于 Hillis" },
      notebook: {
        question: "Little's Law 在这里不只是 HBM latency：一个 CTA 等 barrier 时，SM 上还有多少可发射工作？",
        formula: "in-flight work ≈ latency × issue rate\n1024 elements: ~10 up + 10 down barriers",
        model: "树的高层只有少数线程有用，block 仍需整体同步；work-efficient 只回答了一个维度。"
      }
    },
    {
      label: "10", rail: "Hierarchical", railDetail: "register → warp → block",
      title: {
        observe: "把依赖限制在三个层次", predict: "为什么 256×4 优于 1024×1？",
        patch: "用 exclusive thread offset 拼接局部前缀", evidence: "接近 CUB，而不是复制 CUB 黑盒",
        explain: "用资源层次重写 Scan"
      },
      summary: "演示 4 个逻辑线程各持 2 项：线程内寄存器 scan、thread totals scan、exclusive offset 加回。真实 kernel 使用 256×4。",
      code: {
        cuda: `int local[4];
local[0] = x[first];
for (int i = 1; i < 4; ++i)
  local[i] = local[i - 1] + x[first + i];

auto prefix = lab::block_scan<int, 256>(
    local[3], lab::Sum<int>{}, 0);
for (int i = 0; i < 4; ++i)
  y[first + i] = prefix.exclusive + local[i];`,
        tilelang: TILELANG, pytorch: PYTORCH
      },
      prediction: {
        prompt: "256 threads × 4 items 的主要优势是什么？", correct: "hierarchy",
        choices: [
          ["bytes", "把输入输出 HBM bytes 降为四分之一", "元素仍各读写一次。"],
          ["hierarchy", "用寄存器 ILP 减少跨线程参与者和 barrier 压力", "线程内 serial scan 很便宜，block 只需 scan 256 个 totals。"],
          ["none", "线程少四倍必然吞吐少四倍", "每线程有 4 个独立/短链工作，可提高 ILP。"]
        ]
      },
      patchDefault: `int local[4];
// local[] 已经是线程内 inclusive prefixes
auto prefix = lab::block_scan<int, 256>(
    local[3], lab::Sum<int>{}, 0);
for (int i = 0; i < 4; ++i)
  y[first + i] = /* TODO: stitch thread prefix */;`,
      hints: ["当前线程的第一个元素不能包含自己的 thread total。", "需要 block scan 返回的 exclusive thread prefix。", "写成 prefix.exclusive + local[i]。"],
      chain: ["local", "total", "warp", "offset", "nearcub"],
      chainLabels: { local: "4 项局部前缀留在 register", total: "每线程只暴露一个 total", warp: "shuffle 扫 warp totals，再扫 8 个 warp totals", offset: "exclusive thread offset 加回局部前缀", nearcub: "自写 0.0608 ms；可复用 primitive 0.0580 ms；CUB 0.0567 ms" },
      notebook: {
        question: "Red–Blue 视角：哪些中间节点必须落 shared，哪些可一直留在寄存器？",
        formula: "thread-local: 4 values in registers\nblock exchange: 8 warp totals in shared\nHBM: one read + one write",
        model: "层次化不是花哨写法，而是让依赖图与 GPU 的 register/warp/block 层次对齐。"
      }
    },
    {
      label: "31", rail: "Fusion", railDetail: "compaction / radix",
      title: {
        observe: "Scan 的价值在于生成位置", predict: "为什么 fusion 能远超只优化 scan？",
        patch: "完成稳定 compaction scatter", evidence: "三次 launch 变成一次",
        explain: "用 Red–Blue 账本决定融合边界"
      },
      summary: "将输入映射为 predicate，再 exclusive-scan flags 得到稳定 rank。比较 flag→scan→scatter 与单 kernel predicate+rank+scatter。",
      code: {
        cuda: `int flags[4], local_rank[4], thread_count = 0;
for (int i = 0; i < 4; ++i) {
  flags[i] = input[i] > 0;
  local_rank[i] = thread_count;
  thread_count += flags[i];
}
Scan(storage).ExclusiveSum(thread_count, thread_offset, aggregate);
for (int i = 0; i < 4; ++i)
  if (flags[i]) output[thread_offset + local_rank[i]] = input[i];`,
        tilelang: `# semantic composition; the CUDA stage fuses these boundaries
flags = T.if_then_else(tile > 0, 1, 0)
T.cumsum(flags, dim=0)
# scatter positive items by exclusive rank`,
        pytorch: `flags = x > 0
ranks = torch.cumsum(flags, dim=-1) - flags
# reference compacted row
out = x[flags]`
      },
      prediction: {
        prompt: "fused compaction 的最大收益来自哪一项？", correct: "pebbles",
        choices: [
          ["adds", "prefix add 数量变为零", "rank 仍需 scan，只是层次和边界改变。"],
          ["pebbles", "flags/offsets 不再作为全局中间数组往返 HBM", "中间 pebble 留在 register/shared，同时减少 launch。"],
          ["unstable", "允许输出乱序", "本站 fused 实现仍保持每行稳定顺序。"]
        ]
      },
      patchDefault: `// local_rank[i] = 当前线程内、i 之前的 true 数
// thread_offset = 更早线程的 true 总数
for (int i = 0; i < 4; ++i) {
  /* TODO: only selected items participate */
  output[/* TODO: stable global rank */] = input[i];
}`,
      hints: ["scatter 只能由 flags[i] 为真的 item 执行。", "稳定 rank = thread_offset + local_rank[i]。", "写成 if (flags[i]) output[thread_offset + local_rank[i]] = input[i]。"],
      chain: ["predicate", "exclusive", "rank", "onchip", "speedup"],
      chainLabels: { predicate: "predicate 产生 0/1 flag", exclusive: "exclusive scan 生成 before-count", rank: "rank 决定稳定 scatter 位置", onchip: "flags 与 offsets 留在 register/shared", speedup: "B300: 0.3064 → 0.0489 ms，6.27×" },
      notebook: {
        question: "Red–Blue Pebble Game 不只问一次 scan 怎么快，还问中间 flags/offsets 是否值得写入 HBM。",
        formula: "unfused: flag → HBM → scan → HBM → scatter\nfused: input → on-chip rank → output",
        model: "fusion 改变了算法边界；因此收益不能归因于某一条 scan 指令。"
      }
    },
    {
      label: "22", rail: "Look-back", railDetail: "跨 CTA 状态协议",
      title: {
        observe: "CTA 无法靠 __syncthreads 跨 block 排序", predict: "状态标志为什么需要 acquire/release？",
        patch: "补齐发布与读取的 memory order", evidence: "协议正确不等于生产级性能",
        explain: "给 device-wide Scan 划出独立边界"
      },
      summary: "逐步播放 4 个 tile 的 aggregate/prefix 状态。后完成的 tile 向左 look back，直到遇到已发布的 inclusive prefix。",
      code: {
        cuda: `aggregates[tile] = aggregate;
atomic_ref(states[tile]).store(AGGREGATE,
    cuda::memory_order_release);

for (int cursor = tile - 1; cursor >= 0; ) {
  int state = atomic_ref(states[cursor]).load(
      cuda::memory_order_acquire);
  if (state == PREFIX) { offset += prefixes[cursor]; break; }
  if (state == AGGREGATE) offset += aggregates[cursor--];
}
prefixes[tile] = offset + aggregate;
atomic_ref(states[tile]).store(PREFIX,
    cuda::memory_order_release);`,
        tilelang: `# Device-wide look-back needs a cross-CTA state protocol.
# The current TileLang reference intentionally remains block-local:
T.cumsum(tile, dim=0)`,
        pytorch: `# device-wide semantic reference
expected = torch.cumsum(x.flatten(), dim=0, dtype=torch.int32)`
      },
      prediction: {
        prompt: "先写 aggregate，再发布 state 时，release/acquire 保证什么？", correct: "visibility",
        choices: [
          ["order", "保证 CTA 按 blockIdx 顺序执行", "CUDA 不保证 block 的执行顺序。"],
          ["visibility", "看到 ready state 的 CTA 也能看到对应 payload", "state 是发布点；payload 必须 happens-before 消费。"],
          ["barrier", "等价于全 grid 的 __syncthreads", "look-back 是异步协议，不是全局 barrier。"]
        ]
      },
      patchDefault: `aggregates[tile] = aggregate;
atomic_ref(states[tile]).store(
    AGGREGATE, /* TODO publish order */);

int state = atomic_ref(states[cursor]).load(
    /* TODO consume order */);`,
      hints: ["先写 payload，再发布 ready state。", "发布端使用 cuda::memory_order_release。", "消费端使用 cuda::memory_order_acquire。"],
      chain: ["local", "publish", "lookback", "prefix", "boundary"],
      chainLabels: { local: "每个 CTA 先计算 tile aggregate", publish: "release 发布 AGGREGATE/PREFIX", lookback: "后继 CTA acquire 并向左累积", prefix: "遇到 PREFIX 后得到 block offset", boundary: "自写 0.4869 ms；CUB 0.0466 ms：协议教学 ≠ 生产最优" },
      notebook: {
        question: "跨 CTA 正确性来自状态机与 memory ordering，不来自 blockIdx，也不能用 block barrier 代替。",
        formula: "INVALID → AGGREGATE → PREFIX\npayload write happens-before release state\nacquire state happens-before payload read",
        model: "Device Scan 是新的同步边界。动态 tile 领取允许 out-of-order completion，look-back 负责恢复逻辑前缀。"
      }
    }
  ];

  const FALLBACK_RESULTS = {
    rowwise: [
      ["00 serial", "prefix_sum", "00_serial_row", 0.296384, 905.7],
      ["01 Hillis", "prefix_sum", "01_hillis_steele", 0.141424, 1898.1],
      ["02 Blelloch", "prefix_sum", "02_blelloch_work_efficient", 0.201984, 1329.0],
      ["03 warp×1", "prefix_sum", "03_warp_hierarchical", 0.134976, 1988.8],
      ["04 CUB", "prefix_sum", "04_cub_block_scan", 0.056672, 4736.7],
      ["10 256×4", "prefix_sum", "10_vectorized_warp_scan", 0.0608, 4415.1],
      ["11 reusable", "prefix_sum", "11_reusable_inclusive_exclusive", 0.058048, 4624.371]
    ],
    fusion: [
      ["30 unfused", "scan_application", "30_unfused_compaction", 0.306416, 876.477],
      ["31 compact", "scan_application", "31_fused_compaction", 0.048896, 5492.607],
      ["32 radix bit", "scan_application", "32_fused_radix_split", 0.06824, 3935.617]
    ],
    device: [
      ["20 serial", "prefix_sum_device", "20_device_serial", 760.168488, 0.177],
      ["21 CUB", "prefix_sum_device", "21_cub_device_scan", 0.046624, 2878.726],
      ["22 look-back", "prefix_sum_device", "22_decoupled_lookback", 0.486912, 276.189]
    ]
  };

  function defaultProgress(index) {
    return { prediction: null, predictionLocked: false, patch: STAGES[index].patchDefault, patchPassed: false, hintLevel: 0, evidenceSeen: false, chain: [], complete: false };
  }

  function freshState() {
    return { stage: 0, phase: "observe", language: "cuda", mode: "inclusive", inputs: DEFAULT_INPUT.slice(), playerSteps: STAGES.map(() => 0), resultGroup: "rowwise", progress: STAGES.map((_, i) => defaultProgress(i)) };
  }

  function loadState() {
    const fresh = freshState();
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
      if (!saved || !Array.isArray(saved.progress)) return fresh;
      if (Number.isInteger(saved.stage) && saved.stage >= 0 && saved.stage < STAGES.length) fresh.stage = saved.stage;
      if (PHASES.includes(saved.phase)) fresh.phase = saved.phase;
      if (["cuda", "tilelang", "pytorch"].includes(saved.language)) fresh.language = saved.language;
      if (["inclusive", "exclusive"].includes(saved.mode)) fresh.mode = saved.mode;
      if (Array.isArray(saved.inputs) && saved.inputs.length === 8) fresh.inputs = saved.inputs.map(safeNumber);
      if (Array.isArray(saved.playerSteps)) fresh.playerSteps = fresh.playerSteps.map((_, i) => Math.max(0, Number(saved.playerSteps[i]) || 0));
      if (["rowwise", "fusion", "device"].includes(saved.resultGroup)) fresh.resultGroup = saved.resultGroup;
      fresh.progress = fresh.progress.map((item, i) => Object.assign(item, saved.progress[i] || {}));
      return fresh;
    } catch (error) { return fresh; }
  }

  let state = loadState();
  let playTimer = null;
  const surface = document.querySelector("#primary-surface");
  const notebook = document.querySelector("#notebook-content");
  const nextButton = document.querySelector("#next-action");
  const prevButton = document.querySelector("#prev-action");
  const feedback = document.querySelector("#action-feedback");

  function safeNumber(value) {
    const parsed = Number.parseInt(value, 10);
    return Number.isFinite(parsed) ? Math.max(-99, Math.min(99, parsed)) : 0;
  }
  function saveState() { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (error) { /* optional */ } }
  function escapeHtml(value) { return String(value).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]); }
  function currentStage() { return STAGES[state.stage]; }
  function currentProgress() { return state.progress[state.stage]; }
  function sum(values) { return values.reduce((a, b) => a + b, 0); }
  function inclusive(values) { let running = 0; return values.map(value => (running += value)); }
  function exclusive(values) { const inc = inclusive(values); return [0].concat(inc.slice(0, -1)); }
  function nextPhase(stage, phase) { return PHASES[Math.min(PHASES.indexOf(phase) + 1, PHASES.length - 1)]; }
  function previousPhase(phase) { return PHASES[Math.max(PHASES.indexOf(phase) - 1, 0)]; }

  function canAccess(phase) {
    const progress = currentProgress();
    if (phase === "observe" || phase === "predict") return true;
    if (phase === "patch") return progress.predictionLocked;
    if (phase === "evidence") return progress.predictionLocked && progress.patchPassed;
    if (phase === "explain") return progress.evidenceSeen;
    return false;
  }

  function frame(values, title, note, kind, offset) {
    return { values, title, note, kind: kind || "write", offset: offset || 0 };
  }

  function serialFrames(values) {
    const result = Array(8).fill(null);
    const frames = [frame(values.slice(), "输入", "先确认扫描方向：从左向右。", "input")];
    let running = 0;
    values.forEach((value, i) => {
      const output = state.mode === "inclusive" ? running + value : running;
      running += value;
      result[i] = output;
      frames.push(frame(result.slice(), `计算位置 ${i}`, state.mode === "inclusive" ? `先纳入 x[${i}]=${value}，再写结果。` : `先写已有前缀 ${output}，再纳入 x[${i}]=${value}。`, "write", i));
    });
    return frames;
  }

  function hillisFrames(values) {
    let current = values.slice();
    const frames = [frame(current.slice(), "初始 tile", "每轮读取上一轮的完整快照，因此实现需要双缓冲。", "input")];
    [1, 2, 4].forEach(offset => {
      current = current.map((value, i, source) => value + (i >= offset ? source[i - offset] : 0));
      frames.push(frame(current.slice(), `offset = ${offset}`, `位置 i 同时读取上一轮的 i 与 i-${offset}；可见前缀长度翻倍。`, "dependency", offset));
    });
    if (state.mode === "exclusive") frames.push(frame([0].concat(current.slice(0, -1)), "右移得到 exclusive", "树的传播不变，只改变输出契约。", "write"));
    return frames;
  }

  function blellochFrames(values) {
    let tree = values.slice();
    const frames = [frame(tree.slice(), "初始 leaves", "upsweep 只更新每个子树的 right endpoint。", "input")];
    [1, 2, 4].forEach(stride => {
      for (let right = stride * 2 - 1; right < 8; right += stride * 2) tree[right] += tree[right - stride];
      frames.push(frame(tree.slice(), `upsweep · stride ${stride}`, "子树总和向 root 聚合；越靠近 root，有效线程越少。", "aggregate", stride));
    });
    tree[7] = 0;
    frames.push(frame(tree.slice(), "root ← identity", "将总和替换为 0，开始生成 exclusive prefix。", "aggregate", 7));
    [4, 2, 1].forEach(stride => {
      for (let right = stride * 2 - 1; right < 8; right += stride * 2) {
        const oldLeft = tree[right - stride];
        tree[right - stride] = tree[right];
        tree[right] += oldLeft;
      }
      frames.push(frame(tree.slice(), `downsweep · stride ${stride}`, "left 接收 parent prefix；right 接收 parent prefix + old left。", "dependency", stride));
    });
    if (state.mode === "inclusive") frames.push(frame(tree.map((value, i) => value + values[i]), "加回当前值", "Blelloch 原生得到 exclusive；inclusive = exclusive + x[i]。", "write"));
    return frames;
  }

  function hierarchicalFrames(values) {
    const local = values.map((value, i) => i % 2 ? values[i - 1] + value : value);
    const totals = values.map((_, i) => i % 2 ? local[i] : null);
    const logicalTotals = [local[1], local[3], local[5], local[7]];
    const offsets = exclusive(logicalTotals);
    const expandedOffsets = offsets.flatMap(value => [value, value]);
    const final = local.map((value, i) => value + expandedOffsets[i]);
    const wanted = state.mode === "inclusive" ? final : [0].concat(final.slice(0, -1));
    return [
      frame(values.slice(), "8 items / 4 logical threads", "教学播放器用 2 items/thread；CUDA 实现使用 4 items/thread。", "input"),
      frame(local, "线程内 register scan", "每对元素只在同一线程的寄存器里传播。", "write"),
      frame(totals, "每线程只暴露一个 total", "跨线程问题从 8 个 item 收缩为 4 个 aggregate。", "aggregate"),
      frame(expandedOffsets, "scan thread totals", "每个线程取得 exclusive thread offset。", "aggregate"),
      frame(wanted, "offset + local prefix", "拼接后恢复完整前缀；真实实现再分 warp/block 两层。", "write")
    ];
  }

  function fusionFrames(values) {
    const flags = values.map(value => value > 0 ? 1 : 0);
    const ranks = exclusive(flags);
    const compact = Array(8).fill(null);
    values.forEach((value, i) => { if (flags[i]) compact[ranks[i]] = value; });
    return [
      frame(values.slice(), "输入", "本例 predicate 是 value > 0；稳定 compaction 保留原相对顺序。", "input"),
      frame(flags, "predicate → flags", "0/1 不是最终输出，而是位置生成问题的输入。", "write"),
      frame(ranks, "exclusive scan → rank", "rank[i] 表示 i 之前有多少个 selected items。", "aggregate"),
      frame(compact, "stable scatter", "selected item 写入 rank；空槽只是播放器占位，不属于有效输出。", "write")
    ];
  }

  function lookbackFrames(values) {
    const aggregates = [sum(values.slice(0, 2)), sum(values.slice(2, 4)), sum(values.slice(4, 6)), sum(values.slice(6, 8))];
    const prefixes = inclusive(aggregates);
    return [
      { title: "CTA 尚未发布", note: "blockIdx 不规定执行顺序；每个 tile 初始为 INVALID。", states: ["invalid", "invalid", "invalid", "invalid"], aggregates, prefixes },
      { title: "tile 2 先完成 local scan", note: "它只能发布 AGGREGATE，因为左侧 prefix 尚不可用。", states: ["invalid", "invalid", "aggregate", "invalid"], aggregates, prefixes },
      { title: "tile 0 发布 PREFIX", note: "第一个 tile 的 offset=0，可直接发布 inclusive tile prefix。", states: ["prefix", "invalid", "aggregate", "aggregate"], aggregates, prefixes },
      { title: "tile 1 look back 到 tile 0", note: "acquire 读到 PREFIX 后，tile 1 得到自己的 block offset。", states: ["prefix", "prefix", "aggregate", "aggregate"], aggregates, prefixes },
      { title: "tile 2 结束等待", note: "它现在遇到 tile 1 的 PREFIX，无需再走到 tile 0。", states: ["prefix", "prefix", "prefix", "aggregate"], aggregates, prefixes },
      { title: "所有 tile 发布 PREFIX", note: "逻辑顺序由状态协议恢复，而不是靠 CTA 物理执行顺序。", states: ["prefix", "prefix", "prefix", "prefix"], aggregates, prefixes }
    ];
  }

  function framesForStage() {
    if (state.stage === 0) return serialFrames(state.inputs);
    if (state.stage === 1) return hillisFrames(state.inputs);
    if (state.stage === 2) return blellochFrames(state.inputs);
    if (state.stage === 3) return hierarchicalFrames(state.inputs);
    if (state.stage === 4) return fusionFrames(state.inputs);
    return lookbackFrames(state.inputs);
  }

  function renderInputs() {
    return `<div class="scan-toolbar">
      <div class="scan-toolbar-group"><label>INPUT · 可修改</label><div class="scan-inputs">
        ${state.inputs.map((value, i) => `<input type="number" min="-99" max="99" value="${value}" data-input-index="${i}" aria-label="输入 ${i}">`).join("")}
      </div></div>
      ${state.stage <= 3 ? `<div class="scan-toolbar-group"><label>OUTPUT CONTRACT</label><div class="scan-mode">
        <button type="button" data-mode="inclusive" class="${state.mode === "inclusive" ? "is-active" : ""}">inclusive</button>
        <button type="button" data-mode="exclusive" class="${state.mode === "exclusive" ? "is-active" : ""}">exclusive</button>
      </div></div>` : ""}
    </div>`;
  }

  function renderCells(current) {
    const kind = current.kind || "write";
    const cells = current.values.map((value, i) => {
      const empty = value === null || typeof value === "undefined";
      let className = "scan-cell" + (empty ? " is-empty" : "");
      if (kind === "dependency" && i >= current.offset) className += " is-read";
      else if (kind === "aggregate") className += " is-aggregate";
      else if (kind === "write" && i === current.offset) className += " is-write";
      return `<div class="${className}"><small>${i}</small><strong>${empty ? "·" : value}</strong></div>`;
    }).join("");
    const arrows = kind === "dependency" ? current.values.map((_, i) => `<div class="dependency-arrow">${i >= current.offset ? `↖${current.offset}` : ""}</div>`).join("") : "";
    return `<div class="scan-cells">${cells}</div><div class="dependency-row">${arrows}</div>`;
  }

  function renderLookback(current) {
    return `<div class="lookback-grid">${current.states.map((status, i) => {
      const shownPrefix = status === "prefix" ? current.prefixes[i] : "—";
      return `<div class="lookback-tile state-${status}"><span>TILE ${i}</span><b class="state-chip">${status.toUpperCase()}</b><strong>aggregate = ${current.aggregates[i]}</strong><small>inclusive tile prefix = ${shownPrefix}</small></div>`;
    }).join("")}</div>`;
  }

  function renderPlayer() {
    const frames = framesForStage();
    const max = frames.length - 1;
    const step = Math.min(state.playerSteps[state.stage], max);
    state.playerSteps[state.stage] = step;
    const current = frames[step];
    return `${renderInputs()}<div class="scan-player">
      <div class="scan-round-head"><div><span class="round-label">DEPENDENCY REPLAY</span><h4>${current.title}</h4><p>${current.note}</p></div><span class="round-counter">${step} / ${max}</span></div>
      ${state.stage === 5 ? renderLookback(current) : renderCells(current)}
      <div class="player-footer"><div class="player-legend"><span><i class="legend-read"></i>依赖读取</span><span><i class="legend-write"></i>当前输出</span><span><i class="legend-aggregate"></i>aggregate</span></div>
      <div class="player-controls"><button type="button" data-player="prev" ${step === 0 ? "disabled" : ""}>← 一轮</button><button type="button" data-player="play">▶ 播放</button><button type="button" data-player="next" ${step === max ? "disabled" : ""}>一轮 →</button></div></div>
    </div>${renderWorkDepth()}`;
  }

  function renderWorkDepth() {
    const cards = [
      ["WORK", ["N", "N log₂N", "~2N", "N + block totals", "N flags + scatter", "N + look-back"][state.stage], "实际执行的节点/边"],
      ["DEPTH / SYNC", ["N serial", "log₂N barriers", "2log₂N barriers", "register + shuffle + 2 barriers", "block scan + scatter", "local scan + async state"][state.stage], "关键路径与同步"],
      ["BLUE ↔ RED", ["X/Y in HBM", "rounds stay shared", "tree stays shared", "items in registers", "no global flags/offsets", "tile states cross CTA"][state.stage], "Red–Blue 位置账本"]
    ];
    return `<div class="work-depth-grid">${cards.map(item => `<div class="work-depth-card"><span>${item[0]}</span><strong>${item[1]}</strong><small>${item[2]}</small></div>`).join("")}</div>`;
  }

  function languageTabs() {
    return `<div class="language-tabs" role="tablist" aria-label="实现语言">${["cuda", "tilelang", "pytorch"].map(language => `<button type="button" class="language-tab ${state.language === language ? "is-active" : ""}" data-language="${language}" aria-selected="${state.language === language}">${language === "cuda" ? "CUDA" : language === "tilelang" ? "TileLang" : "PyTorch"}</button>`).join("")}</div>`;
  }

  function renderObserve() {
    const stage = currentStage();
    surface.innerHTML = `<div class="surface-title"><div><h3>逐轮检查依赖</h3><p>播放器是确定性的 8 元素缩小模型；性能证据来自独立 B300 预录结果。</p></div>${languageTabs()}</div>${renderPlayer()}
      <details class="code-disclosure"><summary>查看当前实现 / 参考</summary><pre class="code-view compact"><code>${escapeHtml(stage.code[state.language])}</code></pre></details>`;
  }

  function renderPredict() {
    const stage = currentStage();
    const progress = currentProgress();
    surface.innerHTML = `<div class="prompt-box"><span class="evidence-label model">先验</span><h3>${stage.prediction.prompt}</h3><p>先锁定假设，再开放改码和实测。答错不会阻止课程继续。</p></div>
      <div class="choice-list">${stage.prediction.choices.map((choice, i) => `<button type="button" class="choice-button ${progress.prediction === choice[0] ? "is-selected" : ""}" data-choice="${choice[0]}" ${progress.predictionLocked ? "disabled" : ""}><span>${String.fromCharCode(65 + i)}</span><div><strong>${choice[1]}</strong><small>${choice[2]}</small></div></button>`).join("")}</div>`;
  }

  function patchChecks(stageIndex, code) {
    const compact = code.replace(/\s+/g, " ");
    if (stageIndex === 0) return [[/i\s*==\s*0/.test(code), "首项分支"], [/inclusive\s*\[\s*i\s*-\s*1\s*\]/.test(code), "读取上一项 inclusive"], [/\?\s*0\s*:|identity/.test(code), "identity = 0"]];
    if (stageIndex === 1) return [[/buffer\s*\[\s*dst\s*\]/.test(code), "写入 dst 缓冲"], [/__syncthreads\s*\(\s*\)/.test(code), "轮次 barrier"], [/src\s*=\s*dst/.test(compact) && /dst\s*=\s*(tmp|old)/.test(compact), "交换 src / dst"]];
    if (stageIndex === 2) return [[/scan\s*\[\s*N\s*-\s*1\s*\]\s*=\s*0/.test(code), "root 设为 identity"], [/scan\s*\[\s*right\s*-\s*stride\s*\]\s*=\s*scan\s*\[\s*right\s*\]/.test(code), "left 接收 parent"], [/scan\s*\[\s*right\s*\]\s*\+=\s*left_value/.test(code), "right 加 old left"]];
    if (stageIndex === 3) return [[/prefix\s*\.\s*exclusive/.test(code), "exclusive thread offset"], [/local\s*\[\s*i\s*\]/.test(code), "保留 local inclusive prefix"], [/prefix\s*\.\s*exclusive\s*\+\s*local/.test(compact), "正确拼接"]];
    if (stageIndex === 4) return [[/if\s*\(\s*flags\s*\[\s*i\s*\]\s*\)/.test(code), "predicate guard"], [/thread_offset\s*\+\s*local_rank\s*\[\s*i\s*\]/.test(code), "稳定 rank"], [/output\s*\[/.test(code), "scatter 输出"]];
    return [[/memory_order_release/.test(code), "release 发布"], [/memory_order_acquire/.test(code), "acquire 消费"], [/aggregates\s*\[\s*tile\s*\]\s*=/.test(code), "先写 payload"]];
  }

  function renderPatch() {
    const progress = currentProgress();
    const checks = patchChecks(state.stage, progress.patch);
    surface.innerHTML = `<div class="surface-title"><div><h3>局部改码</h3><p>只做结构检查，不会把浏览器文本冒充成 GPU 编译结果。</p></div><span class="evidence-label model">STATIC CHECK</span></div>
      <label class="editor-label" for="patch-editor">EDITABLE REGION</label><textarea class="patch-editor" id="patch-editor" spellcheck="false">${escapeHtml(progress.patch)}</textarea>
      <div class="editor-meta"><span>通过 ${checks.filter(item => item[0]).length} / ${checks.length} 条不变量</span><button type="button" class="hint-button quiet-button" id="hint-button">提示 ${Math.min(progress.hintLevel + 1, currentStage().hints.length)} / ${currentStage().hints.length}</button></div>
      <div class="hint-line">${progress.hintLevel ? currentStage().hints[progress.hintLevel - 1] : "需要时逐级展开提示；检查的是语义结构，不是格式。"}</div>`;
    notebook.insertAdjacentHTML("beforeend", `<h3>不变量检查</h3><ul class="check-list">${checks.map(check => `<li class="${check[0] ? "check-pass" : ""}"><span>${check[0] ? "✓" : "○"}</span>${check[1]}</li>`).join("")}</ul>`);
  }

  function allRecords() {
    return [].concat((window.KERNEL_LAB_DATA && window.KERNEL_LAB_DATA.records) || [], (window.KERNEL_LAB_EXTENDED && window.KERNEL_LAB_EXTENDED.records) || []);
  }

  function resultGroups() {
    const records = allRecords();
    const groups = {};
    Object.keys(FALLBACK_RESULTS).forEach(key => {
      groups[key] = FALLBACK_RESULTS[key].map(fallback => {
        const match = records.find(record => record.op === fallback[1] && record.stage === fallback[2]);
        return { label: fallback[0], op: fallback[1], stage: fallback[2], ms: match ? match.median_ms : fallback[3], gbps: match ? match.ideal_payload_gbps : fallback[4], boundary: match ? match.boundary : "recorded fallback" };
      });
    });
    return groups;
  }

  function expectedGroup() { return state.stage <= 3 ? "rowwise" : state.stage === 4 ? "fusion" : "device"; }
  function focusStages() {
    return ["11_reusable_inclusive_exclusive", "01_hillis_steele", "02_blelloch_work_efficient", "10_vectorized_warp_scan", "31_fused_compaction", "22_decoupled_lookback"];
  }

  function renderEvidence() {
    const stage = currentStage();
    const progress = currentProgress();
    const groups = resultGroups();
    const group = groups[state.resultGroup];
    const maxGbps = Math.max.apply(null, group.map(item => item.gbps));
    const predicted = stage.prediction.choices.find(choice => choice[0] === progress.prediction);
    const correct = progress.prediction === stage.prediction.correct;
    const focus = focusStages()[state.stage];
    const copyRoof = (window.KERNEL_LAB_DATA && window.KERNEL_LAB_DATA.calibration && window.KERNEL_LAB_DATA.calibration.hbm_gbps) || 6795.146;
    const focused = resultGroups()[expectedGroup()].find(item => item.stage === focus);
    surface.innerHTML = `<div class="prediction-result ${correct ? "prediction-supported" : ""}"><span>${correct ? "PREDICTION SUPPORTED" : "MODEL UPDATED"}</span><strong>${predicted ? predicted[1] : "未记录预测"}</strong><p>${correct ? "实测与先验方向一致；继续量化差距。" : "实测迫使我们修正先验，这正是预测步骤的价值。"}</p></div>
      <div class="result-tabs">${[["rowwise", "Row-wise 1024"], ["fusion", "Compaction / radix"], ["device", "Device-wide"]].map(item => `<button type="button" data-result-group="${item[0]}" class="${state.resultGroup === item[0] ? "is-active" : ""}">${item[1]}</button>`).join("")}</div>
      <div class="scan-bars">${group.map(item => `<div class="scan-bar-row ${item.stage === focus ? "is-focus" : ""}"><span>${item.label}</span><div class="scan-bar-track"><div class="scan-bar-fill" style="width:${Math.max(0.4, item.gbps / maxGbps * 100).toFixed(2)}%"></div></div><strong>${item.ms >= 10 ? item.ms.toFixed(1) : item.ms.toFixed(4)} ms</strong><small>${item.gbps >= 1000 ? (item.gbps / 1000).toFixed(2) + " TB/s" : item.gbps.toFixed(1) + " GB/s"}</small></div>`).join("")}</div>
      <div class="evidence-summary"><div><span>FOCUS EVENT MEDIAN</span><strong>${focused ? focused.ms.toFixed(4) : "—"} ms</strong><small>${focused ? focused.stage : "切换到本关对应分组"}</small></div><div><span>IDEAL PAYLOAD / COPY ROOF</span><strong>${focused ? (focused.gbps / copyRoof * 100).toFixed(1) : "—"}%</strong><small>下界效率，不是实际 DRAM 利用率</small></div><div><span>MEASUREMENT BOUNDARY</span><strong>CUDA event</strong><small>kernel-only hot；device stage 22 含 state reset</small></div></div>
      <p class="model-caption"><span class="evidence-label derived">派生</span>所有 row-wise 阶段的 ideal bytes 都是 8MN；柱长表示 ideal payload throughput，不会把 Hillis 的 shared traffic 错算成 HBM compulsory bytes。</p>`;
  }

  function renderExplain() {
    const stage = currentStage();
    const progress = currentProgress();
    const selected = progress.chain;
    const remaining = stage.chain.filter(key => !selected.includes(key));
    surface.innerHTML = `<div class="surface-title"><div><h3>重建机制链</h3><p>按因果顺序选择节点。最终目标不是背诵最快数字，而是能解释为什么。</p></div><button type="button" class="quiet-button hint-button" id="chain-reset">清空</button></div>
      <div class="chain-selection">${selected.length ? selected.map((key, i) => `${i ? '<span class="chain-arrow">→</span>' : ""}<span class="chain-node"><b>${i + 1}</b>${stage.chainLabels[key]}</span>`).join("") : '<span class="chain-empty">从下方选择第一个原因节点…</span>'}</div>
      <div class="chain-options">${remaining.map(key => `<button type="button" data-chain="${key}">${stage.chainLabels[key]}</button>`).join("")}</div>
      ${progress.complete ? `<div class="completion-panel"><span>STAGE COMPLETE</span><strong>你已经把代码、模型与证据接成一条链。</strong><p>${state.stage === STAGES.length - 1 ? "Prefix Sum 交互课程已完成；可回到任意阶段修改输入或重放证据。" : "进入下一阶段时，继续先预测，再看数字。"}</p></div>` : ""}`;
  }

  function renderNotebook() {
    const data = currentStage().notebook;
    notebook.innerHTML = `<p>${data.question}</p><div class="notebook-formula">${escapeHtml(data.formula).replace(/\n/g, "<br>")}</div><p>${data.model}</p>`;
    if (state.phase === "evidence") notebook.insertAdjacentHTML("beforeend", `<h3>读图纪律</h3><ul><li>先确认边界与 shape。</li><li>event median 与 profiler duration 不混用。</li><li>ideal payload 不是实际 transaction bytes。</li></ul>`);
    if (state.phase === "explain") notebook.insertAdjacentHTML("beforeend", `<h3>三本账</h3><ul><li>work/depth：执行多少、关键路径多长。</li><li>Roofline：compulsory HBM 下界。</li><li>Red–Blue：中间状态落在哪层存储。</li></ul>`);
  }

  function renderHeader() {
    const stage = currentStage();
    const completeCount = state.progress.filter(item => item.complete).length;
    document.querySelector("#lesson-kicker").textContent = `STAGE ${stage.label} · ${PHASE_LABELS[state.phase]}`;
    document.querySelector("#lesson-title").textContent = stage.title[state.phase];
    document.querySelector("#lesson-summary").textContent = stage.summary;
    document.querySelector("#course-progress").textContent = `${completeCount} / ${STAGES.length} 阶段`;
    document.querySelector("#stage-status").textContent = currentProgress().complete ? "已完成" : "进行中";
    document.querySelectorAll(".stage-button").forEach((button, i) => {
      button.classList.toggle("is-active", i === state.stage);
      button.classList.toggle("is-complete", state.progress[i].complete);
      if (i === state.stage) button.setAttribute("aria-current", "step"); else button.removeAttribute("aria-current");
    });
    document.querySelectorAll("#phase-tabs button").forEach(button => {
      const phase = button.dataset.phase;
      button.setAttribute("aria-selected", String(phase === state.phase));
      button.disabled = !canAccess(phase);
    });
  }

  function updateActions() {
    const progress = currentProgress();
    prevButton.disabled = state.phase === "observe" && state.stage === 0;
    if (state.phase === "observe") nextButton.textContent = "作出预测 →";
    else if (state.phase === "predict") nextButton.textContent = progress.predictionLocked ? "进入改码 →" : "锁定预测 →";
    else if (state.phase === "patch") nextButton.textContent = progress.patchPassed ? "查看证据 →" : "检查修改 →";
    else if (state.phase === "evidence") nextButton.textContent = "重建因果链 →";
    else if (progress.complete && state.stage < STAGES.length - 1) nextButton.textContent = "进入下一阶段 →";
    else if (progress.complete) nextButton.textContent = "课程已完成";
    else nextButton.textContent = "检查因果链";
    nextButton.disabled = state.phase === "predict" && !progress.prediction;
    if (state.phase === "explain" && progress.complete && state.stage === STAGES.length - 1) nextButton.disabled = true;
  }

  function render() {
    clearInterval(playTimer); playTimer = null;
    renderHeader(); renderNotebook(); feedback.textContent = "";
    if (state.phase === "observe") renderObserve();
    else if (state.phase === "predict") renderPredict();
    else if (state.phase === "patch") renderPatch();
    else if (state.phase === "evidence") renderEvidence();
    else renderExplain();
    updateActions(); saveState();
  }

  function goPhase(phase) { if (canAccess(phase)) { state.phase = phase; render(); } }

  function handleNext() {
    const progress = currentProgress();
    if (state.phase === "observe") return goPhase("predict");
    if (state.phase === "predict") {
      if (!progress.prediction) { feedback.textContent = "请先选择一个假设。"; return; }
      progress.predictionLocked = true; state.phase = "patch"; render(); return;
    }
    if (state.phase === "patch") {
      const checks = patchChecks(state.stage, progress.patch);
      if (!checks.every(item => item[0])) {
        const message = `还有 ${checks.filter(item => !item[0]).length} 条不变量未满足。`;
        render(); feedback.textContent = message; return;
      }
      progress.patchPassed = true; state.phase = "evidence"; state.resultGroup = expectedGroup(); render(); return;
    }
    if (state.phase === "evidence") { progress.evidenceSeen = true; state.phase = "explain"; render(); return; }
    const correct = progress.chain.length === currentStage().chain.length && progress.chain.every((key, i) => key === currentStage().chain[i]);
    if (!correct) { feedback.textContent = "因果顺序还不对；从机制变化开始，以实测结果收尾。"; return; }
    progress.complete = true;
    if (state.stage < STAGES.length - 1) { state.stage += 1; state.phase = "observe"; state.resultGroup = expectedGroup(); render(); }
    else render();
  }

  function handlePrevious() {
    if (state.phase !== "observe") { state.phase = previousPhase(state.phase); render(); return; }
    if (state.stage > 0) { state.stage -= 1; state.phase = "explain"; render(); }
  }

  document.addEventListener("click", event => {
    const stageButton = event.target.closest("[data-stage]");
    if (stageButton) { state.stage = Number(stageButton.dataset.stage); state.phase = "observe"; state.resultGroup = expectedGroup(); render(); return; }
    const phaseButton = event.target.closest("[data-phase]");
    if (phaseButton) { goPhase(phaseButton.dataset.phase); return; }
    const languageButton = event.target.closest("[data-language]");
    if (languageButton) { state.language = languageButton.dataset.language; render(); return; }
    const modeButton = event.target.closest("[data-mode]");
    if (modeButton) { state.mode = modeButton.dataset.mode; state.playerSteps[state.stage] = 0; render(); return; }
    const playerButton = event.target.closest("[data-player]");
    if (playerButton) {
      const max = framesForStage().length - 1;
      if (playerButton.dataset.player === "prev") state.playerSteps[state.stage] = Math.max(0, state.playerSteps[state.stage] - 1);
      if (playerButton.dataset.player === "next") state.playerSteps[state.stage] = Math.min(max, state.playerSteps[state.stage] + 1);
      if (playerButton.dataset.player === "play") {
        state.playerSteps[state.stage] = state.playerSteps[state.stage] >= max ? 0 : state.playerSteps[state.stage];
        render();
        playTimer = setInterval(() => {
          const end = framesForStage().length - 1;
          if (state.playerSteps[state.stage] >= end) { clearInterval(playTimer); playTimer = null; return; }
          state.playerSteps[state.stage] += 1; renderObserve(); saveState();
        }, 850);
        return;
      }
      render(); return;
    }
    const choice = event.target.closest("[data-choice]");
    if (choice && !currentProgress().predictionLocked) { currentProgress().prediction = choice.dataset.choice; render(); return; }
    const hint = event.target.closest("#hint-button");
    if (hint) { currentProgress().hintLevel = Math.min(currentStage().hints.length, currentProgress().hintLevel + 1); render(); return; }
    const resultGroup = event.target.closest("[data-result-group]");
    if (resultGroup) { state.resultGroup = resultGroup.dataset.resultGroup; render(); return; }
    const chain = event.target.closest("[data-chain]");
    if (chain) {
      const progress = currentProgress();
      const expected = currentStage().chain[progress.chain.length];
      progress.chain.push(chain.dataset.chain);
      if (chain.dataset.chain !== expected) feedback.textContent = "这个节点暂时接不上前一个原因；可清空后重排。";
      if (progress.chain.length === currentStage().chain.length && progress.chain.every((key, i) => key === currentStage().chain[i])) progress.complete = true;
      render(); return;
    }
    if (event.target.closest("#chain-reset")) { currentProgress().chain = []; currentProgress().complete = false; render(); return; }
    if (event.target.closest("#reset-progress")) { state = freshState(); localStorage.removeItem(STORAGE_KEY); render(); }
  });

  document.addEventListener("input", event => {
    if (event.target.matches("#patch-editor")) { currentProgress().patch = event.target.value; saveState(); return; }
    if (event.target.matches("[data-input-index]")) {
      state.inputs[Number(event.target.dataset.inputIndex)] = safeNumber(event.target.value);
      state.playerSteps[state.stage] = 0; saveState();
    }
  });
  document.addEventListener("change", event => { if (event.target.matches("[data-input-index]")) render(); });
  nextButton.addEventListener("click", handleNext);
  prevButton.addEventListener("click", handlePrevious);
  render();
})();
