(function () {
  "use strict";

  const COVERAGE = {
    measured: ["实测闭环", "代码、正确性与 B300 数据均存在"],
    executable: ["可执行待测", "实现已进入仓库，尚未加入发布数据"],
    partial: ["部分覆盖", "核心机制存在，但题目契约或关键阶段不完整"],
    concept: ["概念补齐", "有系统讲解/模板，尚非独立性能算子"],
    gap: ["真实缺口", "尚无可执行课程，不计为覆盖"]
  };
  const MODULES = [
    ["all", "全部"], ["M0", "访存基础"], ["M1", "Reduce"],
    ["M2", "Scan"], ["M3", "Norm"], ["M4", "RoPE"],
    ["M5", "Attention"], ["M6", "GEMM/GEMV"],
    ["M7", "TopK/Sort"], ["M8", "量化"]
  ];
  const PROBLEMS = [
    {id:"P01",module:"M0",title:"Fused Bias + GELU",coverage:"partial",link:"../operators/01_vector_add/tutorial.html",tags:"memory-bound float4 fusion fast-math",prompt:"给定 X[M,N] 与 bias[N]，怎样判断优化重点是计算、访存指令还是融合？",signature:"void gelu_bias(const float* x, const float* bias, float* y, int M, int N);",check:["写出 ideal bytes 与有效带宽","说明 float4 的对齐和 tail 契约","区分 vector add 已覆盖的搬运机制与尚未实现的 GELU 融合"]},
    {id:"P02",module:"M0",title:"Matrix Transpose",coverage:"measured",link:"../operators/03_transpose/tutorial.html",tags:"coalescing shared bank padding xor swizzle cp.async",prompt:"为什么交换 blockIdx.x/y 能把输入 tile 映射到输出的转置 tile？",signature:"void transpose(const float* in, float* out, int rows, int cols);",check:["分别写出读、写两套边界条件","推导 stride 32/33 的 bank 映射","解释 padding 与 XOR swizzle 的资源差异"]},
    {id:"P03",module:"M1",title:"Reduce Sum 优化链",coverage:"measured",link:"../operators/02_reduce_sum/tutorial.html",tags:"shared shuffle float4 cluster dsmem little-law",prompt:"从串行、shared tree 到 shuffle/cluster，每一步改变了哪个通信层级？",signature:"float reduce_sum(const float* x, int n);",check:["单位元与尾部正确","partial buffer 计入 bytes","少 launch 与全设备并发的取舍"]},
    {id:"P04",module:"M1",title:"warpReduce / blockReduce 模板",coverage:"concept",link:"foundations.html#collectives",tags:"mask shfl_down shfl_xor generic primitive",prompt:"写一个明确说明“哪些 lane 得到有效结果”的 reduce 模板。",signature:"template<class T, class Op> __device__ T block_reduce(T x, Op op, T identity);",check:["参与 mask 与控制流一致","跨 warp 只写 warp partial","调用方知道结果是 lane0-only 还是 broadcast"]},
    {id:"P05",module:"M1",title:"Reduce Max / ArgMax",coverage:"concept",link:"foundations.html#argmax",tags:"identity nan tie-break atomic determinism",prompt:"全负输入、NaN 和相同最大值同时出现时，语义是什么？",signature:"ArgMax argmax(const float* x, int n);",check:["identity 是 -INFINITY","明确 NaN 策略","明确相同值取最小下标并在所有层级保持"]},
    {id:"P06",module:"M2",title:"Prefix Sum / Scan",coverage:"measured",link:"../operators/08_prefix_sum/tutorial.html",tags:"hillis blelloch warp cub decoupled-lookback compaction radix memory-order",prompt:"work-efficient 为什么不保证 latency 更低？device-wide scan 与融合 scatter 又多了什么协议？",signature:"ScanPair block_scan(T x); / inclusive_scan(x,y,n);",check:["区分 inclusive/exclusive 与 partial warp","计算 barrier 与 executed-work","从 flag→scan→scatter 推导 compaction/radix fusion"]},
    {id:"P07",module:"M3",title:"Softmax",coverage:"measured",link:"../operators/04_softmax/tutorial.html",tags:"stable online register float4 cluster",prompt:"safe softmax、online state 与 register residency 分别解决什么问题？",signature:"void softmax(const float* x, float* y, int rows, int cols);",check:["减 max 且处理空 masked tile","(m,d) 合并重缩放正确","数清 global input 读取次数"]},
    {id:"P08",module:"M3",title:"LayerNorm",coverage:"measured",link:"../operators/05_layernorm/tutorial.html",tags:"welford numerical fusion register",prompt:"sum/sumsq、Welford 和寄存器驻留之间怎样取舍？",signature:"void layernorm(const float* x, const float* g, const float* b, float* y, int M, int N);",check:["避免灾难性抵消","epsilon 位于 sqrt 内","统计量累加精度与 I/O dtype 分离"]},
    {id:"P09",module:"M3",title:"Fused Residual RMSNorm",coverage:"measured",link:"../operators/09_rmsnorm/tutorial.html",tags:"rmsnorm residual fp16 half2 register",prompt:"如何让 residual stream 跨规约留在片上，同时保持 FP32 统计量？",signature:"(residual_out, y) = rmsnorm(x + residual, gamma)",check:["只归约平方和，不求均值","同时验证 residual_out 与 y","FP16 I/O、FP32 accumulate"]},
    {id:"P10",module:"M4",title:"RoPE",coverage:"measured",link:"../operators/10_rope/tutorial.html",tags:"rope pairing gqa kv-cache offset sincos half2",prompt:"interleaved 与 split-half 两种配对布局如何避免错读/覆盖？",signature:"void rope(const T* q, const T* k, T* qo, T* ko, positions, ...);",check:["只旋转 Q/K，不动 V","GQA 的 Q/K head 数不同","position 与 KV cache offset 来自显式索引"]},
    {id:"P11",module:"M5",title:"Naive Attention",coverage:"gap",tags:"qk softmax pv causal materialization",prompt:"三段式 attention 的 O(S²) 中间矩阵产生多少 HBM 流量？",signature:"O = softmax(Q @ K.T * scale + mask) @ V",check:["scale=1/sqrt(D)","softmax 沿 key 维","明确 P 矩阵的容量与读写次数"]},
    {id:"P12",module:"M5",title:"FlashAttention",coverage:"gap",tags:"tiling online-softmax causal lse flash",prompt:"分块 online softmax 合并时，m、l 与输出累加器如何共同重缩放？",signature:"flash_attention(Q, K, V, causal) -> O, LSE",check:["corr 同时缩放 l 与 o","全 mask tile 不产生 NaN","LSE=m+log(l)"]},
    {id:"P13",module:"M5",title:"Decode / Paged Attention",coverage:"gap",tags:"decode kv-cache split-k paged gqa",prompt:"batch 很小时，为什么沿 KV 长度 split 才能产生足够 CTA？",signature:"decode_attention(q, kv_cache, block_table, positions) -> o",check:["计算 grid/SM 并行度","split merge 使用 max-rescale","paged 两级索引与尾页边界正确"]},
    {id:"P14",module:"M6",title:"SGEMM / Tensor Core Pipeline",coverage:"measured",link:"../operators/06_gemm/tutorial.html",tags:"tiling register wmma tma umma tmem blackwell",prompt:"shared reuse、register tile、Tensor Core 与异步专门化分别解决哪个供数问题？",signature:"C[M,N] = A[M,K] @ B[K,N]",check:["useful/executed FLOPs 分开","不同精度使用不同 roof","资源账本包含 register/shared/occupancy"]},
    {id:"P15",module:"M6",title:"GEMV / Decode Linear",coverage:"partial",link:"../operators/11_quantization/tutorial.html#dp4a",tags:"gemv warp-row split-k w8a8 dp4a dequant",prompt:"为什么“一线程一行”使同一 warp 的权重读取完全不合并？",signature:"y[M] = Wq[M,K] @ xq[K] × scales",check:["warp 同时读取连续 W 并执行 DP4A","小 M 的 split-K 尚待补齐","量化 scale 在归约后应用"]},
    {id:"P16",module:"M7",title:"Top-K Selection",coverage:"measured",link:"../operators/07_topk/tutorial.html",tags:"topk register radix warp kway dispatch",prompt:"什么时候串行 insertion 会战胜复杂的 warp network？",signature:"topk(x[rows,cols], K=8) -> values, indices",check:["tie-break 全程一致","比较 full sort 与 selection work","用 rows/N/K sweep 选择 threads per row"]},
    {id:"P17",module:"M7",title:"Bitonic / Radix Sort",coverage:"gap",tags:"sort bitonic radix scan stable",prompt:"固定比较网络与 radix split 各自依赖哪些 barrier/scan？",signature:"void sort(float* keys, int n);",check:["非 2 次幂 padding","float 到 ordered uint 变换","每一位 scatter 保持稳定"]},
    {id:"P18",module:"M8",title:"Quantization / Low Precision",coverage:"measured",link:"../operators/11_quantization/tutorial.html",tags:"int8 per-channel dp4a fp8 kv-cache",prompt:"量化误差、字节减少与融合后的端到端收益如何一起验证？",signature:"quantize(x, scale) / dequantize(q, scale)",check:["round-to-nearest 与 clamp","scale 粒度匹配轴","DP4A SASS 与 FP8 KV cache metadata"]}
  ];

  const progressKey = "cuda-kernel-lab.interview-progress.v1";
  const scratchKey = id => `cuda-kernel-lab.scratch.${id}.v1`;
  let progress = JSON.parse(localStorage.getItem(progressKey) || "{}");
  let activeModule = "all";
  let selected = null;
  let query = "";
  const grid = document.querySelector("#problem-grid");
  const detail = document.querySelector("#practice-detail");
  const search = document.querySelector("#problem-search");

  function mastery(id) { return progress[id] || "new"; }
  function saveProgress() { localStorage.setItem(progressKey, JSON.stringify(progress)); }
  function visibleProblems() {
    const q = query.trim().toLowerCase();
    return PROBLEMS.filter(p => (activeModule === "all" || p.module === activeModule) &&
      (!q || `${p.id} ${p.title} ${p.tags} ${p.prompt}`.toLowerCase().includes(q)));
  }
  function renderSummary() {
    const counts = {measured:0, executable:0, partial:0, concept:0, gap:0};
    PROBLEMS.forEach(p => counts[p.coverage]++);
    document.querySelector("#coverage-summary").innerHTML = [
      [counts.measured,"实测"], [counts.executable,"待测"],
      [counts.partial + counts.concept,"部分/概念"], [counts.gap,"缺口"]
    ].map(([n,l]) => `<div class="coverage-stat"><strong>${n}</strong><span>${l}</span></div>`).join("");
  }
  function renderFilters() {
    document.querySelector("#module-filter").innerHTML = MODULES.map(([id,label]) => {
      const count = id === "all" ? PROBLEMS.length : PROBLEMS.filter(p => p.module === id).length;
      return `<button type="button" data-module="${id}" class="${id===activeModule?"is-active":""}"><span>${label}</span><b>${count}</b></button>`;
    }).join("");
  }
  function renderGrid() {
    const list = visibleProblems();
    grid.innerHTML = list.length ? list.map(p => {
      const [coverageLabel] = COVERAGE[p.coverage];
      const state = mastery(p.id);
      const stateLabel = {new:"未开始",learning:"学习中",mastered:"已掌握"}[state];
      return `<article class="problem-card ${selected===p.id?"is-selected":""}" tabindex="0" data-id="${p.id}">
        <div class="problem-meta"><span>${p.id} · ${p.module}</span><span>★${p.coverage==="gap"?"?":p.coverage==="measured"?"3":"2"}</span></div>
        <h3>${p.title}</h3><p>${p.prompt}</p>
        <footer><span class="coverage-badge ${p.coverage}" title="${COVERAGE[p.coverage][1]}">${coverageLabel}</span><span class="mastery-dot ${state}">${stateLabel}</span></footer>
      </article>`;
    }).join("") : '<div class="empty-state">没有匹配的题目。</div>';
  }
  function renderDetail(id) {
    const p = PROBLEMS.find(x => x.id === id);
    if (!p) return;
    selected = id;
    const state = mastery(id);
    const nextLabel = {new:"标记为学习中",learning:"标记为已掌握",mastered:"重置为未开始"}[state];
    const [coverageLabel,coverageDescription] = COVERAGE[p.coverage];
    detail.hidden = false;
    detail.innerHTML = `<div class="detail-head"><div><span class="coverage-badge ${p.coverage}">${coverageLabel}</span><h2>${p.id} · ${p.title}</h2><p>${coverageDescription}</p></div><button class="mastery-button" id="cycle-mastery" type="button">${nextLabel}</button></div>
      <div class="detail-grid"><section class="detail-panel"><h3>练习题</h3><p>${p.prompt}</p><div class="signature">${p.signature}</div>${p.link?`<p><a href="${p.link}">进入对应课程 →</a></p>`:"<p><span class=\"coverage-badge gap\">尚无可执行课程</span></p>"}<button class="reveal-button" id="reveal-answer" type="button">显示检查清单</button><div class="answer-box" id="answer-box"><ul>${p.check.map(x=>`<li>${x}</li>`).join("")}</ul></div></section>
      <section class="detail-panel"><h3>本地草稿</h3><textarea class="scratchpad" id="scratchpad" spellcheck="false" placeholder="先写地址映射、同步点、单位元和边界，再补 kernel…"></textarea><div class="scratch-meta"><span>仅保存在当前浏览器</span><span id="scratch-status">自动保存</span></div></section></div>`;
    const pad = detail.querySelector("#scratchpad");
    pad.value = localStorage.getItem(scratchKey(id)) || `${p.signature}\n\n// 1. contract / boundary\n// 2. byte & work ledger\n// 3. kernel mapping\n`;
    pad.addEventListener("input", () => {
      localStorage.setItem(scratchKey(id), pad.value);
      detail.querySelector("#scratch-status").textContent = "已保存";
    });
    detail.querySelector("#reveal-answer").addEventListener("click", e => {
      detail.querySelector("#answer-box").classList.toggle("is-visible");
      e.currentTarget.textContent = detail.querySelector("#answer-box").classList.contains("is-visible") ? "隐藏检查清单" : "显示检查清单";
    });
    detail.querySelector("#cycle-mastery").addEventListener("click", () => {
      progress[id] = state === "new" ? "learning" : state === "learning" ? "mastered" : "new";
      saveProgress(); renderGrid(); renderDetail(id);
    });
    renderGrid();
    detail.scrollIntoView({behavior:"smooth", block:"start"});
  }

  document.querySelector("#module-filter").addEventListener("click", e => {
    const button = e.target.closest("button[data-module]"); if (!button) return;
    activeModule = button.dataset.module; renderFilters(); renderGrid();
  });
  grid.addEventListener("click", e => { const card=e.target.closest("[data-id]"); if(card) renderDetail(card.dataset.id); });
  grid.addEventListener("keydown", e => { if((e.key==="Enter"||e.key===" ")&&e.target.dataset.id){e.preventDefault();renderDetail(e.target.dataset.id);} });
  search.addEventListener("input", () => { query=search.value; renderGrid(); });
  document.addEventListener("keydown", e => { if(e.key==="/" && document.activeElement.tagName!=="TEXTAREA"){e.preventDefault();search.focus();} });
  document.querySelector("#random-problem").addEventListener("click", () => {
    const candidates = visibleProblems().filter(p => mastery(p.id)!=="mastered");
    const pool = candidates.length ? candidates : visibleProblems();
    if(pool.length) renderDetail(pool[Math.floor(Math.random()*pool.length)].id);
  });

  let remaining = 30 * 60, running = false, timerId = null;
  const timerValue = document.querySelector("#timer-value");
  const timerToggle = document.querySelector("#timer-toggle");
  function paintTimer(){ const m=Math.floor(remaining/60),s=remaining%60;timerValue.textContent=`${String(m).padStart(2,"0")}:${String(s).padStart(2,"0")}`; }
  function stopTimer(){ running=false; clearInterval(timerId); timerId=null; timerToggle.textContent="开始"; }
  timerToggle.addEventListener("click",()=>{ if(running){stopTimer();return;} running=true;timerToggle.textContent="暂停";timerId=setInterval(()=>{remaining=Math.max(0,remaining-1);paintTimer();if(!remaining)stopTimer();},1000); });
  document.querySelector("#timer-reset").addEventListener("click",()=>{stopTimer();remaining=30*60;paintTimer();});

  renderSummary(); renderFilters(); renderGrid(); paintTimer();
})();
