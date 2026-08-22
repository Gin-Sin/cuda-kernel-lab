(function () {
  const data = window.KERNEL_LAB_DATA || { records: [] };
  const tbody = document.querySelector("#results-body");
  if (tbody) {
    if (!data.records.length) {
      tbody.innerHTML = '<tr><td colspan="6">尚未载入实测数据；运行 <code>tools/run_all.py</code> 后生成。</td></tr>';
    } else {
      tbody.innerHTML = data.records.map(r => `<tr><td>${r.op}</td><td><code>${r.stage}</code></td><td>${r.median_ms.toFixed(4)}</td><td>${r.p10_ms.toFixed(4)}–${r.p90_ms.toFixed(4)}</td><td>${r.ideal_payload_gbps.toFixed(1)}</td><td>${r.valid ? "✓" : "✗"}</td></tr>`).join("");
    }
  }

  const canvas = document.querySelector("#roofline");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(600, rect.width) * dpr;
  canvas.height = 360 * dpr;
  ctx.scale(dpr, dpr);
  const w = canvas.width / dpr, h = canvas.height / dpr;
  const pad = { l: 58, r: 20, t: 25, b: 45 };
  const calib = data.calibration || { hbm_gbps: 3000, compute_tflops: 60 };
  const xMin = -2, xMax = 4, yMin = -3, yMax = 2.3;
  const sx = x => pad.l + (Math.log10(x) - xMin) / (xMax - xMin) * (w - pad.l - pad.r);
  const sy = y => h - pad.b - (Math.log10(y) - yMin) / (yMax - yMin) * (h - pad.t - pad.b);
  ctx.strokeStyle = "#253436"; ctx.fillStyle = "#81938f"; ctx.font = "11px monospace";
  for (let e = xMin; e <= xMax; ++e) { const x = sx(10 ** e); ctx.beginPath(); ctx.moveTo(x,pad.t); ctx.lineTo(x,h-pad.b); ctx.stroke(); ctx.fillText(`1e${e}`,x-12,h-22); }
  for (let e = yMin; e <= yMax; ++e) { const y = sy(10 ** e); ctx.beginPath(); ctx.moveTo(pad.l,y); ctx.lineTo(w-pad.r,y); ctx.stroke(); ctx.fillText(`1e${e}`,7,y+4); }
  const bw = calib.hbm_gbps / 1000;
  const comp = calib.compute_tflops;
  ctx.strokeStyle = "#55e6d1"; ctx.lineWidth = 2.2; ctx.beginPath();
  for (let i=0;i<=160;i++) { const ai=10**(xMin+(xMax-xMin)*i/160); const p=Math.min(comp,ai*bw); const x=sx(ai),y=sy(p); i?ctx.lineTo(x,y):ctx.moveTo(x,y); } ctx.stroke();
  ctx.fillStyle="#55e6d1"; ctx.fillText(data.calibration ? "calibrated roof" : "示意 roof（待校准）", w-170, 18);
  const colors = { vector_add:"#9cff57", reduce_sum:"#ffc857", transpose:"#ff6b6b", softmax:"#8ab4ff", layernorm:"#d8a7ff", gemm:"#55e6d1" };
  data.records.forEach(r => { if (!(r.ideal_ai > 0 && r.useful_tflops > 0)) return; const x=sx(r.ideal_ai),y=sy(r.useful_tflops); ctx.fillStyle=colors[r.op]||"white"; ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill(); });
  ctx.fillStyle="#9eb0aa"; ctx.fillText("Arithmetic intensity [FLOP/byte]", w/2-110,h-6); ctx.save();ctx.translate(13,h/2+60);ctx.rotate(-Math.PI/2);ctx.fillText("Useful throughput [TFLOP/s]",0,0);ctx.restore();
})();

