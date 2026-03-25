const { useState } = React;

// ─── Utility helpers ───
const round = (v, d = 4) => Math.round(v * 10 ** d) / 10 ** d;
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const ss = a => { const m = mean(a); return a.reduce((s, v) => s + (v - m) ** 2, 0); };
const variance = a => a.length > 1 ? ss(a) / (a.length - 1) : 0;
const std = a => Math.sqrt(variance(a));
const sum = a => a.reduce((s, v) => s + v, 0);

// ─── Statistical distributions ───
const normalCDF = x => { const t = 1 / (1 + 0.2316419 * Math.abs(x)); const d = 0.3989422804 * Math.exp(-x * x / 2); const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return x > 0 ? 1 - p : p; };
const normalQuantile = p => { if (p <= 0) return -Infinity; if (p >= 1) return Infinity; const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239e0]; const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1]; const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0, -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0]; const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0, 3.754408661907416e0]; const pLow = 0.02425, pHigh = 1 - pLow; let q, r; if (p < pLow) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); } else if (p <= pHigh) { q = p - 0.5; r = q*q; return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1); } else { q = Math.sqrt(-2 * Math.log(1-p)); return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); } };

const betaIncomplete = (x, a, b) => { if (x <= 0) return 0; if (x >= 1) return 1; const maxIter = 200; const eps = 1e-10; let front = Math.exp(a * Math.log(x) + b * Math.log(1 - x) - Math.log(a) - (function lbeta(a, b) { return math.log(math.gamma(a)) + math.log(math.gamma(b)) - math.log(math.gamma(a + b)); })(a, b)); let f = 1, c2 = 1, d2 = 1; for (let i = 0; i <= maxIter; i++) { let m = i, num; if (i === 0) num = 1; else if (i % 2 === 0) { m = i / 2; num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)); } else { m = (i - 1) / 2; num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)); } d2 = 1 + num * d2; if (Math.abs(d2) < 1e-30) d2 = 1e-30; c2 = 1 + num / c2; if (Math.abs(c2) < 1e-30) c2 = 1e-30; d2 = 1 / d2; let delta = c2 * d2; f *= delta; if (Math.abs(delta - 1) < eps) break; } return front * (f - 1) / a; };
const fCDF = (x, d1, d2) => { if (x <= 0) return 0; const v = d1 * x / (d1 * x + d2); return betaIncomplete(v, d1 / 2, d2 / 2); };
const tCDF = (t, df) => { const x = df / (df + t * t); return t >= 0 ? 1 - 0.5 * betaIncomplete(x, df / 2, 0.5) : 0.5 * betaIncomplete(x, df / 2, 0.5); };

// ─── Design generators ───
function fullFactorial(factors) {
  const levels = factors.map(f => f.levels);
  const n = levels.reduce((a, b) => a * b, 1);
  const runs = [];
  for (let i = 0; i < n; i++) {
    const row = {}; let idx = i;
    for (let j = factors.length - 1; j >= 0; j--) {
      const lv = levels[j];
      const li = idx % lv;
      idx = Math.floor(idx / lv);
      const lo = factors[j].low, hi = factors[j].high;
      row[factors[j].name] = lv === 2 ? (li === 0 ? lo : hi) : round(lo + li * (hi - lo) / (lv - 1), 3);
    }
    runs.push(row);
  }
  return runs;
}

function fractionalFactorial(factors) {
  const k = factors.length;
  if (k < 3) return fullFactorial(factors);
  const p = Math.max(1, k - 3);
  const baseK = k - p;
  const baseN = 2 ** baseK;
  const runs = [];
  for (let i = 0; i < baseN; i++) {
    const coded = [];
    for (let j = 0; j < baseK; j++) coded.push(((i >> (baseK - 1 - j)) & 1) === 0 ? -1 : 1);
    for (let j = 0; j < p; j++) {
      let gen = 1;
      for (let m = 0; m < baseK; m++) gen *= coded[m] * ((j + m) % 2 === 0 ? 1 : -1);
      if (gen === 0) gen = coded[0];
      coded.push(gen);
    }
    const row = {};
    factors.forEach((f, fi) => { row[f.name] = coded[fi] === -1 ? f.low : f.high; });
    runs.push(row);
  }
  return runs;
}

function plackettBurman(factors) {
  const k = factors.length;
  let N = k + 1; if (N % 4 !== 0) N = Math.ceil(N / 4) * 4;
  const generators = { 8: [1,1,1,-1,1,-1,-1], 12: [1,1,-1,1,1,1,-1,-1,-1,1,-1], 16: [1,1,1,1,-1,1,-1,1,1,-1,-1,1,-1,-1,-1], 20: [1,1,-1,-1,1,1,1,1,-1,1,-1,1,-1,-1,-1,-1,1,1,-1], 24: [1,1,1,1,1,-1,1,-1,1,1,-1,-1,1,1,-1,-1,1,-1,1,-1,-1,-1,-1] };
  const gen = generators[N] || generators[8];
  const runs = [];
  for (let i = 0; i < N - 1; i++) {
    const row = {};
    factors.forEach((f, fi) => { const ci = (fi + i) % gen.length; row[f.name] = gen[ci] === -1 ? f.low : f.high; });
    runs.push(row);
  }
  const lastRow = {}; factors.forEach(f => { lastRow[f.name] = f.low; }); runs.push(lastRow);
  return runs;
}

function boxBehnken(factors) {
  const k = factors.length;
  if (k < 3) return fullFactorial(factors);
  const runs = [];
  const mid = f => round((f.low + f.high) / 2, 3);
  for (let i = 0; i < k - 1; i++) {
    for (let j = i + 1; j < k; j++) {
      for (const li of [-1, 1]) {
        for (const lj of [-1, 1]) {
          const row = {};
          factors.forEach((f, fi) => {
            if (fi === i) row[f.name] = li === -1 ? f.low : f.high;
            else if (fi === j) row[f.name] = lj === -1 ? f.low : f.high;
            else row[f.name] = mid(f);
          });
          runs.push(row);
        }
      }
    }
  }
  for (let c = 0; c < 3; c++) {
    const row = {}; factors.forEach(f => { row[f.name] = mid(f); }); runs.push(row);
  }
  return runs;
}

function centralComposite(factors) {
  const k = factors.length;
  const alpha = round(Math.pow(2 ** k, 0.25), 3);
  const runs = [];
  const mid = f => round((f.low + f.high) / 2, 3);
  const halfR = f => (f.high - f.low) / 2;
  const n = 2 ** k;
  for (let i = 0; i < n; i++) {
    const row = {};
    factors.forEach((f, fi) => { row[f.name] = ((i >> fi) & 1) === 0 ? f.low : f.high; });
    runs.push(row);
  }
  factors.forEach((f, fi) => {
    for (const sign of [-1, 1]) {
      const row = {};
      factors.forEach((g, gi) => {
        if (gi === fi) row[g.name] = round(mid(g) + sign * alpha * halfR(g), 3);
        else row[g.name] = mid(g);
      });
      runs.push(row);
    }
  });
  for (let c = 0; c < 5; c++) { const row = {}; factors.forEach(f => { row[f.name] = mid(f); }); runs.push(row); }
  return runs;
}

function latinHypercube(factors, n = 20) {
  const runs = [];
  const perms = factors.map(() => { const a = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; });
  for (let i = 0; i < n; i++) {
    const row = {};
    factors.forEach((f, fi) => { row[f.name] = round(f.low + (perms[fi][i] + Math.random()) / n * (f.high - f.low), 3); });
    runs.push(row);
  }
  return runs;
}

const DESIGN_TYPES = [
  { id: "full", name: "Full Factorial", gen: fullFactorial, desc: "All combinations of factor levels. Best for 2-4 factors." },
  { id: "frac", name: "Fractional Factorial", gen: fractionalFactorial, desc: "Subset of full factorial. Efficient screening for many factors." },
  { id: "pb", name: "Plackett-Burman", gen: plackettBurman, desc: "Screening design for identifying significant factors efficiently." },
  { id: "bb", name: "Box-Behnken", gen: boxBehnken, desc: "Response surface design. No extreme corners. Requires 3+ factors." },
  { id: "ccd", name: "Central Composite (CCD)", gen: centralComposite, desc: "Response surface with axial + center points. Best for optimization." },
  { id: "lhs", name: "Latin Hypercube", gen: latinHypercube, desc: "Space-filling sampling. Good for computer experiments." },
];

// ─── Statistical analysis ───
function performANOVA(factors, runs, responses) {
  const n = responses.length;
  if (n < 3) return null;
  const grandMean = mean(responses);
  const fNames = factors.map(f => f.name);
  const k = fNames.length;

  const terms = [{ name: "Intercept", cols: () => 1 }];
  fNames.forEach((fn, i) => terms.push({ name: fn, cols: (row) => { const f = factors[i]; const m = (f.high + f.low) / 2; const r = (f.high - f.low) / 2 || 1; return (row[fn] - m) / r; } }));
  if (k >= 2) {
    for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) {
      const fi = factors[i], fj = factors[j];
      terms.push({ name: fNames[i] + "\u00D7" + fNames[j], cols: (row) => {
        const mi = (fi.high + fi.low) / 2, ri = (fi.high - fi.low) / 2 || 1;
        const mj = (fj.high + fj.low) / 2, rj = (fj.high - fj.low) / 2 || 1;
        return ((row[fNames[i]] - mi) / ri) * ((row[fNames[j]] - mj) / rj);
      }});
    }
  }

  const X = runs.map(row => terms.map(t => t.cols(row)));
  const y = responses;

  try {
    const Xt = math.transpose(X);
    const XtX = math.multiply(Xt, X);
    const XtXinv = math.inv(XtX);
    const Xty = math.multiply(Xt, y);
    const beta = math.multiply(XtXinv, Xty);
    const yHat = math.multiply(X, beta);
    const residuals = y.map((yi, i) => yi - yHat[i]);
    const SSR = sum(yHat.map(yh => (yh - grandMean) ** 2));
    const SSE = sum(residuals.map(r => r * r));
    const SST = sum(y.map(yi => (yi - grandMean) ** 2));
    const dfR = terms.length - 1;
    const dfE = Math.max(1, n - terms.length);
    const dfT = n - 1;
    const MSR = SSR / dfR;
    const MSE = SSE / dfE;
    const Fstat = MSE > 0 ? MSR / MSE : 0;
    const pValue = MSE > 0 ? 1 - fCDF(Fstat, dfR, dfE) : 1;
    const R2 = SST > 0 ? 1 - SSE / SST : 0;
    const adjR2 = SST > 0 && dfE > 0 ? 1 - (SSE / dfE) / (SST / dfT) : 0;

    const se = Math.sqrt(MSE);
    const coefficients = terms.map((t, i) => {
      const seBeta = Math.sqrt(Math.abs(XtXinv[i]?.[i] ?? 0) * MSE);
      const tStat = seBeta > 0 ? beta[i] / seBeta : 0;
      const pVal = dfE > 0 ? 2 * (1 - tCDF(Math.abs(tStat), dfE)) : 1;
      return { name: t.name, coeff: round(beta[i]), se: round(seBeta), t: round(tStat, 3), p: round(pVal, 5) };
    });

    const termSS = coefficients.slice(1).map(c => ({
      name: c.name, SS: round(c.t ** 2 * MSE), df: 1, MS: round(c.t ** 2 * MSE),
      F: round(c.t ** 2), p: c.p, pct: SST > 0 ? round(c.t ** 2 * MSE / SST * 100, 2) : 0
    }));

    return {
      coefficients, termSS,
      anova: { SSR: round(SSR), SSE: round(SSE), SST: round(SST), dfR, dfE, dfT, MSR: round(MSR), MSE: round(MSE), F: round(Fstat, 3), p: round(pValue, 5) },
      R2: round(R2, 4), adjR2: round(adjR2, 4), se: round(se),
      residuals: residuals.map(r => round(r)),
      yHat: yHat.map(v => round(v)),
      effects: coefficients.slice(1).map(c => ({ name: c.name, effect: round(2 * c.coeff), absEffect: round(Math.abs(2 * c.coeff)) })).sort((a, b) => b.absEffect - a.absEffect)
    };
  } catch (e) {
    return { error: "Matrix is singular. Design may be saturated or collinear. Try adding more runs or reducing terms." };
  }
}

// ─── Chart Components ───
const COLORS = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#06b6d4", "#f97316"];

function BarChart({ data, labelKey, valueKey, title, height = 220, color = COLORS[0], showValues = true }) {
  if (!data?.length) return null;
  const maxVal = Math.max(...data.map(d => Math.abs(d[valueKey]))) || 1;
  const barW = Math.min(40, Math.max(16, (500 / data.length) - 8));
  const chartW = data.length * (barW + 8) + 60;
  return React.createElement("div", { className: "mb-4" },
    title && React.createElement("div", { className: "text-sm font-semibold mb-2" }, title),
    React.createElement("div", { className: "overflow-x-auto" },
      React.createElement("svg", { width: Math.max(chartW, 300), height: height + 60, className: "block" },
        React.createElement("line", { x1: 50, y1: 20, x2: 50, y2: height + 10, stroke: "#d1d5db", strokeWidth: 1 }),
        React.createElement("line", { x1: 50, y1: height + 10, x2: chartW, y2: height + 10, stroke: "#d1d5db", strokeWidth: 1 }),
        data.map((d, i) => {
          const val = d[valueKey];
          const h = (Math.abs(val) / maxVal) * (height - 30);
          const x = 60 + i * (barW + 8);
          const y = val >= 0 ? height + 10 - h : height + 10;
          return React.createElement("g", { key: i },
            React.createElement("rect", { x, y, width: barW, height: h, fill: val >= 0 ? color : "#ef4444", rx: 2, opacity: 0.85 }),
            showValues && React.createElement("text", { x: x + barW / 2, y: y - 4, textAnchor: "middle", fontSize: 9, fill: "#6b7280" }, round(val, 2)),
            React.createElement("text", { x: x + barW / 2, y: height + 24, textAnchor: "middle", fontSize: 8, fill: "#6b7280", transform: "rotate(-30 " + (x + barW / 2) + " " + (height + 24) + ")" }, String(d[labelKey]).slice(0, 12))
          );
        })
      )
    )
  );
}

function ScatterPlot({ xData, yData, title, xLabel, yLabel, height = 220, lineData }) {
  if (!xData?.length) return null;
  const w = 360, pad = 50;
  const xMin = Math.min(...xData), xMax = Math.max(...xData), yMin = Math.min(...yData), yMax = Math.max(...yData);
  const xR = xMax - xMin || 1, yR = yMax - yMin || 1;
  const sx = v => pad + (v - xMin) / xR * (w - pad - 20);
  const sy = v => height - pad + 10 - (v - yMin) / yR * (height - pad - 10);
  return React.createElement("div", { className: "mb-4" },
    title && React.createElement("div", { className: "text-sm font-semibold mb-2" }, title),
    React.createElement("svg", { width: w, height: height + 10, className: "block" },
      React.createElement("line", { x1: pad, y1: 10, x2: pad, y2: height - pad + 10, stroke: "#d1d5db" }),
      React.createElement("line", { x1: pad, y1: height - pad + 10, x2: w - 10, y2: height - pad + 10, stroke: "#d1d5db" }),
      lineData && React.createElement("polyline", { fill: "none", stroke: "#3b82f6", strokeWidth: 1.5, strokeDasharray: "4", points: lineData.map(function(p) { return sx(p[0]) + "," + sy(p[1]); }).join(" ") }),
      xData.map((x, i) => React.createElement("circle", { key: i, cx: sx(x), cy: sy(yData[i]), r: 3.5, fill: "#3b82f6", opacity: 0.7 })),
      React.createElement("text", { x: w / 2, y: height + 6, textAnchor: "middle", fontSize: 10, fill: "#6b7280" }, xLabel),
      React.createElement("text", { x: 12, y: height / 2, textAnchor: "middle", fontSize: 10, fill: "#6b7280", transform: "rotate(-90 12 " + (height / 2) + ")" }, yLabel)
    )
  );
}

// ─── Main App ───
const TABS = ["Design", "Data Entry", "Analysis", "Diagnostics"];

function DoEApp() {
  const [tab, setTab] = useState(0);
  const [designType, setDesignType] = useState("full");
  const [factors, setFactors] = useState([
    { name: "Temperature", low: 150, high: 200, levels: 2 },
    { name: "Pressure", low: 1, high: 5, levels: 2 },
    { name: "Time", low: 10, high: 30, levels: 2 },
  ]);
  const [runs, setRuns] = useState([]);
  const [responses, setResponses] = useState([]);
  const [respName, setRespName] = useState("Yield");
  const [lhsN, setLhsN] = useState(20);
  const [analysis, setAnalysis] = useState(null);
  const [alpha, setAlpha] = useState(0.05);

  const addFactor = () => setFactors([...factors, { name: "Factor" + (factors.length + 1), low: 0, high: 1, levels: 2 }]);
  const removeFactor = i => { if (factors.length > 1) setFactors(factors.filter((_, j) => j !== i)); };
  const updateFactor = (i, key, val) => { const f = [...factors]; f[i] = { ...f[i], [key]: key === "name" ? val : Number(val) }; setFactors(f); };

  const generateDesign = () => {
    const dt = DESIGN_TYPES.find(d => d.id === designType);
    const r = designType === "lhs" ? dt.gen(factors, lhsN) : dt.gen(factors);
    setRuns(r);
    setResponses(new Array(r.length).fill(""));
    setAnalysis(null);
    setTab(1);
  };

  const runAnalysis = () => {
    const numResp = responses.map(Number).filter(v => !isNaN(v));
    if (numResp.length !== runs.length) { alert("Please fill all response values with numbers."); return; }
    const res = performANOVA(factors, runs, numResp);
    setAnalysis(res);
    setTab(2);
  };

  const fillRandom = () => setResponses(runs.map(() => String(round(50 + Math.random() * 50, 2))));

  const exportCSV = () => {
    if (!runs.length) return;
    const fNames = factors.map(f => f.name);
    let csv = [...fNames, respName].join(",") + "\n";
    runs.forEach((r, i) => { csv += fNames.map(fn => r[fn]).join(",") + "," + (responses[i] || "") + "\n"; });
    const blob = new Blob([csv], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "doe_design.csv"; a.click();
  };

  // Helper to create elements more concisely
  const h = React.createElement;

  return h("div", { className: "min-h-screen bg-gray-50 text-gray-800", style: { fontFamily: "'Inter', system-ui, sans-serif" } },
    // Header
    h("div", { className: "bg-gradient-to-r from-blue-700 via-blue-600 to-indigo-600 text-white px-6 py-5 shadow-lg" },
      h("h1", { className: "text-2xl font-bold tracking-tight" }, "Design of Experiments Suite"),
      h("p", { className: "text-blue-100 text-sm mt-1" }, "Design, analyze, and optimize experiments with statistical rigor")
    ),

    // Tab nav
    h("div", { className: "flex border-b bg-white shadow-sm sticky top-0 z-10" },
      TABS.map((t, i) => h("button", {
        key: t, onClick: () => setTab(i),
        className: "px-5 py-3 text-sm font-medium transition-all " + (tab === i ? "border-b-2 border-blue-600 text-blue-700 bg-blue-50" : "text-gray-500 hover:text-gray-700 hover:bg-gray-50"),
        disabled: i > 0 && !runs.length
      }, t))
    ),

    h("div", { className: "max-w-6xl mx-auto p-4 md:p-6" },

      // ─── DESIGN TAB ───
      tab === 0 && h("div", null,
        h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
          h("h2", { className: "text-lg font-bold mb-3" }, "Select Design Type"),
          h("div", { className: "grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3" },
            DESIGN_TYPES.map(dt => h("button", {
              key: dt.id, onClick: () => setDesignType(dt.id),
              className: "text-left p-3 rounded-lg border-2 transition-all " + (designType === dt.id ? "border-blue-500 bg-blue-50 shadow" : "border-gray-200 hover:border-blue-300")
            },
              h("div", { className: "font-semibold text-sm" }, dt.name),
              h("div", { className: "text-xs text-gray-500 mt-1" }, dt.desc)
            ))
          ),
          designType === "lhs" && h("div", { className: "mt-3 flex items-center gap-2" },
            h("label", { className: "text-sm font-medium" }, "Number of samples:"),
            h("input", { type: "number", min: 5, max: 200, value: lhsN, onChange: e => setLhsN(Number(e.target.value)), className: "w-20 border rounded px-2 py-1 text-sm" })
          )
        ),

        h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
          h("div", { className: "flex items-center justify-between mb-3" },
            h("h2", { className: "text-lg font-bold" }, "Define Factors"),
            h("button", { onClick: addFactor, className: "bg-blue-600 text-white text-sm px-3 py-1.5 rounded-lg hover:bg-blue-700 transition" }, "+ Add Factor")
          ),
          h("div", { className: "overflow-x-auto" },
            h("table", { className: "w-full text-sm" },
              h("thead", null, h("tr", { className: "text-left text-gray-500 border-b" },
                h("th", { className: "pb-2 pr-2" }, "Name"), h("th", { className: "pb-2 pr-2" }, "Low"), h("th", { className: "pb-2 pr-2" }, "High"),
                designType === "full" && h("th", { className: "pb-2 pr-2" }, "Levels"),
                h("th", { className: "pb-2 w-8" })
              )),
              h("tbody", null,
                factors.map((f, i) => h("tr", { key: i, className: "border-b border-gray-100" },
                  h("td", { className: "py-2 pr-2" }, h("input", { value: f.name, onChange: e => updateFactor(i, "name", e.target.value), className: "border rounded px-2 py-1 w-full" })),
                  h("td", { className: "py-2 pr-2" }, h("input", { type: "number", value: f.low, onChange: e => updateFactor(i, "low", e.target.value), className: "border rounded px-2 py-1 w-20" })),
                  h("td", { className: "py-2 pr-2" }, h("input", { type: "number", value: f.high, onChange: e => updateFactor(i, "high", e.target.value), className: "border rounded px-2 py-1 w-20" })),
                  designType === "full" && h("td", { className: "py-2 pr-2" }, h("input", { type: "number", min: 2, max: 5, value: f.levels, onChange: e => updateFactor(i, "levels", e.target.value), className: "border rounded px-2 py-1 w-16" })),
                  h("td", { className: "py-2" }, h("button", { onClick: () => removeFactor(i), className: "text-red-400 hover:text-red-600 text-lg" }, "\u00D7"))
                ))
              )
            )
          )
        ),

        h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
          h("h2", { className: "text-lg font-bold mb-2" }, "Response Variable"),
          h("input", { value: respName, onChange: e => setRespName(e.target.value), className: "border rounded px-3 py-1.5 text-sm w-48", placeholder: "e.g. Yield" })
        ),

        h("button", { onClick: generateDesign, className: "bg-blue-600 text-white px-6 py-2.5 rounded-xl font-semibold hover:bg-blue-700 shadow-lg transition text-sm" },
          "Generate Design \u2192" + (designType === "lhs" ? " " + lhsN + " runs" : ""))
      ),

      // ─── DATA ENTRY TAB ───
      tab === 1 && runs.length > 0 && h("div", null,
        h("section", { className: "bg-white rounded-xl shadow p-5" },
          h("div", { className: "flex items-center justify-between mb-3 flex-wrap gap-2" },
            h("h2", { className: "text-lg font-bold" }, "Experimental Matrix (" + runs.length + " runs)"),
            h("div", { className: "flex gap-2" },
              h("button", { onClick: fillRandom, className: "text-xs bg-amber-100 text-amber-700 px-3 py-1.5 rounded-lg hover:bg-amber-200 transition font-medium" }, "Fill Random (demo)"),
              h("button", { onClick: exportCSV, className: "text-xs bg-gray-100 text-gray-600 px-3 py-1.5 rounded-lg hover:bg-gray-200 transition font-medium" }, "Export CSV")
            )
          ),
          h("div", { className: "overflow-x-auto" },
            h("table", { className: "w-full text-sm" },
              h("thead", null, h("tr", { className: "text-left text-gray-500 border-b bg-gray-50" },
                h("th", { className: "px-2 py-2 font-semibold" }, "#"),
                factors.map(f => h("th", { key: f.name, className: "px-2 py-2 font-semibold" }, f.name)),
                h("th", { className: "px-2 py-2 font-semibold text-blue-700" }, respName)
              )),
              h("tbody", null,
                runs.map((r, i) => h("tr", { key: i, className: "border-b border-gray-50 " + (i % 2 ? "bg-gray-50" : "") },
                  h("td", { className: "px-2 py-1.5 text-gray-400 font-mono text-xs" }, i + 1),
                  factors.map(f => h("td", { key: f.name, className: "px-2 py-1.5 font-mono text-xs" }, r[f.name])),
                  h("td", { className: "px-2 py-1.5" },
                    h("input", { type: "number", value: responses[i], onChange: e => { const n = [...responses]; n[i] = e.target.value; setResponses(n); },
                      className: "border border-blue-200 rounded px-2 py-1 w-24 text-xs focus:ring-2 focus:ring-blue-300 outline-none", placeholder: "value" })
                  )
                ))
              )
            )
          ),
          h("button", { onClick: runAnalysis, className: "mt-4 bg-green-600 text-white px-6 py-2.5 rounded-xl font-semibold hover:bg-green-700 shadow-lg transition text-sm" }, "Run Analysis \u2192")
        )
      ),

      // ─── ANALYSIS TAB ───
      tab === 2 && analysis && h("div", null,
        analysis.error
          ? h("div", { className: "bg-red-50 border border-red-200 rounded-xl p-5 text-red-700" }, analysis.error)
          : h("div", null,
            // Summary cards
            h("div", { className: "grid grid-cols-2 sm:grid-cols-4 gap-3 mb-5" },
              [
                { label: "R\u00B2", value: analysis.R2, color: analysis.R2 > 0.8 ? "text-green-600" : "text-amber-600" },
                { label: "Adj R\u00B2", value: analysis.adjR2, color: analysis.adjR2 > 0.75 ? "text-green-600" : "text-amber-600" },
                { label: "F-statistic", value: analysis.anova.F, color: "text-blue-600" },
                { label: "Model p-value", value: analysis.anova.p < 0.001 ? "<0.001" : analysis.anova.p, color: analysis.anova.p < alpha ? "text-green-600" : "text-red-600" },
              ].map(c => h("div", { key: c.label, className: "bg-white rounded-xl shadow p-4 text-center" },
                h("div", { className: "text-xs text-gray-500 mb-1" }, c.label),
                h("div", { className: "text-xl font-bold " + c.color }, c.value)
              ))
            ),

            // ANOVA table
            h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
              h("h3", { className: "font-bold mb-3" }, "ANOVA Table"),
              h("div", { className: "overflow-x-auto" },
                h("table", { className: "w-full text-xs" },
                  h("thead", null, h("tr", { className: "text-left border-b text-gray-500" },
                    ["Source", "SS", "df", "MS", "F", "p-value"].map(hd => h("th", { key: hd, className: "p-2" }, hd))
                  )),
                  h("tbody", null,
                    h("tr", { className: "border-b" }, h("td", { className: "p-2 font-medium" }, "Model"), h("td", { className: "p-2" }, analysis.anova.SSR), h("td", { className: "p-2" }, analysis.anova.dfR), h("td", { className: "p-2" }, analysis.anova.MSR), h("td", { className: "p-2" }, analysis.anova.F), h("td", { className: "p-2 font-semibold " + (analysis.anova.p < alpha ? "text-green-600" : "text-red-500") }, analysis.anova.p < 0.001 ? "<0.001" : analysis.anova.p)),
                    h("tr", { className: "border-b" }, h("td", { className: "p-2 font-medium" }, "Residual"), h("td", { className: "p-2" }, analysis.anova.SSE), h("td", { className: "p-2" }, analysis.anova.dfE), h("td", { className: "p-2" }, analysis.anova.MSE), h("td", { className: "p-2" }, "-"), h("td", { className: "p-2" }, "-")),
                    h("tr", null, h("td", { className: "p-2 font-medium" }, "Total"), h("td", { className: "p-2" }, analysis.anova.SST), h("td", { className: "p-2" }, analysis.anova.dfT), h("td", { className: "p-2" }, "-"), h("td", { className: "p-2" }, "-"), h("td", { className: "p-2" }, "-"))
                  )
                )
              )
            ),

            // Coefficient table
            h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
              h("h3", { className: "font-bold mb-3" }, "Regression Coefficients"),
              h("div", { className: "overflow-x-auto" },
                h("table", { className: "w-full text-xs" },
                  h("thead", null, h("tr", { className: "text-left border-b text-gray-500" },
                    ["Term", "Coefficient", "Std Error", "t-value", "p-value", "Significant?"].map(hd => h("th", { key: hd, className: "p-2" }, hd))
                  )),
                  h("tbody", null,
                    analysis.coefficients.map(c => h("tr", { key: c.name, className: "border-b border-gray-50" },
                      h("td", { className: "p-2 font-medium" }, c.name),
                      h("td", { className: "p-2 font-mono" }, c.coeff),
                      h("td", { className: "p-2 font-mono" }, c.se),
                      h("td", { className: "p-2 font-mono" }, c.t),
                      h("td", { className: "p-2 font-mono " + (c.p < alpha ? "text-green-600 font-bold" : "") }, c.p < 0.001 ? "<0.001" : c.p),
                      h("td", { className: "p-2" }, c.name !== "Intercept" ? (c.p < alpha ? h("span", { className: "text-green-600 font-bold" }, "\u2713 Yes") : h("span", { className: "text-gray-400" }, "No")) : "-")
                    ))
                  )
                )
              )
            ),

            // Factor contribution
            h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
              h("h3", { className: "font-bold mb-3" }, "Factor Contribution"),
              h("div", { className: "overflow-x-auto" },
                h("table", { className: "w-full text-xs" },
                  h("thead", null, h("tr", { className: "text-left border-b text-gray-500" },
                    ["Term", "SS", "F", "p-value", "% Contribution"].map(hd => h("th", { key: hd, className: "p-2" }, hd))
                  )),
                  h("tbody", null,
                    analysis.termSS.sort((a, b) => b.SS - a.SS).map(t => h("tr", { key: t.name, className: "border-b border-gray-50" },
                      h("td", { className: "p-2 font-medium" }, t.name),
                      h("td", { className: "p-2 font-mono" }, t.SS),
                      h("td", { className: "p-2 font-mono" }, t.F),
                      h("td", { className: "p-2 font-mono " + (t.p < alpha ? "text-green-600 font-bold" : "") }, t.p < 0.001 ? "<0.001" : t.p),
                      h("td", { className: "p-2" },
                        h("div", { className: "flex items-center gap-2" },
                          h("div", { className: "w-24 bg-gray-100 rounded-full h-2" },
                            h("div", { className: "h-2 rounded-full bg-blue-500", style: { width: Math.min(100, t.pct) + "%" } })
                          ),
                          h("span", { className: "font-mono" }, t.pct + "%")
                        )
                      )
                    ))
                  )
                )
              )
            ),

            // Pareto chart
            h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
              h("h3", { className: "font-bold mb-3" }, "Pareto Chart of Standardized Effects"),
              h(BarChart, { data: analysis.effects, labelKey: "name", valueKey: "absEffect", color: "#6366f1" }),
              h("div", { className: "text-xs text-gray-400 mt-1" }, "Bars show |effect| magnitude. Larger bars = more influential factors.")
            ),

            // Signed effects
            h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
              h("h3", { className: "font-bold mb-3" }, "Signed Effects"),
              h(BarChart, { data: analysis.effects, labelKey: "name", valueKey: "effect" }),
              h("div", { className: "text-xs text-gray-400 mt-1" }, "Positive = increasing factor increases response. Negative = opposite.")
            ),

            // Model equation
            h("section", { className: "bg-white rounded-xl shadow p-5 mb-5" },
              h("h3", { className: "font-bold mb-3" }, "Regression Equation (coded units)"),
              h("div", { className: "bg-gray-50 rounded-lg p-3 font-mono text-xs overflow-x-auto" },
                respName + " = " + analysis.coefficients[0].coeff + analysis.coefficients.slice(1).map(c => " " + (c.coeff >= 0 ? "+" : "") + " " + c.coeff + "\u00B7" + c.name.replace("\u00D7", "\u00B7")).join("")
              )
            ),

            // Interpretation
            h("section", { className: "bg-blue-50 border border-blue-200 rounded-xl p-5 mb-5" },
              h("h3", { className: "font-bold text-blue-800 mb-2" }, "Interpretation Guide"),
              h("div", { className: "text-sm text-blue-700 space-y-2" },
                h("p", null, h("strong", null, "R\u00B2 = " + analysis.R2), " \u2014 The model explains " + round(analysis.R2 * 100, 1) + "% of the variation. " + (analysis.R2 > 0.9 ? "Excellent fit." : analysis.R2 > 0.7 ? "Good fit, some unexplained variation." : "Weak fit \u2014 consider adding terms or checking for curvature.")),
                h("p", null, h("strong", null, "Model p = " + (analysis.anova.p < 0.001 ? "<0.001" : analysis.anova.p)), " \u2014 " + (analysis.anova.p < alpha ? "Statistically significant at \u03B1=" + alpha + "." : "NOT significant at \u03B1=" + alpha + ".")),
                h("p", null, h("strong", null, "Top factor: "), analysis.effects[0]?.name + " (|effect| = " + analysis.effects[0]?.absEffect + ")"),
                h("p", null, h("strong", null, "Significant terms: "), analysis.coefficients.filter(c => c.name !== "Intercept" && c.p < alpha).map(c => c.name).join(", ") || "None")
              )
            ),

            // Alpha control
            h("div", { className: "flex items-center gap-3 text-sm mt-2" },
              h("label", { className: "font-medium" }, "Significance level (\u03B1):"),
              h("select", { value: alpha, onChange: e => setAlpha(Number(e.target.value)), className: "border rounded px-2 py-1 text-sm" },
                h("option", { value: 0.01 }, "0.01"), h("option", { value: 0.05 }, "0.05"), h("option", { value: 0.1 }, "0.10")
              )
            )
          )
      ),

      // ─── DIAGNOSTICS TAB ───
      tab === 3 && analysis && !analysis.error && h("div", null,
        h("div", { className: "grid grid-cols-1 md:grid-cols-2 gap-5" },
          h("section", { className: "bg-white rounded-xl shadow p-5" },
            h(ScatterPlot, { xData: analysis.yHat, yData: analysis.residuals, title: "Residuals vs Fitted Values", xLabel: "Fitted", yLabel: "Residual",
              lineData: analysis.yHat.length > 0 ? [[Math.min(...analysis.yHat), 0], [Math.max(...analysis.yHat), 0]] : undefined }),
            h("div", { className: "text-xs text-gray-400" }, "Look for random scatter around zero.")
          ),
          h("section", { className: "bg-white rounded-xl shadow p-5" },
            h(ScatterPlot, { xData: analysis.yHat, yData: responses.map(Number), title: "Actual vs Predicted", xLabel: "Predicted", yLabel: "Actual",
              lineData: analysis.yHat.length > 0 ? [[Math.min(...analysis.yHat), Math.min(...analysis.yHat)], [Math.max(...analysis.yHat), Math.max(...analysis.yHat)]] : undefined }),
            h("div", { className: "text-xs text-gray-400" }, "Points close to diagonal = good fit.")
          ),
          h("section", { className: "bg-white rounded-xl shadow p-5" },
            (() => {
              const sorted = [...analysis.residuals].sort((a, b) => a - b);
              const n = sorted.length;
              const theoretical = sorted.map((_, i) => normalQuantile((i + 0.5) / n));
              return h(ScatterPlot, { xData: theoretical, yData: sorted, title: "Normal Q-Q Plot of Residuals", xLabel: "Theoretical Quantile", yLabel: "Sample Quantile",
                lineData: theoretical.length ? [[theoretical[0], theoretical[0] * std(analysis.residuals) + mean(analysis.residuals)], [theoretical[theoretical.length - 1], theoretical[theoretical.length - 1] * std(analysis.residuals) + mean(analysis.residuals)]] : undefined });
            })(),
            h("div", { className: "text-xs text-gray-400" }, "Points on line = normally distributed residuals.")
          ),
          h("section", { className: "bg-white rounded-xl shadow p-5" },
            h("div", { className: "text-sm font-semibold mb-2" }, "Residual Histogram"),
            (() => {
              const res = analysis.residuals;
              const mn = Math.min(...res), mx = Math.max(...res);
              const bins = 8, bw = (mx - mn) / bins || 1;
              const counts = Array(bins).fill(0);
              res.forEach(r => { let b = Math.floor((r - mn) / bw); if (b >= bins) b = bins - 1; counts[b]++; });
              const data = counts.map((c, i) => ({ label: round(mn + (i + 0.5) * bw, 1), count: c }));
              return h(BarChart, { data, labelKey: "label", valueKey: "count", color: "#8b5cf6", showValues: false });
            })(),
            h("div", { className: "text-xs text-gray-400" }, "Should approximate a bell curve.")
          )
        ),

        // Residual stats
        h("section", { className: "bg-white rounded-xl shadow p-5 mt-5" },
          h("h3", { className: "font-bold mb-3" }, "Residual Summary Statistics"),
          h("div", { className: "grid grid-cols-2 sm:grid-cols-5 gap-3 text-center" },
            [
              { label: "Mean", value: round(mean(analysis.residuals), 5) },
              { label: "Std Dev", value: round(std(analysis.residuals), 4) },
              { label: "Min", value: Math.min(...analysis.residuals) },
              { label: "Max", value: Math.max(...analysis.residuals) },
              { label: "RMSE", value: round(Math.sqrt(analysis.anova.MSE), 4) },
            ].map(s => h("div", { key: s.label, className: "bg-gray-50 rounded-lg p-3" },
              h("div", { className: "text-xs text-gray-500" }, s.label),
              h("div", { className: "font-bold font-mono text-sm" }, s.value)
            ))
          )
        )
      ),

      // Empty states
      tab > 0 && !runs.length && h("div", { className: "text-center py-16 text-gray-400" },
        h("div", { className: "text-4xl mb-3" }, "\uD83D\uDD2C"),
        h("p", null, "Generate a design first on the Design tab.")
      ),
      tab >= 2 && !analysis && runs.length > 0 && h("div", { className: "text-center py-16 text-gray-400" },
        h("div", { className: "text-4xl mb-3" }, "\uD83D\uDCCA"),
        h("p", null, "Enter response data and run the analysis to view results.")
      )
    ),

    // Footer
    h("div", { className: "text-center text-xs text-gray-400 py-6 border-t mt-8" }, "DoE Suite \u2014 Hosted on GitHub Pages")
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(React.createElement(DoEApp));