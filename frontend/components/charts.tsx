"use client";
import { CartesianGrid, Cell, Legend, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, Bar, BarChart } from "recharts";
import { MODEL_COLORS, MODEL_SHORT, num } from "@/lib/api";

/** One dot per malignant test sample: caught vs missed. Counts come straight from the backend confusion matrix. */
export function RecallDots({ tp, fn }: { tp: number; fn: number }) {
  const dots = [...Array(tp).fill("hit"), ...Array(fn).fill("miss")];
  return (
    <div>
      <div className="flex flex-wrap gap-1.5" role="img" aria-label={`${tp} of ${tp + fn} malignant test samples flagged, ${fn} missed`}>
        {dots.map((d, i) => (
          <span key={i} className={`dot-in h-5 w-3 rounded-sm ${d === "hit" ? "bg-ink" : "bg-alert"}`} style={{ animationDelay: `${i * 12}ms` }} />
        ))}
      </div>
      <div className="mt-3 flex gap-5 text-xs text-muted">
        <span className="flex items-center gap-1.5"><span className="h-3 w-2 rounded-sm bg-ink" /> flagged for review ({tp})</span>
        <span className="flex items-center gap-1.5"><span className="h-3 w-2 rounded-sm bg-alert" /> missed ({fn})</span>
      </div>
    </div>
  );
}

export function RocChart({ rocs, selected, height = 380 }: { rocs: Record<string, any>; selected?: string; height?: number }) {
  const keys = Object.keys(rocs);
  const merged = new Map<number, any>();
  keys.forEach((k) => rocs[k].roc.fpr.forEach((x: number, i: number) => {
    const row = merged.get(x) ?? { fpr: x }; row[k] = rocs[k].roc.tpr[i]; merged.set(x, row);
  }));
  const data = [...merged.values()].sort((a, b) => a.fpr - b.fpr);
  // step-fill so every series has a value at every x
  keys.forEach((k) => { let last = 0; data.forEach((r) => { if (r[k] === undefined) r[k] = last; else last = r[k]; }); });
  return (
    <div style={{ height }} role="img" aria-label="ROC curves on the test set">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 10, right: 16, bottom: 28, left: 4 }}>
          <CartesianGrid stroke="#E7ECF3" />
          <XAxis dataKey="fpr" type="number" domain={[0, 1]} ticks={[0,0.2,0.4,0.6,0.8,1]} tickFormatter={(v) => v.toFixed(1)} label={{ value: "False positive rate (1 − specificity)", position: "insideBottom", offset: -16, fontSize: 12, fill: "#5B6B82" }} tick={{ fontSize: 11 }} />
          <YAxis type="number" domain={[0, 1]} ticks={[0,0.2,0.4,0.6,0.8,1]} tickFormatter={(v) => v.toFixed(1)} label={{ value: "Malignant recall", angle: -90, position: "insideLeft", fontSize: 12, fill: "#5B6B82" }} tick={{ fontSize: 11 }} />
          <ReferenceLine y={0.98} stroke="#D64545" strokeDasharray="4 3" label={{ value: "98% target", fontSize: 11, fill: "#D64545", position: "insideBottomRight", dy: 14 }} />
          <Tooltip formatter={(v: any, n: any) => [Number(v).toFixed(3), MODEL_SHORT[n] ?? n]} labelFormatter={(l) => `FPR ${Number(l).toFixed(3)}`} />
          <Legend formatter={(v) => MODEL_SHORT[v] ?? v} verticalAlign="top" height={28} />
          {keys.map((k) => (
            <Line key={k} dataKey={k} stroke={MODEL_COLORS[k]} dot={false} type="stepAfter" isAnimationActive={false}
              strokeWidth={!selected || selected === k ? 2.6 : 1.2} strokeOpacity={!selected || selected === k ? 1 : 0.45} />
          ))}
          {keys.map((k) => (
            <ReferenceDot key={k + "d"} x={rocs[k].operating_point.fpr} y={rocs[k].operating_point.tpr} r={selected === k ? 7 : 5}
              fill={MODEL_COLORS[k]} stroke="#0B2545" strokeWidth={1.5} ifOverflow="extendDomain" />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ConfusionMatrix({ tn, fp, fn, tp }: { tn: number; fp: number; fn: number; tp: number }) {
  const cell = (v: number, label: string, kind: "good" | "bad" | "warn", sub: string) => {
    const bg = kind === "good" ? "bg-safe-soft" : kind === "bad" ? "bg-alert-soft" : "bg-warn-soft";
    return (
      <div className={`${bg} rounded-md p-4 text-center`}>
        <div className="font-serif text-3xl font-semibold">{v}</div>
        <div className="text-xs font-medium mt-1">{label}</div>
        <div className="text-[11px] text-muted">{sub}</div>
      </div>
    );
  };
  return (
    <div className="grid grid-cols-[auto_1fr_1fr] gap-2 items-stretch text-xs text-muted">
      <div />
      <div className="text-center pb-1">Not flagged</div><div className="text-center pb-1">Flagged</div>
      <div className="flex items-center pr-2">Benign</div>
      {cell(tn, "True negative", "good", "benign, not flagged")}{cell(fp, "False positive", "warn", "benign, flagged")}
      <div className="flex items-center pr-2">Malignant</div>
      {cell(fn, "False negative", "bad", "malignant, missed")}{cell(tp, "True positive", "good", "malignant, flagged")}
    </div>
  );
}

/** Diverging bars: right = pushes towards malignant, left = pushes towards benign. */
export function ContribBars({ items, units, height }: { items: { label: string; shap: number; value: number }[]; units: string; height?: number }) {
  const data = items.map((i) => ({ ...i, name: `${i.label} = ${num(i.value, 3)}` }));
  return (
    <div style={{ height: height ?? Math.max(200, data.length * 34 + 50) }} role="img" aria-label="Feature contributions towards malignant or benign">
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 20, bottom: 24, left: 8 }}>
          <CartesianGrid stroke="#E7ECF3" horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 11 }} label={{ value: `← towards benign | towards malignant →  (SHAP, ${units})`, position: "insideBottom", offset: -14, fontSize: 11, fill: "#5B6B82" }} />
          <YAxis type="category" dataKey="name" width={200} tick={{ fontSize: 11 }} interval={0} />
          <ReferenceLine x={0} stroke="#0B2545" />
          <Tooltip formatter={(v: any) => [Number(v).toFixed(4), "SHAP"]} />
          <Bar dataKey="shap" isAnimationActive={false} radius={2}>
            {data.map((d, i) => <Cell key={i} fill={d.shap >= 0 ? "#D64545" : "#2F6FDE"} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ImportanceBars({ rows }: { rows: { feature: string; mean_abs_shap: number }[] }) {
  return (
    <div style={{ height: rows.length * 28 + 40 }} role="img" aria-label="Global SHAP feature importance">
      <ResponsiveContainer>
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 20, bottom: 20, left: 8 }}>
          <CartesianGrid stroke="#E7ECF3" horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 11 }} label={{ value: "Mean |SHAP value|", position: "insideBottom", offset: -12, fontSize: 11, fill: "#5B6B82" }} />
          <YAxis type="category" dataKey="feature" width={150} tick={{ fontSize: 11 }} interval={0} />
          <Tooltip formatter={(v: any) => [Number(v).toFixed(4), "mean |SHAP|"]} />
          <Bar dataKey="mean_abs_shap" fill="#2F6FDE" isAnimationActive={false} radius={2} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function lerp(a: number[], b: number[], t: number) { return a.map((v, i) => Math.round(v + (b[i] - v) * t)); }
export const valueColor = (t: number) => `rgb(${lerp([47, 111, 222], [214, 69, 69], t).join(",")})`;

/** SHAP beeswarm drawn with Recharts: each dot is one test sample; colour = feature value (blue low, red high). */
export function Beeswarm({ beeswarm, order, n = 10 }: { beeswarm: Record<string, any>; order: string[]; n?: number }) {
  const feats = order.slice(0, n);
  const pts: any[] = [];
  feats.forEach((f, row) => {
    const b = beeswarm[f];
    b.shap.forEach((s: number, i: number) => {
      const jitter = (((i * 2654435761) % 1000) / 1000 - 0.5) * 0.6;
      pts.push({ x: s, y: n - 1 - row + jitter, t: b.value_pct[i], feature: f, id: b.sample_ids[i] });
    });
  });
  return (
    <div style={{ height: n * 40 + 60 }} role="img" aria-label="SHAP summary (beeswarm) plot">
      <ResponsiveContainer>
        <ScatterChart margin={{ top: 8, right: 20, bottom: 28, left: 8 }}>
          <CartesianGrid stroke="#E7ECF3" horizontal={false} />
          <XAxis type="number" dataKey="x" tick={{ fontSize: 11 }} label={{ value: "SHAP value (impact on model output)", position: "insideBottom", offset: -14, fontSize: 11, fill: "#5B6B82" }} />
          <YAxis type="number" dataKey="y" domain={[-0.5, n - 0.5]} ticks={feats.map((_, r) => n - 1 - r)} width={150} tick={{ fontSize: 11 }} interval={0}
            tickFormatter={(v) => feats[n - 1 - v] ?? ""} />
          <ReferenceLine x={0} stroke="#0B2545" />
          <Tooltip cursor={false} content={({ payload }: any) => payload?.[0] ? (
            <div className="card px-3 py-2 text-xs"><div className="font-medium">{payload[0].payload.feature}</div>
              <div>sample #{payload[0].payload.id}</div><div>SHAP {payload[0].payload.x.toFixed(3)}</div></div>) : null} />
          <Scatter data={pts} isAnimationActive={false}>
            {pts.map((p, i) => <Cell key={i} fill={valueColor(p.t)} fillOpacity={0.8} />)}
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
      <div className="flex items-center gap-2 text-xs text-muted justify-end -mt-2">
        <span>low feature value</span>
        <span className="h-2 w-28 rounded" style={{ background: `linear-gradient(90deg, ${valueColor(0)}, ${valueColor(1)})` }} />
        <span>high</span>
      </div>
    </div>
  );
}

export function Heatmap({ features, matrix, threshold }: { features: string[]; matrix: number[][]; threshold: number }) {
  const n = features.length; const size = 18; const left = 150; const top = 150;
  const color = (r: number) => {
    const t = Math.min(1, Math.abs(r));
    const base = r >= 0 ? [214, 69, 69] : [47, 111, 222];
    return `rgb(${lerp([255, 255, 255], base, t).join(",")})`;
  };
  return (
    <div className="overflow-auto">
      <svg width={left + n * size + 8} height={top + n * size + 8} role="img" aria-label="Feature correlation heatmap">
        {features.map((f, i) => (
          <g key={f}>
            <text x={left - 6} y={top + i * size + 13} textAnchor="end" fontSize="10" fill="#0B2545">{f}</text>
            <text transform={`translate(${left + i * size + 13},${top - 6}) rotate(-60)`} fontSize="10" fill="#0B2545">{f}</text>
          </g>
        ))}
        {matrix.map((row, i) => row.map((r, j) => (
          <rect key={`${i}-${j}`} x={left + j * size} y={top + i * size} width={size - 1} height={size - 1} fill={color(r)}
            stroke={i !== j && Math.abs(r) >= threshold ? "#0B2545" : "none"} strokeWidth={1}>
            <title>{`${features[i]} × ${features[j]}: r = ${r.toFixed(3)}`}</title>
          </rect>
        )))}
      </svg>
    </div>
  );
}
