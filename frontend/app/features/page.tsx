"use client";
import { useState } from "react";
import { Heatmap } from "@/components/charts";
import { Async, Callout, PageHeader, Section } from "@/components/ui";
import { MODEL_SHORT, pct, useApi } from "@/lib/api";

export default function Features() {
  const corr = useApi("/correlation");
  const fs = useApi("/feature-selection");
  const [kind, setKind] = useState("all");
  return (
    <div className="space-y-6">
      <PageHeader title="Feature analysis" lead="Many of the 30 measurements say nearly the same thing. Size appears as radius, perimeter and area, and each is reported as mean, standard error and worst value. Selection removes the redundancy inside the training pipeline." />
      <Section title="Correlation heatmap" hint="Pearson correlation between all 30 features. Outlined cells have |r| at or above the redundancy threshold.">
        <Async state={corr}>{(c: any) => (<><Heatmap features={c.features} matrix={c.matrix} threshold={c.threshold} />
          <p className="text-xs text-muted mt-3">Hover a cell for its exact value. Red is positive correlation, blue negative.</p></>)}</Async>
      </Section>

      <Async state={corr}>{(c: any) => {
        const kinds = ["all", ...Object.keys(c.pair_kinds)];
        const rows = c.high_pairs.filter((p: any) => kind === "all" || p.kind === kind);
        return (
          <>
            <Section title="Highly correlated pairs" hint={`${c.n_high_pairs} pairs have |r| ≥ ${c.threshold}; ${c.n_features_in_high_pairs} of 30 features appear in at least one.`}
              right={<select aria-label="Pair type" className="input w-auto" value={kind} onChange={(e) => setKind(e.target.value)}>{kinds.map((k) => <option key={k} value={k}>{k === "all" ? "All pair types" : `${k} (${c.pair_kinds[k]})`}</option>)}</select>}>
              <div className="max-h-96 overflow-auto"><table className="w-full"><thead className="sticky top-0 bg-white"><tr><th className="th">Feature A</th><th className="th">Feature B</th><th className="th">r</th><th className="th">Type</th></tr></thead>
                <tbody>{rows.map((p: any, i: number) => <tr key={i} className="border-t border-line"><td className="td">{p.feature_a}</td><td className="td">{p.feature_b}</td><td className="td">{p.correlation.toFixed(3)}</td><td className="td text-muted">{p.kind}</td></tr>)}</tbody></table></div>
            </Section>
            <div className="grid gap-6 lg:grid-cols-2">
              <Section title="Mean, worst and standard-error relationships" hint="Correlation between the three versions of each measurement.">
                <table className="w-full"><thead><tr><th className="th">Measurement</th><th className="th">mean–worst</th><th className="th">mean–SE</th><th className="th">worst–SE</th></tr></thead>
                  <tbody>{c.mean_worst_se.map((r: any) => <tr key={r.measurement} className="border-t border-line"><td className="td capitalize">{r.measurement}</td>
                    {[r.mean_vs_worst, r.mean_vs_se, r.worst_vs_se].map((v: number, i: number) => <td key={i} className={`td ${v >= c.threshold ? "font-semibold text-alert" : ""}`}>{v.toFixed(2)}</td>)}</tr>)}</tbody></table>
              </Section>
              <Section title="Redundancy clusters" hint="Features linked by |r| ≥ threshold form one cluster; one representative is usually enough.">
                <ul className="space-y-3 text-sm">{c.redundancy_clusters.map((cl: string[], i: number) => <li key={i}><span className="font-medium">{cl.length} features:</span> <span className="text-muted">{cl.join(", ")}</span></li>)}</ul>
              </Section>
            </div>
          </>);
      }}</Async>

      <Section title="Filter versus embedded selection" hint="Filter: drop one of each highly correlated pair (|r| > threshold, tuned by cross-validation). Embedded: L1-regularised logistic regression sets weak features' weights to zero. Both are fitted inside the pipeline on training folds only.">
        <Async state={fs}>{(f: any) => (
          <>
            <div className="overflow-x-auto"><table className="w-full">
              <thead><tr><th className="th">Model</th><th className="th">Strategy</th><th className="th">Features</th><th className="th">CV ROC-AUC</th><th className="th">CV recall @0.5</th><th className="th">CV specificity at ≥98% recall</th><th className="th">Validation recall @0.5</th><th className="th">Validation AUC</th></tr></thead>
              <tbody>{f.comparison.map((r: any, i: number) => (
                <tr key={i} className={`border-t border-line ${r.chosen ? "bg-accent-soft" : ""}`}>
                  <td className="td">{MODEL_SHORT[r.model]}</td><td className="td">{r.strategy === "none" ? "None (30)" : r.strategy === "filter" ? "Filter" : "Embedded L1"}{r.chosen && <span className="ml-2 text-xs text-accent">chosen</span>}</td>
                  <td className="td">{r.n_features} / {f.original_n_features}</td><td className="td">{r.cv_auc_mean.toFixed(4)} ± {r.cv_auc_std.toFixed(3)}</td>
                  <td className="td">{pct(r["cv_recall_at_0.5"])}</td><td className="td" title={r.cv_recall_at_that_threshold >= 0.98 ? undefined : `Best cross-validated recall reached: ${pct(r.cv_recall_at_that_threshold)}`}>
                    {r.cv_recall_at_that_threshold >= 0.98 ? pct(r.cv_specificity_at_98_recall) : <span className="text-muted">N/A</span>}</td><td className="td">{pct(r["val_recall_at_0.5"])} ({r.val_fn_at_0_5 ?? r["val_fn_at_0.5"]} missed)</td><td className="td">{r.val_auc.toFixed(4)}</td></tr>))}</tbody></table></div>
            <p className="mt-3 text-xs text-muted leading-relaxed"><strong>N/A:</strong> that model/strategy never reached 98% malignant recall in cross-validation on the training set at any threshold tried (lowest threshold 0.001), so a specificity at 98% recall does not exist. Hover an N/A cell for the best recall it reached.</p>
            <div className="mt-4 grid gap-3"><Callout tone="info"><strong>Selection rule (fixed before the test set was used):</strong> {f.rule} Recall is not assumed to be preserved: compare the recall columns above, which differ by strategy.</Callout></div>
            <h3 className="font-semibold mt-6 mb-2 text-lg">Features used by each deployed model</h3>
            <div className="grid gap-4 md:grid-cols-3">{Object.entries<any>(f.deployed).map(([k, d]) => (
              <div key={k} className="card p-4"><div className="font-medium">{MODEL_SHORT[k]}</div><div className="text-xs text-muted mb-2">{d.strategy_name}: {d.n_features_used} of {f.original_n_features} (reduced by {f.original_n_features - d.n_features_used})</div>
                <ul className="text-sm space-y-0.5">{d.selected_features.map((s: string) => <li key={s}>{s}</li>)}</ul></div>))}</div>
          </>)}</Async>
      </Section>
    </div>
  );
}
