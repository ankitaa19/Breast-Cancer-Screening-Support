"use client";
import { useEffect, useState } from "react";
import { ConfusionMatrix, RocChart } from "@/components/charts";
import { Async, Callout, ModelTabs, PageHeader, Section } from "@/components/ui";
import { MODEL_COLORS, pct, useApi } from "@/lib/api";

export default function Models() {
  const cmp = useApi("/comparison");
  const roc = useApi("/roc");
  const [model, setModel] = useState("");
  useEffect(() => { if (cmp.data && !model) setModel(cmp.data.primary_model); }, [cmp.data, model]);
  const perf = useApi(model ? `/performance?model=${model}` : null);
  const [mode, setMode] = useState<"tuned" | "default">("tuned");

  return (
    <div className="space-y-6">
      <PageHeader title="Model comparison" lead="Three classifiers, each with its own tuned threshold. Malignant recall is the primary metric because a missed cancer costs far more than an extra review." />
      <Async state={cmp}>{(c: any) => (
        <>
          <Section title="Held-out test results" hint="Malignant is the positive class. Thresholds were chosen without the test set; each model was evaluated on it once."
            right={<div className="inline-flex rounded-md border border-line bg-white p-0.5 text-sm">
              {(["tuned", "default"] as const).map((m) => <button key={m} onClick={() => setMode(m)} aria-pressed={mode === m} className={`px-3 py-1.5 rounded ${mode === m ? "bg-ink text-white" : ""}`}>{m === "tuned" ? "Tuned threshold" : "Default 0.5"}</button>)}</div>}>
            <div className="overflow-x-auto"><table className="w-full">
              <thead><tr><th className="th">Model</th><th className="th">Threshold</th><th className="th">Malignant recall</th><th className="th">Precision</th><th className="th">Specificity</th><th className="th">Accuracy</th><th className="th">F1</th><th className="th">ROC-AUC</th><th className="th">Missed</th></tr></thead>
              <tbody>{c.models.map((m: any) => {
                const t = mode === "tuned" ? m.test : m["test_at_default_0.5"];
                return (
                  <tr key={m.key} onClick={() => setModel(m.key)} className={`border-t border-line cursor-pointer ${model === m.key ? "bg-accent-soft" : "hover:bg-paper"}`}>
                    <td className="td font-medium"><span className="inline-block h-2.5 w-2.5 rounded-full mr-2" style={{ background: MODEL_COLORS[m.key] }} />{m.display_name.replace(" (RBF)", "")}{m.is_primary && <span className="ml-2 text-xs text-accent">selected</span>}</td>
                    <td className="td">{t.threshold.toFixed(3)}</td>
                    <td className={`td font-semibold ${t.recall >= c.target_recall ? "text-safe" : "text-alert"}`}>{pct(t.recall)}</td>
                    <td className="td">{pct(t.precision)}</td><td className="td">{pct(t.specificity)}</td><td className="td">{pct(t.accuracy)}</td>
                    <td className="td">{t.f1.toFixed(3)}</td><td className="td">{t.roc_auc.toFixed(3)}</td><td className="td">{t.fn} of {t.tp + t.fn}</td></tr>);
              })}</tbody></table></div>
            <p className="text-xs text-muted mt-3">Green recall meets the 98% target on the test set; red does not. Select a row to inspect it below.</p>
          </Section>

          <div className="grid gap-6 lg:grid-cols-2">
            <Section title="ROC curves" hint="Dots mark each model's chosen operating threshold on the test set.">
              <Async state={roc}>{(r: any) => <RocChart rocs={r} selected={model} />}</Async>
            </Section>
            <Section title="Confusion matrix" hint="Test set at the model's tuned threshold.">
              {model && <div className="mb-4"><ModelTabs models={c.models} value={model} onChange={setModel} /></div>}
              <Async state={perf}>{(p: any) => (
                <>
                  <ConfusionMatrix tn={p.test.tn} fp={p.test.fp} fn={p.test.fn} tp={p.test.tp} />
                  <p className="text-sm mt-4 leading-relaxed">
                    At threshold {p.threshold.toFixed(3)}: {p.test.fn} missed malignant, {p.test.fp} benign flagged for review. Recall 95% interval {pct(p.test.recall_ci95[0])}–{pct(p.test.recall_ci95[1])}.
                  </p>
                </>)}</Async>
            </Section>
          </div>

          <Async state={perf}>{(p: any) => (
            <>
              <Section title={`${p.display_name}: how the threshold was chosen`} hint={`${p.selection.rule}. Data: ${p.selection.data}. These rows are out-of-fold results on selection data, not test data.`}>
                <div className="overflow-x-auto"><table className="w-full">
                  <thead><tr><th className="th">Threshold</th><th className="th">Recall</th><th className="th">Precision</th><th className="th">Specificity</th><th className="th">F1</th><th className="th">Flagged</th><th className="th">Missed</th></tr></thead>
                  <tbody>{p.threshold_table.map((r: any) => (
                    <tr key={r.threshold} className={`border-t border-line ${r.is_selected ? "bg-accent-soft font-medium" : ""}`}>
                      <td className="td">{r.threshold.toFixed(3)}{r.is_selected && " (selected)"}</td>
                      <td className={`td ${r.recall >= 0.98 ? "text-safe" : ""}`}>{pct(r.recall)}</td><td className="td">{pct(r.precision)}</td><td className="td">{pct(r.specificity)}</td><td className="td">{r.f1.toFixed(3)}</td><td className="td">{r.n_flagged}</td><td className="td">{r.fn}</td></tr>))}</tbody></table></div>
                {!p.selection.target_met_on_selection_data && <div className="mt-4"><Callout tone="alert">
                  <strong>No threshold reached 98% recall even on the selection data.</strong> Out-of-fold recall peaked at {pct(p.selection.oof_metrics.recall)} at the lowest threshold tried ({p.threshold.toFixed(3)}), which flags almost every sample (specificity {pct(p.selection.oof_metrics.specificity)} out-of-fold). This model cannot deliver high recall at a useful precision on this data.
                </Callout></div>}
                <div className="mt-4"><Callout tone={p.test_target_met ? "safe" : "warn"}>
                  Out-of-fold recall at the selected threshold was {pct(p.selection.oof_metrics.recall)}. On the test set it was <strong>{pct(p.test.recall)}</strong>:{" "}
                  {p.test_target_met ? "the 98% target was met." : `the 98% target was not met (${p.test.fn} missed of ${p.test.tp + p.test.fn}).`} Precision cost: {pct(p["test_at_default_0.5"].precision)} at threshold 0.5 versus {pct(p.test.precision)} at {p.threshold.toFixed(3)}.
                </Callout></div>
              </Section>
              <div className="grid gap-6 lg:grid-cols-2">
                <Section title="Validation check" hint="Model fitted on the training set only, evaluated on the validation set at the selected threshold.">
                  <div className="grid grid-cols-3 gap-4 text-sm">
                    {[["Recall", pct(p.validation_check.recall)], ["Precision", pct(p.validation_check.precision)], ["Specificity", pct(p.validation_check.specificity)], ["ROC-AUC", p.validation_check.roc_auc.toFixed(3)], ["Missed", `${p.validation_check.fn} of ${p.validation_check.tp + p.validation_check.fn}`], ["Brier", p.validation_check.brier.toFixed(3)]].map(([k, v]) => (
                      <div key={k}><div className="text-xs text-muted">{k}</div><div className="font-serif text-2xl font-semibold">{v}</div></div>))}
                  </div></Section>
                <Section title="Calibration (test set)" hint="Equal-size score bins: mean model score against the observed malignant rate. If the two differ, the score is not a calibrated risk.">
                  <table className="w-full"><thead><tr><th className="th">Bin</th><th className="th">Mean score</th><th className="th">Observed malignant</th><th className="th">n</th></tr></thead>
                    <tbody>{p.calibration_test.map((b: any, i: number) => <tr key={i} className="border-t border-line"><td className="td">{i + 1}</td><td className="td">{pct(b.mean_score)}</td><td className="td">{pct(b.observed_rate)}</td><td className="td">{b.n}</td></tr>)}</tbody></table>
                  <p className="text-xs text-muted mt-3">Brier score {p.test.brier.toFixed(3)}. Illustrative only: with a 1% malignant prevalence, this model&apos;s precision would be about {pct(p.ppv_illustration[0].ppv)} (Bayes&apos; rule).</p>
                </Section>
              </div>
            </>)}</Async>
        </>)}</Async>
    </div>
  );
}
