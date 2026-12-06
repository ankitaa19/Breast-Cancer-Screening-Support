"use client";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Bar, BarChart, Cell, ResponsiveContainer, XAxis, YAxis, LabelList } from "recharts";
import { RecallDots } from "@/components/charts";
import { Async, Callout, Metric, Section } from "@/components/ui";
import { pct, useApi } from "@/lib/api";

export default function Overview() {
  const state = useApi("/overview");
  return (
    <Async state={state}>
      {(d: any) => {
        const p = d.primary, t = p.test, ds = d.dataset;
        const met = p.test_target_met;
        return (
          <div className="space-y-6">
            <header className="max-w-3xl">
              <h1 className="text-3xl md:text-4xl font-semibold leading-tight">Flagging fine-needle aspirate results that need a pathologist first</h1>
              <p className="mt-3 text-muted leading-relaxed">
                OncoScreen AI estimates a malignancy score from 30 measurements of cell nuclei, flags samples for urgent review, and shows
                which measurements drove each flag. It supports the pathologist. It never replaces them.
              </p>
            </header>

            <section className="card p-6 md:p-8">
              <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
                <div>
                  <div className="text-sm text-muted">Malignant recall on the untouched test set · {p.display_name}</div>
                  <div className={`font-serif text-7xl md:text-8xl font-semibold mt-2 ${met ? "text-safe" : "text-alert"}`}>{pct(t.recall)}</div>
                  <p className="mt-3 text-sm leading-relaxed">
                    {t.tp} of {t.tp + t.fn} malignant test samples were flagged. The 98% target was{" "}
                    <strong>{met ? "met" : "not met"}</strong> on this test set
                    {!met && <> ({t.fn} missed)</>}. With only {t.tp + t.fn} malignant test cases, the 95% confidence interval is{" "}
                    {pct(t.recall_ci95[0])}–{pct(t.recall_ci95[1])}.
                  </p>
                </div>
                <div className="self-center">
                  <RecallDots tp={t.tp} fn={t.fn} />
                  <p className="mt-4 text-xs text-muted">Each bar is one malignant sample in the held-out test set.</p>
                </div>
              </div>
            </section>

            <Section title="Test-set performance" hint={`Threshold ${p.threshold.toFixed(3)} was chosen from cross-validation on training and validation data only. The test set was evaluated once.`}>
              <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-6">
                <Metric label="Decision threshold" value={p.threshold.toFixed(3)} sub="flag if score ≥ this" />
                <Metric label="Precision" value={pct(t.precision)} sub={`${t.fp} false alarms`} />
                <Metric label="Specificity" value={pct(t.specificity)} />
                <Metric label="Accuracy" value={pct(t.accuracy)} />
                <Metric label="F1-score" value={t.f1.toFixed(3)} />
                <Metric label="ROC-AUC" value={t.roc_auc.toFixed(3)} />
              </div>
              <p className="mt-5 text-sm text-muted leading-relaxed">
                Precision cost of prioritising recall: at the default threshold of 0.5 this model reaches recall {pct(p["test_at_default_0.5"].recall)}{" "}
                with precision {pct(p["test_at_default_0.5"].precision)}; at {p.threshold.toFixed(3)} recall is {pct(t.recall)} and precision {pct(t.precision)}.
                More benign samples are sent for review so that fewer malignant ones are missed.
              </p>
            </Section>

            <div className="grid gap-6 lg:grid-cols-2">
              <Section title="Dataset" hint="Breast Cancer Wisconsin (Diagnostic), loaded from scikit-learn. Malignant is coded 1 throughout.">
                <div className="grid grid-cols-3 gap-4 mb-4">
                  <Metric label="Samples" value={String(ds.n_samples)} />
                  <Metric label="Features" value={String(ds.n_features)} />
                  <Metric label="Missing / duplicate" value={`${ds.missing_values} / ${ds.duplicate_rows}`} />
                </div>
                <div style={{ height: 120 }}>
                  <ResponsiveContainer>
                    <BarChart data={[{ n: "Benign", v: ds.n_benign, c: "#0F9D8A" }, { n: "Malignant", v: ds.n_malignant, c: "#D64545" }]} layout="vertical" margin={{ right: 110, left: 10 }}>
                      <XAxis type="number" hide /><YAxis type="category" dataKey="n" width={80} tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                      <Bar dataKey="v" radius={3} isAnimationActive={false}>
                        {[0, 1].map((i) => <Cell key={i} fill={i ? "#D64545" : "#0F9D8A"} />)}
                        <LabelList dataKey="v" position="right" formatter={(v: any) => `${v} (${pct(v / ds.n_samples)})`} style={{ fontSize: 12, fill: "#0B2545" }} />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <table className="w-full mt-2"><thead><tr><th className="th">Split</th><th className="th">Samples</th><th className="th">Malignant</th><th className="th">Benign</th></tr></thead>
                  <tbody>{(["train", "val", "test"] as const).map((s) => (
                    <tr key={s} className="border-t border-line"><td className="td capitalize">{s === "val" ? "validation" : s}</td><td className="td">{ds.splits[s].n}</td><td className="td">{ds.splits[s].n_malignant}</td><td className="td">{ds.splits[s].n_benign}</td></tr>))}</tbody></table>
              </Section>

              <Section title="Selected model" hint={d.primary_reason}>
                <div className="text-lg font-serif font-semibold">{p.display_name}</div>
                <p className="text-sm text-muted mt-1">{p.strategy_name} · {p.n_features_used} of {ds.n_features} features used</p>
                <table className="w-full mt-4"><thead><tr><th className="th">Model</th><th className="th">Threshold</th><th className="th">Test recall</th><th className="th">98% met?</th></tr></thead>
                  <tbody>{Object.entries<any>(d.models).map(([k, m]) => (
                    <tr key={k} className="border-t border-line"><td className="td">{m.display_name.replace(" (RBF)", "")}</td><td className="td">{m.threshold.toFixed(3)}</td><td className="td">{pct(m.recall)}</td>
                      <td className={`td ${m.test_target_met ? "text-safe" : "text-alert"}`}>{m.test_target_met ? "Yes" : "No"}</td></tr>))}</tbody></table>
                <div className="mt-5 flex flex-wrap gap-3">
                  <Link href="/screening" className="btn btn-primary">Run a screening <ArrowRight className="h-4 w-4" /></Link>
                  <Link href="/models" className="btn btn-ghost">Compare models</Link>
                </div>
              </Section>
            </div>

            <Section title="Limitations">
              <ul className="text-sm leading-relaxed space-y-2 list-disc pl-5 max-w-3xl">
                <li>Educational prototype: no clinical validation, no regulatory approval, no use on real patients.</li>
                <li>569 samples from one public dataset, with {ds.n_malignant} malignant cases overall and {t.tp + t.fn} in the test set. Small test counts make recall estimates uncertain.</li>
                <li>The dataset has {ds.pct_malignant}% malignant samples, far more than a real screening population. Real-world precision would be lower.</li>
                <li>The malignancy score is an uncalibrated model output, not a calibrated clinical risk.</li>
                <li>A score below the threshold never proves that cancer is absent.</li>
              </ul>
              <div className="mt-4"><Callout tone="warn">{d.meta.disclaimer}</Callout></div>
            </Section>
          </div>
        );
      }}
    </Async>
  );
}
