"use client";
import { useEffect, useState } from "react";
import { Beeswarm, ContribBars, ImportanceBars } from "@/components/charts";
import { Async, Callout, ErrorState, Loading, ModelTabs, PageHeader, Section } from "@/components/ui";
import { api, pct, useApi } from "@/lib/api";

export default function Explainability() {
  const models = useApi("/models");
  const [model, setModel] = useState("");
  useEffect(() => { if (models.data && !model) setModel(models.data.primary_model); }, [models.data, model]);
  const g = useApi(model ? `/shap/global?model=${model}` : null);
  const cases = useApi(model ? `/shap/cases?model=${model}` : null);

  return (
    <div className="space-y-6">
      <PageHeader title="Explainability" lead="SHAP shows how much each measurement pushed a sample's score up (towards malignant) or down (towards benign). It explains what the model did, not why a tumour behaves as it does." />
      {models.data && <ModelTabs models={models.data.models} value={model} onChange={setModel} />}
      <Callout tone="info">
        <strong>For clinicians:</strong> think of each measurement as a vote on the model's score. A red vote raises the score, a blue vote lowers it, and the votes add up to the final score.
        A measurement that does not appear was not used by this model. SHAP describes the model's behaviour, not biological causation.
      </Callout>

      <Section title="Global importance" hint="Average size of each feature's contribution across the held-out test samples.">
        <Async state={g}>{(d: any) => (
          <div className="grid gap-8 lg:grid-cols-2">
            <div>
              <h3 className="font-medium mb-1">Feature ranking</h3>
              <p className="text-xs text-muted mb-2">Units: SHAP in {d.units}. {d.n_explained} test samples. Additivity check max error {d.additivity_max_abs_error.toExponential(1)}.</p>
              <ImportanceBars rows={d.importance.slice(0, 12)} />
            </div>
            <div>
              <h3 className="font-medium mb-1">Summary plot</h3>
              <p className="text-xs text-muted mb-2">One dot per test sample. Right of zero raises the score. Colour shows the feature's value.</p>
              <Beeswarm beeswarm={d.beeswarm} order={d.importance.map((x: any) => x.feature)} n={10} />
            </div>
          </div>)}</Async>
        {model && <details className="mt-6"><summary className="cursor-pointer text-sm font-medium">Static SHAP summary plot (generated with the shap library)</summary>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`/api/figures/shap_summary_${model}.png`} alt="SHAP summary plot" className="mt-3 max-w-full md:max-w-xl border border-line rounded" /></details>}
      </Section>

      <Section title="Three explained cases" hint="Chosen by a fixed rule on the test set, not hand-picked: a typical flagged malignant case, a typical benign case, and the case closest to the threshold.">
        <Async state={cases}>{(d: any) => <Cases d={d} model={model} primary={models.data?.primary_model} />}</Async>
      </Section>

      <Section title="Explain any test sample" hint="Pick a sample to see its live SHAP explanation from the backend.">
        <AnySample model={model} />
      </Section>
    </div>
  );
}

function Cases({ d, model, primary }: { d: any; model: string; primary?: string }) {
  const [i, setI] = useState(0);
  const c = d.cases[i]; const p = c.prediction; const e = p.explanation;
  const rows = e.contributions.filter((x: any) => Math.abs(x.shap) > 1e-9).slice(0, 10);
  return (
    <div>
      <div role="tablist" className="flex flex-wrap gap-2 mb-4">
        {d.cases.map((x: any, k: number) => (
          <button key={x.id} role="tab" aria-selected={k === i} onClick={() => setI(k)} className={`btn ${k === i ? "btn-primary" : "btn-ghost"}`}>{x.title.split(" – ")[0]}: {x.title.split(" – ")[1]}</button>))}
      </div>
      <p className="text-sm text-muted">Sample #{c.sample_id} · dataset label <strong className="text-ink">{c.dataset_label}</strong> · {c.why_chosen}</p>
      <div className="grid sm:grid-cols-3 gap-4 my-4">
        <div className="card p-3"><div className="text-xs text-muted">Model score</div><div className="font-serif text-2xl font-semibold">{pct(p.malignant_probability)}</div></div>
        <div className="card p-3"><div className="text-xs text-muted">Threshold</div><div className="font-serif text-2xl font-semibold">{pct(p.threshold)}</div></div>
        <div className={`card p-3 ${p.flagged ? "bg-alert-soft" : "bg-safe-soft"}`}><div className="text-xs text-muted">Decision</div><div className="font-medium mt-1">{p.flagged ? "Flag for urgent review" : "Not flagged"}</div></div>
      </div>
      <p className="text-sm leading-relaxed max-w-3xl">{e.plain_language}</p>
      <h4 className="font-medium mt-6">Contributions (force-style diverging bars)</h4>
      <ContribBars items={rows.map((x: any) => ({ label: x.feature, shap: x.shap, value: x.value }))} units={e.units} />
      <div className="grid md:grid-cols-2 gap-4 text-sm mt-2">
        <div><div className="font-medium text-alert mb-1">Towards malignant</div><ul className="space-y-1">{e.top_towards_malignant.slice(0, 4).map((x: any) => <li key={x.feature}><strong>{x.label}</strong> ({x.value.toPrecision(3)}): {x.meaning}.</li>)}{!e.top_towards_malignant.length && <li className="text-muted">None.</li>}</ul></div>
        <div><div className="font-medium text-accent mb-1">Towards benign</div><ul className="space-y-1">{e.top_towards_benign.slice(0, 4).map((x: any) => <li key={x.feature}><strong>{x.label}</strong> ({x.value.toPrecision(3)}): {x.meaning}.</li>)}{!e.top_towards_benign.length && <li className="text-muted">None.</li>}</ul></div>
      </div>
      {model === primary && (
        <details className="mt-5"><summary className="cursor-pointer text-sm font-medium">SHAP force plot and waterfall plot images (shap library, primary model)</summary>
          {/* eslint-disable @next/next/no-img-element */}
          <img src={`/api/figures/shap_force_case_${c.id}.png`} alt={`SHAP force plot, case ${c.id}`} className="mt-3 max-w-full border border-line rounded" />
          <img src={`/api/figures/shap_waterfall_case_${c.id}.png`} alt={`SHAP waterfall plot, case ${c.id}`} className="mt-3 max-w-full md:max-w-xl border border-line rounded" />
        </details>)}
    </div>
  );
}

function AnySample({ model }: { model: string }) {
  const samples = useApi("/samples?split=test");
  const [id, setId] = useState("");
  const [res, setRes] = useState<any>(null); const [err, setErr] = useState<string | null>(null); const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (id === "" || !model) return;
    setBusy(true); setErr(null);
    api(`/samples/${id}`).then((s) => api("/predict", { method: "POST", body: JSON.stringify({ model, features: s.features }) }))
      .then(setRes).catch((e) => setErr(e.message)).finally(() => setBusy(false));
  }, [id, model]);
  return (
    <div>
      <select aria-label="Test sample" className="input max-w-xs" value={id} onChange={(e) => setId(e.target.value)}>
        <option value="">Select a test sample…</option>
        {samples.data?.samples.map((s: any) => <option key={s.sample_id} value={s.sample_id}>#{s.sample_id}</option>)}
      </select>
      {err && <div className="mt-4"><ErrorState message={err} /></div>}
      {busy && <Loading label="Computing SHAP values…" />}
      {res && !busy && (
        <div className="mt-4">
          <p className="text-sm">Score <strong>{pct(res.malignant_probability)}</strong> vs threshold {pct(res.threshold)} → <strong>{res.flagged ? "flagged" : "not flagged"}</strong>.</p>
          <p className="text-sm mt-2 max-w-3xl leading-relaxed">{res.explanation.plain_language}</p>
          <ContribBars units={res.explanation.units} items={res.explanation.contributions.filter((x: any) => Math.abs(x.shap) > 1e-9).slice(0, 10).map((x: any) => ({ label: x.feature, shap: x.shap, value: x.value }))} />
        </div>)}
    </div>
  );
}
