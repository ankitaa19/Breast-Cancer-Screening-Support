"use client";
import { useEffect, useMemo, useState } from "react";
import { CheckCircle2, Eraser, FlaskConical, Loader2, Siren } from "lucide-react";
import { ContribBars } from "@/components/charts";
import { Async, Callout, ErrorState, ModelTabs, PageHeader, Section } from "@/components/ui";
import { MEASUREMENTS, api, featName, pct, useApi } from "@/lib/api";

type Vals = Record<string, string>;

export default function Screening() {
  const models = useApi("/models");
  const samples = useApi("/samples?split=test");
  const ranges = useApi("/feature-ranges");
  const ds = useApi("/dataset");
  const [model, setModel] = useState<string>("");
  const [vals, setVals] = useState<Vals>({});
  const [loaded, setLoaded] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [fieldErrs, setFieldErrs] = useState<Record<string, string>>({});

  useEffect(() => { if (models.data && !model) setModel(models.data.primary_model); }, [models.data, model]);
  const rangeOf = useMemo(() => Object.fromEntries((ranges.data ?? []).map((r: any) => [r.feature, r])), [ranges.data]);

  async function loadSample(id: number) {
    setErr(null); setResult(null);
    try {
      const s = await api(`/samples/${id}`);
      setVals(Object.fromEntries(Object.entries<number>(s.features).map(([k, v]) => [k, String(v)])));
      setLoaded(s); setFieldErrs({});
    } catch (e: any) { setErr(e.message); }
  }

  async function run() {
    setErr(null);
    const fe: Record<string, string> = {}; const feats: Record<string, number> = {};
    for (const m of MEASUREMENTS) for (const k of ["mean", "se", "worst"] as const) {
      const f = featName(m, k); const raw = (vals[f] ?? "").trim();
      const x = Number(raw);
      if (raw === "") fe[f] = "required";
      else if (!Number.isFinite(x)) fe[f] = "not a number";
      else if (x < 0) fe[f] = "cannot be negative";
      else feats[f] = x;
    }
    setFieldErrs(fe);
    if (Object.keys(fe).length) { setErr(`${Object.keys(fe).length} field(s) need attention. Enter all 30 values, or load a sample.`); return; }
    setBusy(true);
    try { setResult(await api("/predict", { method: "POST", body: JSON.stringify({ model, features: feats }) })); }
    catch (e: any) { setErr(e.message); setResult(null); }
    finally { setBusy(false); }
  }

  const edited = (f: string) => loaded && String(loaded.features[f]) !== vals[f];

  return (
    <div className="space-y-6">
      <PageHeader title="Patient screening" lead="Enter the 30 measurements from a fine-needle aspirate, or load a sample from the dataset, then run the model. The result shows a malignancy score, the review decision, and the measurements behind it." />
      <Callout tone="warn">Educational prototype. Samples come from a public research dataset, not from real patients. Results must not be used for clinical decisions.</Callout>

      <Section title="1 · Choose model and input" right={<div className="flex flex-wrap items-center gap-2">
        {models.data && <ModelTabs models={models.data.models} value={model} onChange={(k) => { setModel(k); setResult(null); }} />}</div>}
        hint="Load a held-out test sample for a demonstration. The dataset label is shown only after loading, and the model never sees it.">
        <div className="flex flex-wrap gap-3 items-end mb-5">
          <label className="text-sm">
            <span className="block text-xs text-muted mb-1">Dataset sample (test split)</span>
            <select className="input min-w-[16rem]" value={loaded?.sample_id ?? ""} disabled={!samples.data}
              onChange={(e) => e.target.value !== "" && loadSample(Number(e.target.value))}>
              <option value="">{samples.loading ? "Loading samples…" : "Select a sample…"}</option>
              {samples.data?.samples.map((s: any) => (
                <option key={s.sample_id} value={s.sample_id}>#{s.sample_id}{s.case ? ` · Case ${s.case}` : ""}</option>))}
            </select>
          </label>
          <button className="btn btn-ghost" onClick={() => { setVals({}); setLoaded(null); setResult(null); setFieldErrs({}); setErr(null); }}><Eraser className="h-4 w-4" /> Clear</button>
          {loaded && <span className="text-sm text-muted pb-2">Loaded sample #{loaded.sample_id} ({loaded.split} split). Dataset label: <strong className="text-ink">{loaded.dataset_label}</strong></span>}
        </div>
        {samples.error && <ErrorState message={samples.error} onRetry={samples.reload} />}

        <div className="overflow-x-auto -mx-1 px-1">
          <table className="w-full min-w-[640px]">
            <thead><tr><th className="th">Measurement</th><th className="th">Mean</th><th className="th">Standard error</th><th className="th">Worst (largest)</th></tr></thead>
            <tbody>
              {MEASUREMENTS.map((m) => (
                <tr key={m} className="border-t border-line align-top">
                  <td className="td pt-3 capitalize">{m}</td>
                  {(["mean", "se", "worst"] as const).map((k) => {
                    const f = featName(m, k); const r = rangeOf[f];
                    return (
                      <td key={k} className="py-1.5 pr-3">
                        <input aria-label={f} inputMode="decimal" className={`input ${fieldErrs[f] ? "!border-alert" : edited(f) ? "!border-warn" : ""}`}
                          value={vals[f] ?? ""} placeholder={r ? `${r.min.toPrecision(3)}–${r.max.toPrecision(3)}` : ""}
                          onChange={(e) => { setVals({ ...vals, [f]: e.target.value }); setResult(null); }} />
                        {fieldErrs[f] && <div className="text-[11px] text-alert mt-0.5">{fieldErrs[f]}</div>}
                      </td>);
                  })}
                </tr>))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-muted mt-2">Placeholders show the range seen in the dataset. Edited values are outlined in amber.</p>
        {err && <div className="mt-4"><ErrorState message={err} /></div>}
        <div className="mt-5">
          <button className="btn btn-primary" onClick={run} disabled={busy || !model}>
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FlaskConical className="h-4 w-4" />} {busy ? "Running…" : "Run prediction"}
          </button>
        </div>
      </Section>

      {result && <Result r={result} loaded={loaded} prevalence={ds.data?.pct_malignant} />}
    </div>
  );
}

function Result({ r, loaded, prevalence }: { r: any; loaded: any; prevalence?: number }) {
  const flagged = r.flagged; const e = r.explanation;
  const items = [...e.contributions].filter((c: any) => Math.abs(c.shap) > 1e-9).slice(0, 10);
  return (
    <Section title="2 · Result" hint={`${r.model_name} · prediction computed by the backend model service`}>
      <div className={`rounded-lg p-5 flex gap-4 items-start ${flagged ? "bg-alert-soft border border-alert/40" : "bg-safe-soft border border-safe/40"}`}>
        {flagged ? <Siren className="h-7 w-7 text-alert shrink-0" /> : <CheckCircle2 className="h-7 w-7 text-safe shrink-0" />}
        <div>
          <div className="font-serif text-2xl font-semibold">{flagged ? "Flag for urgent pathologist review" : "Below the review threshold"}</div>
          <p className="text-sm mt-1 max-w-2xl">{r.interpretation}</p>
        </div>
      </div>

      <div className="grid gap-6 md:grid-cols-3 mt-6">
        <div><div className="text-xs text-muted">Model malignancy score</div><div className="font-serif text-4xl font-semibold mt-1">{pct(r.malignant_probability, 1)}</div><div className="text-xs text-muted mt-1">{r.probability_kind}</div></div>
        <div><div className="text-xs text-muted">Decision threshold</div><div className="font-serif text-4xl font-semibold mt-1">{pct(r.threshold, 1)}</div><div className="text-xs text-muted mt-1">flag when score ≥ threshold</div></div>
        <div><div className="text-xs text-muted">Predicted class</div><div className="text-sm font-medium mt-2">{r.predicted_class}</div>
          <div className="text-xs text-muted mt-1">Urgent review recommended: <strong className="text-ink">{r.urgent_review_recommended ? "Yes" : "No"}</strong></div></div>
      </div>

      <div className="mt-6">
        <div className="relative h-3 rounded-full bg-paper border border-line overflow-hidden" role="img" aria-label={`Score ${pct(r.malignant_probability)} against threshold ${pct(r.threshold)}`}>
          <div className={`absolute inset-y-0 left-0 ${flagged ? "bg-alert" : "bg-safe"}`} style={{ width: `${Math.max(1, r.malignant_probability * 100)}%` }} />
          <div className="absolute inset-y-0 w-0.5 bg-ink" style={{ left: `${r.threshold * 100}%` }} />
        </div>
        <div className="relative h-5 text-[11px] text-muted"><span className="absolute -translate-x-1/2" style={{ left: `${Math.min(Math.max(r.threshold * 100, 6), 94)}%` }}>threshold {pct(r.threshold)}</span></div>
      </div>

      <div className="mt-4 grid gap-3">
        <Callout tone="info"><strong>Model score is not a clinical risk.</strong> The percentage is the model's raw output on a dataset where {prevalence ? `${prevalence}%` : "a large share"} of samples are malignant. It has not been calibrated against real-world outcomes, so it must not be read as the patient's chance of having cancer.</Callout>
        {!flagged && <Callout tone="warn"><strong>Not flagged does not mean cancer is absent.</strong> Every sample still receives a pathologist's review. The threshold trades a small risk of misses for fewer unnecessary referrals.</Callout>}
        {r.warnings.map((w: string) => <Callout key={w} tone="alert">{w}</Callout>)}
        {loaded && <p className="text-xs text-muted">Sample #{loaded.sample_id}: dataset label is <strong>{loaded.dataset_label}</strong>. The model {flagged === (loaded.dataset_label === "malignant") ? "agrees with" : "disagrees with"} the label at this threshold.</p>}
      </div>

      <h3 className="text-lg font-semibold mt-8">Why the model gave this score</h3>
      <p className="text-sm leading-relaxed mt-2 max-w-3xl">{e.plain_language}</p>
      <p className="text-xs text-muted mt-2">Bars show SHAP contributions ({e.units}). Red bars push towards malignant, blue bars towards benign. The model uses {e.features_used_by_model.length} of 30 features; the others contribute nothing.</p>
      <ContribBars items={items.map((c: any) => ({ label: c.feature, shap: c.shap, value: c.value }))} units={e.units} />
    </Section>
  );
}
