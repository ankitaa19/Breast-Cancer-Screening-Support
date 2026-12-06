"use client";
import { Async, Callout, PageHeader, Section } from "@/components/ui";
import { pct, useApi } from "@/lib/api";

export default function About() {
  const o = useApi("/overview");
  return (
    <div className="space-y-6">
      <PageHeader title="Clinical brief" lead="What this tool does, what it cannot do, and who is responsible. Readable in about two minutes." />
      <Async state={o}>{(d: any) => {
        const p = d.primary, t = p.test, ds = d.dataset;
        return (
          <>
            <Section title="Why malignant recall matters">
              <div className="text-sm leading-relaxed max-w-3xl space-y-3">
                <p><strong>Recall</strong> is the share of truly malignant samples the tool flags. A <strong>false negative</strong> is a malignant sample that is not flagged: treatment can be delayed. A <strong>false positive</strong> is a benign sample that is flagged: a pathologist spends extra time and the patient may worry, but the sample is reviewed and cleared.</p>
                <p>Accuracy hides this. In this dataset {ds.pct_benign}% of samples are benign, so a model that never flagged anything would still be {ds.pct_benign}% accurate while missing every cancer. Recall on malignant cases is therefore the primary metric.</p>
                <p>Raising recall costs precision. On the test set this model flags {t.n_flagged} samples at threshold {p.threshold.toFixed(3)}; {t.fp} of them are benign (precision {pct(t.precision)}). It missed {t.fn} of {t.tp + t.fn} malignant samples (recall {pct(t.recall)}), so the 98% target was {p.test_target_met ? "met" : "not met"} on this test set.</p>
              </div>
            </Section>
            <Section title="How the screening workflow works">
              <ol className="list-decimal pl-5 space-y-2 text-sm leading-relaxed max-w-3xl">
                <li>The lab measures 30 features of cell nuclei from a fine-needle aspirate.</li>
                <li>The model returns a malignancy score and compares it with the review threshold.</li>
                <li>Scores at or above the threshold are flagged and moved to the front of the pathologist&apos;s queue.</li>
                <li>SHAP shows which measurements raised or lowered the score.</li>
                <li>The pathologist reviews every sample, flagged or not, and signs the final report.</li>
              </ol>
            </Section>
            <div className="grid gap-6 lg:grid-cols-2">
              <Section title="Right to explanation">
                <p className="text-sm leading-relaxed">Anyone affected by a model-assisted decision should be able to learn why the model flagged or did not flag their sample, in terms a clinician can check. This prototype shows per-sample SHAP contributions and a plain-language summary. These describe how the model weighed measurements. They are not proof of biological cause and do not replace the clinician&apos;s own reasoning.</p>
              </Section>
              <Section title="Pathologist accountability">
                <p className="text-sm leading-relaxed">The pathologist, not the software, is accountable for the diagnosis. The tool only changes review order and provides a second opinion on the measurements. A flag is not a diagnosis, and no flag is not a clearance. Overriding the model, in either direction, is the pathologist&apos;s decision.</p>
              </Section>
            </div>
            <Section title="Dataset limitations">
              <ul className="list-disc pl-5 space-y-2 text-sm leading-relaxed max-w-3xl">
                <li>{ds.n_samples} samples from one public dataset, collected at one institution; it is unknown whether results transfer to other labs, scanners or populations.</li>
                <li>{ds.pct_malignant}% malignant, much higher than in a real screening population. Precision on real populations would be lower.</li>
                <li>The test set holds {t.tp + t.fn} malignant samples. One miss changes recall by about {pct(1 / (t.tp + t.fn))}; the 95% interval is {pct(t.recall_ci95[0])}–{pct(t.recall_ci95[1])}.</li>
                <li>Features are pre-computed nuclear measurements, not images. Measurement variation between labs is not tested.</li>
                <li>No information on patient age, history or subtype is used.</li>
              </ul>
            </Section>
            <Section title="Ethical and clinical limitations">
              <ul className="list-disc pl-5 space-y-2 text-sm leading-relaxed max-w-3xl">
                <li>Not a medical device. No clinical validation, no regulatory approval, no prospective study.</li>
                <li>The malignancy score is uncalibrated and must not be quoted to patients as their risk.</li>
                <li>Automation bias: staff may over-trust a &quot;not flagged&quot; result. The interface states that it is not proof of absence.</li>
                <li>Fairness across age groups, ethnicities and sites has not been assessed because the data contain no such attributes.</li>
                <li>SHAP values can be unstable for correlated features, and show model behaviour only.</li>
              </ul>
              <div className="mt-4"><Callout tone="warn">{d.meta.disclaimer}</Callout></div>
            </Section>
          </>);
      }}</Async>
    </div>
  );
}
