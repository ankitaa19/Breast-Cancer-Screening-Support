"use client";
import { AlertTriangle, Info, Loader2, RefreshCw } from "lucide-react";
import type { ReactNode } from "react";

export function PageHeader({ title, lead }: { title: string; lead?: ReactNode }) {
  return (
    <header className="mb-8 max-w-3xl">
      <h1 className="text-3xl md:text-4xl font-semibold leading-tight">{title}</h1>
      {lead && <p className="mt-3 text-muted leading-relaxed">{lead}</p>}
    </header>
  );
}

export function Section({ title, hint, children, right }: { title: string; hint?: ReactNode; children: ReactNode; right?: ReactNode }) {
  return (
    <section className="card p-5 md:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
        <div className="max-w-2xl">
          <h2 className="text-xl font-semibold">{title}</h2>
          {hint && <p className="mt-1 text-sm text-muted leading-relaxed">{hint}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  );
}

export function Loading({ label = "Loading results from the model service…" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-3 text-muted py-10 justify-center">
      <Loader2 className="h-5 w-5 animate-spin" /> <span className="text-sm">{label}</span>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="card border-alert/40 bg-alert-soft p-5 flex gap-3 items-start">
      <AlertTriangle className="h-5 w-5 text-alert mt-0.5 shrink-0" />
      <div className="text-sm">
        <p className="font-medium">Could not load data</p>
        <p className="mt-1 text-ink/80 break-words">{message}</p>
        {onRetry && (
          <button onClick={onRetry} className="btn btn-ghost mt-3"><RefreshCw className="h-4 w-4" /> Try again</button>
        )}
      </div>
    </div>
  );
}

export function Async<T>({ state, children }: { state: { data: T | null; error: string | null; loading: boolean; reload: () => void }; children: (d: T) => ReactNode }) {
  if (state.error) return <ErrorState message={state.error} onRetry={state.reload} />;
  if (state.loading || !state.data) return <Loading />;
  return <>{children(state.data)}</>;
}

export function Callout({ tone = "info", children }: { tone?: "info" | "warn" | "alert" | "safe"; children: ReactNode }) {
  const t = { info: "bg-accent-soft border-accent/30", warn: "bg-warn-soft border-warn/40", alert: "bg-alert-soft border-alert/40", safe: "bg-safe-soft border-safe/40" }[tone];
  return (
    <div className={`rounded-md border px-4 py-3 text-sm leading-relaxed flex gap-3 ${t}`}>
      <Info className="h-4 w-4 mt-0.5 shrink-0 opacity-70" /> <div>{children}</div>
    </div>
  );
}

export function Metric({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: "alert" | "safe" | "warn" }) {
  const c = tone === "alert" ? "text-alert" : tone === "safe" ? "text-safe" : tone === "warn" ? "text-warn" : "text-ink";
  return (
    <div className="min-w-0">
      <div className="text-xs text-muted">{label}</div>
      <div className={`font-serif text-3xl font-semibold mt-1 ${c}`}>{value}</div>
      {sub && <div className="text-xs text-muted mt-1">{sub}</div>}
    </div>
  );
}

export function ModelTabs({ models, value, onChange }: { models: { key: string; display_name: string }[]; value: string; onChange: (k: string) => void }) {
  return (
    <div role="tablist" aria-label="Model" className="inline-flex rounded-md border border-line bg-white p-0.5 flex-wrap">
      {models.map((m) => (
        <button key={m.key} role="tab" aria-selected={value === m.key} onClick={() => onChange(m.key)}
          className={`px-3 py-1.5 text-sm rounded transition-colors ${value === m.key ? "bg-ink text-white" : "text-ink hover:bg-paper"}`}>
          {m.display_name.replace(" (RBF)", "").replace("Support Vector Machine", "SVM")}
        </button>
      ))}
    </div>
  );
}
