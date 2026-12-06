"use client";
import { useCallback, useEffect, useState } from "react";

// All data on every page comes from the FastAPI backend through these calls.
export async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers || {}) } });
  } catch {
    throw new Error("Cannot reach the backend API. Start it with: cd backend && uvicorn app.main:app --port 8000");
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const j = await res.json();
      if (typeof j.detail === "string") msg = j.detail;
      else if (Array.isArray(j.detail)) msg = j.detail.map((d: any) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
    } catch {}
    if (res.status === 500 || res.status === 502 || res.status === 504)
      msg = "The backend is not responding. Start it with: cd backend && uvicorn app.main:app --port 8000";
    throw new Error(msg);
  }
  return res.json();
}

export function useApi<T = any>(path: string | null) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(!!path);
  const load = useCallback(() => {
    if (!path) return;
    setLoading(true); setError(null);
    api<T>(path).then(setData).catch((e) => setError(e.message)).finally(() => setLoading(false));
  }, [path]);
  useEffect(load, [load]);
  return { data, error, loading, reload: load };
}

export const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;
export const num = (v: number, d = 3) => (Math.abs(v) >= 100 ? v.toFixed(1) : Number(v.toPrecision(d)).toString());
export const MODEL_COLORS: Record<string, string> = { logistic_regression: "#2F6FDE", svm: "#0F9D8A", decision_tree: "#C9820F" };
export const MODEL_SHORT: Record<string, string> = { logistic_regression: "Logistic Regression", svm: "SVM", decision_tree: "Decision Tree" };
export const MEASUREMENTS = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity", "concave points", "symmetry", "fractal dimension"];
export const featName = (m: string, kind: "mean" | "se" | "worst") => (kind === "mean" ? `mean ${m}` : kind === "worst" ? `worst ${m}` : `${m} error`);
