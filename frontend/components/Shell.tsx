"use client";
import { BarChart3, FileText, LayoutDashboard, Lightbulb, Menu, Network, Stethoscope, X } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

const NAV = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/screening", label: "Patient screening", icon: Stethoscope },
  { href: "/explainability", label: "Explainability", icon: Lightbulb },
  { href: "/models", label: "Model comparison", icon: BarChart3 },
  { href: "/features", label: "Feature analysis", icon: Network },
  { href: "/about", label: "Clinical brief", icon: FileText },
];

export default function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const [open, setOpen] = useState(false);
  const nav = (
    <nav aria-label="Main" className="flex flex-col gap-1">
      {NAV.map(({ href, label, icon: Icon }) => {
        const active = href === "/" ? path === "/" : path.startsWith(href);
        return (
          <Link key={href} href={href} onClick={() => setOpen(false)} aria-current={active ? "page" : undefined}
            className={`flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors ${active ? "bg-ink text-white" : "text-ink hover:bg-white"}`}>
            <Icon className="h-4 w-4" /> {label}
          </Link>
        );
      })}
    </nav>
  );
  const brand = (
    <div>
      <div className="font-serif text-xl font-semibold leading-none">OncoScreen AI</div>
      <div className="text-xs text-muted mt-1">Educational research prototype</div>
    </div>
  );
  return (
    <div className="min-h-screen md:flex">
      <aside className="hidden md:flex md:w-64 shrink-0 flex-col gap-8 border-r border-line bg-paper px-4 py-6 sticky top-0 h-screen">
        {brand}
        {nav}
        <p className="mt-auto text-xs text-muted leading-relaxed">
          Not a medical device. No clinical validation or regulatory approval. A pathologist makes every diagnosis.
        </p>
      </aside>
      <div className="md:hidden sticky top-0 z-20 flex items-center justify-between border-b border-line bg-paper px-4 py-3">
        {brand}
        <button aria-label={open ? "Close menu" : "Open menu"} aria-expanded={open} onClick={() => setOpen(!open)} className="btn btn-ghost !px-2">
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>
      {open && <div className="md:hidden border-b border-line bg-paper px-4 pb-4 z-10">{nav}</div>}
      <main className="flex-1 min-w-0 px-4 md:px-10 py-8 md:py-10 max-w-[1200px]">{children}</main>
    </div>
  );
}
