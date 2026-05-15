import {
  BarChart3,
  BookOpen,
  Bot,
  Boxes,
  Bug,
  CalendarClock,
  Code2,
  Database,
  FileText,
  Folder,
  GitBranch,
  Globe2,
  Network,
  Search,
  Shield,
  Sparkles,
  UserRound,
  Zap,
} from "lucide-react";

type Tone = "blue" | "purple" | "green" | "orange" | "red" | "gray";

export function IconTile({ label, tone = "blue" }: { label: string; tone?: Tone }): JSX.Element {
  const normalized = label.toLowerCase();
  const Icon =
    normalized.includes("github") ? GitBranch :
    normalized.includes("repo") || normalized.includes("folder") ? Folder :
    normalized.includes("doc") || normalized.includes("note") ? FileText :
    normalized.includes("web") || normalized.includes("research") ? Globe2 :
    normalized.includes("code") ? Code2 :
    normalized.includes("debug") || normalized.includes("test") ? Bug :
    normalized.includes("memory") || normalized.includes("graph") ? Database :
    normalized.includes("agent") ? Bot :
    normalized.includes("skill") ? Sparkles :
    normalized.includes("security") || normalized.includes("audit") ? Shield :
    normalized.includes("schedule") || normalized.includes("calendar") ? CalendarClock :
    normalized.includes("model") ? Boxes :
    normalized.includes("search") ? Search :
    normalized.includes("task") || normalized.includes("plan") ? BookOpen :
    normalized.includes("integrat") || normalized.includes("api") ? GitBranch :
    normalized.includes("network") ? Network :
    normalized.includes("run") || normalized.includes("automation") ? Zap :
    normalized.includes("data") || normalized.includes("chart") ? BarChart3 :
    UserRound;
  return <span className={`icon-tile ${tone}`}><Icon size={21} strokeWidth={1.8} /></span>;
}

export function ProgressBar({ value, tone = "blue" }: { value: number; tone?: Tone }): JSX.Element {
  const width = `${Math.max(0, Math.min(100, value))}%`;
  return (
    <span className="progress-bar">
      <i className={tone} style={{ width }} />
    </span>
  );
}

export function Toggle({ checked, label }: { checked: boolean; label?: string }): JSX.Element {
  return (
    <span className="toggle-wrap">
      <span className={`toggle ${checked ? "on" : ""}`} aria-hidden="true">
        <i />
      </span>
      {label ? <span>{label}</span> : null}
    </span>
  );
}

export function MiniSparkline({ tone = "blue" }: { tone?: Tone }): JSX.Element {
  const points = "2,26 18,22 34,17 50,20 66,12 82,15 98,8";
  return (
    <svg className={`sparkline ${tone}`} viewBox="0 0 100 34" aria-hidden="true">
      <polyline points={points} fill="none" stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}

export function DonutChart({
  value,
  tone = "blue",
  label,
}: {
  value: number;
  tone?: Tone;
  label: string;
}): JSX.Element {
  const offset = 100 - Math.max(0, Math.min(100, value));
  return (
    <div className="donut-wrap">
      <svg className={`donut ${tone}`} viewBox="0 0 42 42" aria-hidden="true">
        <circle className="donut-track" cx="21" cy="21" r="15.9" />
        <circle className="donut-fill" cx="21" cy="21" r="15.9" strokeDasharray="100 100" strokeDashoffset={offset} />
      </svg>
      <span>
        <strong>{label}</strong>
        <small>Total</small>
      </span>
    </div>
  );
}

