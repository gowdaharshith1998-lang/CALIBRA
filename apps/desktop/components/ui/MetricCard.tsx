import {
  Activity,
  BarChart3,
  Boxes,
  CalendarClock,
  CheckCircle2,
  Database,
  Shield,
  Sparkles,
  TrendingUp,
  Zap,
} from "lucide-react";

const METRIC_ICONS = {
  agents: Activity,
  automations: Zap,
  model: Boxes,
  models: Boxes,
  skills: Sparkles,
  memory: Database,
  success: BarChart3,
  rate: BarChart3,
  updates: CalendarClock,
  scheduled: CalendarClock,
  approvals: Shield,
  saved: TrendingUp,
  active: CheckCircle2,
} as const;

function IconForMetric({ label, size = 22 }: { label: string; size?: number }): JSX.Element {
  const normalized = label.toLowerCase();
  const entry = Object.entries(METRIC_ICONS).find(([key]) => normalized.includes(key));
  const Icon = entry?.[1] ?? BarChart3;
  return <Icon size={size} strokeWidth={1.8} />;
}

export function MetricCard({
  label,
  value,
  detail,
  tone = "blue",
}: {
  label: string;
  value: string | number;
  detail?: string;
  tone?: "blue" | "purple" | "green" | "orange" | "red";
}): JSX.Element {
  return (
    <div className="metric-card">
      <span className={`metric-icon ${tone}`}><IconForMetric label={label} /></span>
      <div>
        <div className="metric-label">{label}</div>
        <div className={`metric-value ${String(value).length > 8 ? "long" : ""}`}>{value}</div>
        {detail ? <div className="metric-detail">{detail}</div> : null}
      </div>
    </div>
  );
}
