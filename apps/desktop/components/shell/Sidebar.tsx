import Link from "next/link";
import {
  Box,
  Bot,
  Database,
  Hexagon,
  MessageCircle,
  Settings,
  Shield,
  UserRound,
  Zap,
} from "lucide-react";
import { StatusDot } from "@/components/ui/StatusDot";

const NAV = [
  { href: "/chat", label: "Chat", icon: MessageCircle },
  { href: "/models", label: "Models", icon: Box },
  { href: "/memory", label: "Memory", icon: Database },
  { href: "/skills", label: "Skills", icon: Zap },
  { href: "/agents", label: "Agents", icon: UserRound },
  { href: "/security", label: "Security", icon: Shield },
  { href: "/settings", label: "Settings", icon: Settings },
];

function normalizeStatus(status: string): "ok" | "warn" | "bad" {
  const value = String(status || "").toLowerCase();
  if (value === "ok" || value === "running" || value === "ready") {
    return "ok";
  }
  if (value === "degraded" || value === "unknown") {
    return "warn";
  }
  return "bad";
}

export function Sidebar({
  active,
  runtimeStatus,
  runtimeServices,
}: {
  active: string;
  runtimeStatus: string;
  runtimeServices?: Record<string, string>;
}): JSX.Element {
  const statusState = normalizeStatus(runtimeStatus);
  const services = Object.entries(runtimeServices || {});

  const hasServices = services.length > 0;

  function normalizeLabel(value: string): string {
    return value
      ? `${value[0]?.toUpperCase()}${value.slice(1)}`
      : "Unknown";
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <span className="brand-mark"><Hexagon size={18} /></span>
        <span>Calibra</span>
        <small className="version-tag">v0.2.0</small>
      </div>

      <nav className="sidebar-nav" aria-label="Primary">
        {NAV.map((item) => {
          const Icon = item.icon;
          return (
          <Link
            key={item.href}
            href={item.href}
            className={`sidebar-link ${active.startsWith(item.href) ? "active" : ""}`}
          >
            <span className="nav-icon"><Icon size={19} strokeWidth={1.8} /></span>
            <span>{item.label}</span>
          </Link>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <section className="runtime-card" aria-label="Local runtime status">
          <div className="runtime-heading">
            <span>LOCAL RUNTIME</span>
            <span className="runtime-state">
              <StatusDot state={statusState} />
              {statusState === "ok" ? "Healthy" : statusState === "warn" ? "Checking" : "Offline"}
            </span>
          </div>
          <div className="runtime-row">
            <span>Local services</span>
            <span className="runtime-badge">
              {hasServices ? `${services.length} tracked` : "No service data"}
            </span>
          </div>
          {hasServices
            ? services.slice(0, 3).map(([service, value]) => (
              <div key={service} className="runtime-row">
                <span>{service}</span>
                <span className="runtime-state">
                  <StatusDot state={normalizeStatus(value)} />
                  {normalizeLabel(String(value))}
                </span>
              </div>
            ))
            : (
              <div className="runtime-row">
                <span>Runtime</span>
                <span className="runtime-state"><StatusDot state="warn" />Collecting</span>
              </div>
            )}
          <div className="runtime-row">
            <span>Graph Engine</span>
            <span className="runtime-state"><StatusDot state="ok" />Active</span>
          </div>
        </section>

        <div className="operator-card">
          <span className="avatar"><Bot size={20} /></span>
          <span>
            <strong>Alex</strong>
            <small>Operator</small>
          </span>
          <span className="kebab">...</span>
        </div>
      </div>
    </aside>
  );
}
