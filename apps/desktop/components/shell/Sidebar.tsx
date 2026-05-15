"use client";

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
import { useRuntimeStatus } from "@/components/runtime/RuntimeStatusContext";

const NAV = [
  { href: "/chat", label: "Chat", icon: MessageCircle },
  { href: "/models", label: "Models", icon: Box },
  { href: "/memory", label: "Memory", icon: Database },
  { href: "/skills", label: "Skills", icon: Zap },
  { href: "/agents", label: "Agents", icon: UserRound },
  { href: "/security", label: "Security", icon: Shield },
  { href: "/settings", label: "Settings", icon: Settings },
];

function normalizeServiceState(status: string): "ok" | "warn" | "bad" {
  const value = String(status || "").toLowerCase();
  if (value === "ok" || value === "running" || value === "ready" || value === "healthy") {
    return "ok";
  }
  if (value === "degraded" || value === "unknown" || value === "" ) {
    return "warn";
  }
  return "bad";
}

export function Sidebar({ active }: { active: string }): JSX.Element {
  const runtime = useRuntimeStatus();
  const services = Object.entries(runtime.services || {});
  const hasServices = services.length > 0;

  const headerState: "ok" | "warn" | "bad" =
    runtime.state === "healthy" ? "ok" : runtime.state === "offline" ? "bad" : "warn";
  const headerLabel =
    runtime.state === "healthy" ? "Healthy" : runtime.state === "offline" ? "Offline" : "Degraded";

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
              <StatusDot state={headerState} />
              {headerLabel}
            </span>
          </div>
          <div className="runtime-row">
            <span>Local services</span>
            <span className="runtime-badge">
              {hasServices ? `${services.length} tracked` : "No service data"}
            </span>
          </div>
          {hasServices
            ? services.slice(0, 4).map(([service, value]) => (
              <div key={service} className="runtime-row">
                <span>{service}</span>
                <span className="runtime-state">
                  <StatusDot state={runtime.state === "offline" ? "bad" : normalizeServiceState(value)} />
                  {runtime.state === "offline" ? "Offline" : normalizeLabel(String(value))}
                </span>
              </div>
            ))
            : (
              <div className="runtime-row">
                <span>Runtime</span>
                <span className="runtime-state">
                  <StatusDot state={runtime.state === "offline" ? "bad" : "warn"} />
                  {runtime.state === "offline" ? "Offline" : "Collecting"}
                </span>
              </div>
            )}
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
