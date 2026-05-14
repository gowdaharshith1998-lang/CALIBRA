"use client";

import {
  ChevronDown,
  Command,
  Cpu,
  Menu,
  Network,
  Plus,
  Search,
  Settings,
  Sparkles,
} from "lucide-react";
import Link from "next/link";
import { Badge } from "@/components/ui/Badge";
import { StatusDot } from "@/components/ui/StatusDot";

function mapStatusTone(status: string): "ok" | "warn" | "bad" {
  const normalized = String(status || "").toLowerCase();
  if (normalized === "ok" || normalized === "running" || normalized === "ready") {
    return "ok";
  }
  if (normalized === "degraded" || normalized === "unknown") {
    return "warn";
  }
  return "bad";
}

export function Topbar({
  title,
  status,
  activeModelName,
}: {
  title: string;
  status: string;
  activeModelName?: string | null;
}): JSX.Element {
  const normalized = status || "unknown";
  const tone = mapStatusTone(normalized);
  const showModelPicker = title === "Chat" || title === "Models";
  const showMemoryPicker = title === "Memory";
  const modelLabel = activeModelName || "No active model";

  return (
    <header className={`topbar ${showModelPicker || showMemoryPicker ? "" : "topbar-plain"}`}>
      {showModelPicker ? (
        <Link href="/models" className="topbar-model" aria-label="Active model">
          <Cpu size={16} />
          <span>{modelLabel}</span>
          <small>Local</small>
          <ChevronDown size={14} />
        </Link>
      ) : null}
      {showMemoryPicker ? (
        <div className="topbar-cluster">
          <Link href="/memory" className="topbar-model" aria-label="Memory graph view">
            <Network size={16} />
            <span>Memory Graph</span>
            <ChevronDown size={14} />
          </Link>
          <Link href="/chat?q=Remember%20this%3A%20" className="topbar-model topbar-new">
            <Plus size={15} />
            <span>New</span>
          </Link>
        </div>
      ) : null}
      <form
        className="command-bar"
        onSubmit={(event) => {
          event.preventDefault();
          const form = new FormData(event.currentTarget);
          const q = String(form.get("q") || "").trim();
          if (q) {
            window.location.href = `/chat?q=${encodeURIComponent(q)}`;
          }
        }}
      >
        <Search size={16} className="command-icon" />
        <input name="q" aria-label={`Search ${title}`} placeholder="Search or run a command..." />
        <kbd><Command size={11} />K</kbd>
      </form>
      <div className="topbar-actions">
        <Badge tone={tone === "ok" ? "ok" : tone === "warn" ? "warn" : "bad"}>
          <StatusDot state={tone} />
          {tone === "ok" ? "Graph Engine" : tone === "warn" ? "Runtime Checking" : "Runtime Offline"}
          {tone === "ok" ? <span className="badge-tail">Active</span> : null}
        </Badge>
        <Link href="/agents" className="icon-button" aria-label="Open focus tools"><Sparkles size={17} /></Link>
        <Link href="/settings" className="icon-button" aria-label="Open settings"><Settings size={17} /></Link>
        <Link href="/memory" className="icon-button" aria-label="Open memory"><Network size={17} /></Link>
        <Link href="/skills" className="icon-button" aria-label="Open tools and skills"><Menu size={19} /></Link>
      </div>
    </header>
  );
}
