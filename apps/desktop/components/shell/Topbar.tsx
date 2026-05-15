"use client";

import {
  ChevronDown,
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
import { useRuntimeStatus } from "@/components/runtime/RuntimeStatusContext";

export function Topbar({
  title,
  activeModelName,
}: {
  title: string;
  activeModelName?: string | null;
}): JSX.Element {
  const runtime = useRuntimeStatus();
  const tone: "ok" | "warn" | "bad" =
    runtime.state === "healthy" ? "ok" : runtime.state === "offline" ? "bad" : "warn";
  const badgeLabel =
    runtime.state === "healthy"
      ? "Runtime Healthy"
      : runtime.state === "offline"
        ? "Runtime Offline"
        : "Runtime Degraded";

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
        <input
          name="q"
          aria-label={`Ask Calibra from ${title}`}
          placeholder="Type a question to send to chat..."
        />
      </form>
      <div className="topbar-actions">
        <Badge tone={tone}>
          <StatusDot state={tone} />
          {badgeLabel}
        </Badge>
        <Link href="/agents" className="icon-button" aria-label="Open focus tools"><Sparkles size={17} /></Link>
        <Link href="/settings" className="icon-button" aria-label="Open settings"><Settings size={17} /></Link>
        <Link href="/memory" className="icon-button" aria-label="Open memory"><Network size={17} /></Link>
        <Link href="/skills" className="icon-button" aria-label="Open tools and skills"><Menu size={19} /></Link>
      </div>
    </header>
  );
}
