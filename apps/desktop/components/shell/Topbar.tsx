import {
  Bell,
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
        <button type="button" className="topbar-model" aria-label="Active model">
          <Cpu size={16} />
          <span>{modelLabel}</span>
          <small>Local</small>
          <ChevronDown size={14} />
        </button>
      ) : null}
      {showMemoryPicker ? (
        <div className="topbar-cluster">
          <button type="button" className="topbar-model" aria-label="Memory graph view">
            <Network size={16} />
            <span>Memory Graph</span>
            <ChevronDown size={14} />
          </button>
          <button type="button" className="topbar-model topbar-new">
            <Plus size={15} />
            <span>New</span>
          </button>
        </div>
      ) : null}
      <label className="command-bar">
        <Search size={16} className="command-icon" />
        <input aria-label={`Search ${title}`} placeholder="Search or run a command..." />
        <kbd><Command size={11} />K</kbd>
      </label>
      <div className="topbar-actions">
        <Badge tone={tone === "ok" ? "ok" : tone === "warn" ? "warn" : "bad"}>
          <StatusDot state={tone} />
          {tone === "ok" ? "Graph Engine" : tone === "warn" ? "Runtime Checking" : "Runtime Offline"}
          {tone === "ok" ? <span className="badge-tail">Active</span> : null}
        </Badge>
        <button type="button" className="icon-button" aria-label="Open focus tools"><Sparkles size={17} /></button>
        <button type="button" className="icon-button" aria-label="Open settings"><Settings size={17} /></button>
        <button type="button" className="icon-button" aria-label="Open notifications"><Bell size={17} /></button>
        <button type="button" className="icon-button" aria-label="Open menu"><Menu size={19} /></button>
      </div>
    </header>
  );
}
