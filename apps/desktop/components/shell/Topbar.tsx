import { ReactNode } from "react";
import { Badge } from "@/components/ui/Badge";

function mapStatusTone(status: string): "ok" | "warn" | "bad" {
  const normalized = String(status || "").toLowerCase();
  if (normalized === "ok" || normalized === "running") {
    return "ok";
  }
  if (normalized === "degraded" || normalized === "ready" || normalized === "offline") {
    return "warn";
  }
  return "bad";
}

export function Topbar({
  title,
  status,
}: {
  title: string;
  status: ReactNode;
}): JSX.Element {
  const normalized = typeof status === "string" ? status : "unknown";
  return (
    <div className="topbar">
      <h1 style={{ margin: 0 }}>{title}</h1>
      <div className="row">
        <Badge tone={mapStatusTone(normalized)}>{String(status)}</Badge>
      </div>
    </div>
  );
}
