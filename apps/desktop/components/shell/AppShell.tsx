import { ReactNode } from "react";
import { Sidebar } from "@/components/shell/Sidebar";
import { Topbar } from "@/components/shell/Topbar";

export function AppShell({
  children,
  activePath,
  title,
  runtimeStatus,
  activeModelName,
  runtimeServices,
}: {
  children: ReactNode;
  activePath: string;
  title: string;
  runtimeStatus: string;
  activeModelName?: string | null;
  runtimeServices?: Record<string, string>;
}): JSX.Element {
  return (
    <div className="app-shell">
      <Sidebar active={activePath} runtimeStatus={runtimeStatus} runtimeServices={runtimeServices} />
      <main className="main-content">
        <Topbar title={title} status={runtimeStatus} activeModelName={activeModelName} />
        <div className="page-body">{children}</div>
      </main>
    </div>
  );
}
