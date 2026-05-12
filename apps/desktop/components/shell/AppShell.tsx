import { ReactNode } from "react";
import { Sidebar } from "@/components/shell/Sidebar";
import { Topbar } from "@/components/shell/Topbar";

export function AppShell({
  children,
  activePath,
  title,
  runtimeStatus,
}: {
  children: ReactNode;
  activePath: string;
  title: string;
  runtimeStatus: string;
}): JSX.Element {
  return (
    <div className="app-shell">
      <Sidebar active={activePath} />
      <main className="main-content">
        <Topbar title={title} status={runtimeStatus} />
        {children}
      </main>
    </div>
  );
}
