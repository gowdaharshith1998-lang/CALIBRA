import { ReactNode } from "react";
import { Sidebar } from "@/components/shell/Sidebar";
import { Topbar } from "@/components/shell/Topbar";

export function AppShell({
  children,
  activePath,
  title,
  activeModelName,
}: {
  children: ReactNode;
  activePath: string;
  title: string;
  activeModelName?: string | null;
}): JSX.Element {
  return (
    <div className="app-shell">
      <Sidebar active={activePath} />
      <main className="main-content">
        <Topbar title={title} activeModelName={activeModelName} />
        <div className="page-body">{children}</div>
      </main>
    </div>
  );
}
