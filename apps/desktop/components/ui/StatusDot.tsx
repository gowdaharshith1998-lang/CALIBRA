export function StatusDot({ state }: { state: "ok" | "warn" | "bad" }): JSX.Element {
  return <span className={`status-dot ${state}`} />;
}
