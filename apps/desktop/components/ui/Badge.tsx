import { ReactNode } from "react";

export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "ok" | "warn" | "bad" | "purple" | "blue";
}): JSX.Element {
  return <span className={`badge ${tone}`}>{children}</span>;
}
