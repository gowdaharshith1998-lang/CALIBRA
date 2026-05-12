import { ReactNode } from "react";

export function Card({ children, title }: { children: ReactNode; title?: string }): JSX.Element {
  return (
    <section className="card">
      {title ? <h3>{title}</h3> : null}
      <div>{children}</div>
    </section>
  );
}
