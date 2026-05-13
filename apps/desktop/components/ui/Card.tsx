import { ReactNode } from "react";

export function Card({
  children,
  title,
  subtitle,
  action,
  className,
}: {
  children: ReactNode;
  title?: string;
  subtitle?: string;
  action?: ReactNode;
  className?: string;
}): JSX.Element {
  return (
    <section className={["card", className].filter(Boolean).join(" ")}>
      {title || subtitle || action ? (
        <div className="card-header">
          <div>
            {title ? <h3>{title}</h3> : null}
            {subtitle ? <p>{subtitle}</p> : null}
          </div>
          {action ? <div className="card-action">{action}</div> : null}
        </div>
      ) : null}
      {children}
    </section>
  );
}
