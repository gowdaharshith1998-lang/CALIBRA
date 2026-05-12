export function SectionHeader({
  title,
  subtitle,
}: {
  title: string;
  subtitle?: string;
}): JSX.Element {
  return (
    <div className="section-head">
      <h2 style={{ margin: "0 0 0.25rem" }}>{title}</h2>
      {subtitle ? <div className="muted">{subtitle}</div> : null}
    </div>
  );
}
