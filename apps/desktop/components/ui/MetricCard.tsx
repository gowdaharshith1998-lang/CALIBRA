export function MetricCard({
  label,
  value,
}: {
  label: string;
  value: string | number;
}): JSX.Element {
  return (
    <div className="card">
      <div className="muted">{label}</div>
      <h3>{value}</h3>
    </div>
  );
}
