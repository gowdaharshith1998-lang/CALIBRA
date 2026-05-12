export function Command({ label, text }: { label: string; text: string }): JSX.Element {
  return (
    <div className="card">
      <div className="muted">{label}</div>
      <div className="pre">{text}</div>
    </div>
  );
}
