import { ReactNode } from "react";

export function Tabs({
  tabs,
  value,
  onChange,
}: {
  tabs: readonly { id: string; label: string }[];
  value: string;
  onChange: (id: string) => void;
}): JSX.Element {
  return (
    <div className="button-group">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          onClick={() => onChange(tab.id)}
          className={`button ${tab.id === value ? "primary" : "neutral"}`}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

export function TabPanel({
  active,
  value,
  children,
}: {
  active: string;
  value: string;
  children: ReactNode;
}): JSX.Element | null {
  return active === value ? <div>{children}</div> : null;
}
