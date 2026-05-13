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
    <div className="tabs" role="tablist">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          onClick={() => onChange(tab.id)}
          className={`tab ${tab.id === value ? "active" : ""}`}
          role="tab"
          aria-selected={tab.id === value}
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
