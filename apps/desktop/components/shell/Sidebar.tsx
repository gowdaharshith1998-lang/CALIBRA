import Link from "next/link";

const NAV = [
  { href: "/models", label: "Models" },
  { href: "/chat", label: "Chat" },
  { href: "/memory", label: "Memory" },
  { href: "/skills", label: "Skills" },
  { href: "/automation", label: "Automation" },
  { href: "/learning", label: "Learning" },
  { href: "/security", label: "Security" },
  { href: "/settings", label: "Settings" },
];

export function Sidebar({ active }: { active: string }): JSX.Element {
  return (
    <aside className="sidebar">
      <h2 className="sidebar-title">Calibra</h2>
      {NAV.map((item) => (
        <Link
          key={item.href}
          href={item.href}
          className={`sidebar-link ${active.startsWith(item.href) ? "active" : ""}`}
        >
          {item.label}
        </Link>
      ))}
    </aside>
  );
}
