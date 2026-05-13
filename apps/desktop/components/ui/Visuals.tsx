import {
  BarChart3,
  BookOpen,
  Bot,
  Boxes,
  Bug,
  CalendarClock,
  Code2,
  Database,
  FileText,
  Folder,
  GitBranch,
  Globe2,
  Network,
  Search,
  Shield,
  Sparkles,
  UserRound,
  Zap,
} from "lucide-react";

type Tone = "blue" | "purple" | "green" | "orange" | "red" | "gray";

export function IconTile({ label, tone = "blue" }: { label: string; tone?: Tone }): JSX.Element {
  const normalized = label.toLowerCase();
  const Icon =
    normalized.includes("github") ? GitBranch :
    normalized.includes("repo") || normalized.includes("folder") ? Folder :
    normalized.includes("doc") || normalized.includes("note") ? FileText :
    normalized.includes("web") || normalized.includes("research") ? Globe2 :
    normalized.includes("code") ? Code2 :
    normalized.includes("debug") || normalized.includes("test") ? Bug :
    normalized.includes("memory") || normalized.includes("graph") ? Database :
    normalized.includes("agent") ? Bot :
    normalized.includes("skill") ? Sparkles :
    normalized.includes("security") || normalized.includes("audit") ? Shield :
    normalized.includes("schedule") || normalized.includes("calendar") ? CalendarClock :
    normalized.includes("model") ? Boxes :
    normalized.includes("search") ? Search :
    normalized.includes("task") || normalized.includes("plan") ? BookOpen :
    normalized.includes("integrat") || normalized.includes("api") ? GitBranch :
    normalized.includes("network") ? Network :
    normalized.includes("run") || normalized.includes("automation") ? Zap :
    normalized.includes("data") || normalized.includes("chart") ? BarChart3 :
    UserRound;
  return <span className={`icon-tile ${tone}`}><Icon size={21} strokeWidth={1.8} /></span>;
}

export function ProgressBar({ value, tone = "blue" }: { value: number; tone?: Tone }): JSX.Element {
  const width = `${Math.max(0, Math.min(100, value))}%`;
  return (
    <span className="progress-bar">
      <i className={tone} style={{ width }} />
    </span>
  );
}

export function Toggle({ checked, label }: { checked: boolean; label?: string }): JSX.Element {
  return (
    <span className="toggle-wrap">
      <span className={`toggle ${checked ? "on" : ""}`} aria-hidden="true">
        <i />
      </span>
      {label ? <span>{label}</span> : null}
    </span>
  );
}

export function MiniSparkline({ tone = "blue" }: { tone?: Tone }): JSX.Element {
  const points = "2,26 18,22 34,17 50,20 66,12 82,15 98,8";
  return (
    <svg className={`sparkline ${tone}`} viewBox="0 0 100 34" aria-hidden="true">
      <polyline points={points} fill="none" stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}

export function DonutChart({
  value,
  tone = "blue",
  label,
}: {
  value: number;
  tone?: Tone;
  label: string;
}): JSX.Element {
  const offset = 100 - Math.max(0, Math.min(100, value));
  return (
    <div className="donut-wrap">
      <svg className={`donut ${tone}`} viewBox="0 0 42 42" aria-hidden="true">
        <circle className="donut-track" cx="21" cy="21" r="15.9" />
        <circle className="donut-fill" cx="21" cy="21" r="15.9" strokeDasharray="100 100" strokeDashoffset={offset} />
      </svg>
      <span>
        <strong>{label}</strong>
        <small>Total</small>
      </span>
    </div>
  );
}

export function GraphPreview({ title = "Network" }: { title?: string }): JSX.Element {
  const nodes = [
    [47, 40, "blue"],
    [28, 28, "green"],
    [64, 26, "purple"],
    [74, 51, "orange"],
    [36, 64, "purple"],
    [55, 72, "blue"],
    [20, 56, "green"],
    [84, 68, "orange"],
  ];
  const links = [
    [0, 1],
    [0, 2],
    [0, 3],
    [0, 4],
    [0, 5],
    [1, 6],
    [2, 7],
    [3, 7],
    [4, 6],
    [5, 7],
  ];

  return (
    <svg className="graph-preview" viewBox="0 0 100 100" role="img" aria-label={title}>
      {links.map(([a, b]) => (
        <line
          key={`${a}-${b}`}
          x1={nodes[a][0]}
          y1={nodes[a][1]}
          x2={nodes[b][0]}
          y2={nodes[b][1]}
          className="graph-link"
        />
      ))}
      {nodes.map(([x, y, tone], index) => (
        <circle key={`${x}-${y}-${index}`} cx={x} cy={y} r={index === 0 ? 5 : 3.5} className={`graph-node ${tone}`} />
      ))}
    </svg>
  );
}

export function KnowledgeGraph(): JSX.Element {
  const clusters = [
    { cx: 42, cy: 35, tone: "blue", count: 55 },
    { cx: 64, cy: 38, tone: "purple", count: 48 },
    { cx: 62, cy: 62, tone: "green", count: 34 },
    { cx: 43, cy: 58, tone: "orange", count: 20 },
    { cx: 32, cy: 66, tone: "red", count: 14 },
  ];

  return (
    <div className="knowledge-graph">
      <svg viewBox="0 0 100 80" aria-label="Live memory graph">
        <ellipse cx="53" cy="46" rx="38" ry="28" className="brain-orbit" />
        <ellipse cx="53" cy="46" rx="33" ry="23" className="brain-orbit inner" />
        {clusters.flatMap((cluster, clusterIndex) =>
          Array.from({ length: cluster.count }, (_, nodeIndex) => {
            const angle = (nodeIndex / cluster.count) * Math.PI * 2;
            const ring = 3 + ((nodeIndex + clusterIndex) % 5);
            const x = cluster.cx + Math.cos(angle) * ring * (1 + clusterIndex * 0.07);
            const y = cluster.cy + Math.sin(angle) * ring * 0.68;
            const key = `${cluster.tone}-${nodeIndex}`;
            return (
              <g key={key}>
                {nodeIndex % 3 === 0 ? (
                  <line x1={cluster.cx} y1={cluster.cy} x2={x} y2={y} className="graph-link" />
                ) : null}
                <circle cx={x} cy={y} r={nodeIndex % 8 === 0 ? 0.55 : 0.32} className={`graph-node ${cluster.tone}`} />
              </g>
            );
          }),
        )}
        <circle cx="53" cy="46" r="2.8" className="graph-core" />
        <line x1="53" y1="46" x2="42" y2="58" className="bridge-line" />
        <line x1="53" y1="46" x2="64" y2="38" className="bridge-line" />
        <line x1="43" y1="58" x2="62" y2="62" className="bridge-line" />
      </svg>
      <div className="graph-label source">Source Clusters<span>Documents, PDFs, web APIs, local files</span></div>
      <div className="graph-label orphans">Orphans<span>Unlinked memories awaiting context</span></div>
      <div className="graph-label contradictions">Contradictions<span>Conflicting claims need review</span></div>
      <div className="graph-label bridge">Bridge Notes<span>Cross-domain synthesis</span></div>
      <div className="graph-label core">Memory Core<span>High-confidence facts and anchors</span></div>
      <div className="graph-label hub">Hub Cluster<span>High centrality knowledge nexus</span></div>
      <div className="graph-label traits">Agent Traits<span>Experience and interactions</span></div>
      <div className="graph-label chains">Skill Chains<span>Procedures and capabilities</span></div>
    </div>
  );
}
