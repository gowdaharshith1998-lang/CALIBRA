"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { MetricCard } from "@/components/ui/MetricCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Tabs } from "@/components/ui/Tabs";
import { DonutChart, GraphPreview, IconTile, ProgressBar, Toggle } from "@/components/ui/Visuals";
import { getAutomationJobs, getHealth, getReadiness, runAutomation } from "@/lib/api";
import type { AutomationJob } from "@/lib/types";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "library", label: "Library" },
  { id: "import", label: "Import" },
  { id: "runs", label: "Runs" },
  { id: "automation", label: "Automation" },
] as const;

type AgentCard = {
  id: string;
  name: string;
  description: string;
  framework: string;
  source: string;
  status: string;
  tone: "ok" | "warn" | "bad" | "neutral";
  goal: string;
};

type AgentStatusData = {
  total: number;
  done: number;
  running: number;
  blocked: number;
  warnings: number;
};

function inferFramework(goal: string): string {
  const value = goal.toLowerCase();
  if (value.includes("review") || value.includes("security")) {
    return "LangGraph";
  }
  if (value.includes("document") || value.includes("docs")) {
    return "AutoGen";
  }
  if (value.includes("release") || value.includes("deploy")) {
    return "CrewAI";
  }
  if (value.includes("sync")) {
    return "Agents SDK";
  }
  return "Runtime";
}

function toneForStatus(status: string): "ok" | "warn" | "bad" | "neutral" {
  const normalized = String(status || "").toLowerCase();
  if (normalized === "done" || normalized === "success" || normalized === "active") {
    return "ok";
  }
  if (normalized === "running" || normalized === "queued" || normalized === "warning") {
    return "warn";
  }
  if (normalized === "failed" || normalized === "blocked") {
    return "bad";
  }
  return "neutral";
}

function buildAgentCards(jobs: AutomationJob[]): AgentCard[] {
  return jobs.map((job, index) => {
    const framework = inferFramework(job.goal);
    return {
      id: job.job_id,
      name: job.goal.slice(0, 28) || `Run ${index + 1}`,
      description: job.actions_taken.length > 0 ? job.actions_taken.join(", ") : "No details yet",
      framework,
      source: job.weights_mutated ? "Adaptive" : "Runtime",
      status: job.status,
      tone: toneForStatus(job.status),
      goal: job.goal,
    };
  });
}

function summarizeStatuses(jobs: AutomationJob[]): AgentStatusData {
  return jobs.reduce<AgentStatusData>(
    (accumulator, job) => {
      const status = String(job.status || "").toLowerCase();
      accumulator.total += 1;
      if (status === "done" || status === "success") {
        accumulator.done += 1;
      } else if (status === "queued" || status === "running") {
        accumulator.running += 1;
      } else if (status === "blocked") {
        accumulator.blocked += 1;
      } else {
        accumulator.warnings += 1;
      }
      return accumulator;
    },
    { total: 0, done: 0, running: 0, blocked: 0, warnings: 0 },
  );
}

export default function AgentsPage(): JSX.Element {
  const [tab, setTab] = useState("overview");
  const [jobs, setJobs] = useState<AutomationJob[]>([]);
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [runtimeServices, setRuntimeServices] = useState<Record<string, string>>({});
  const [importUrl, setImportUrl] = useState("https://github.com/langchain-ai/langgraph-supervisor");
  const [goal, setGoal] = useState("");
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const agentCards = useMemo(() => buildAgentCards(jobs), [jobs]);
  const statusSummary = useMemo(() => summarizeStatuses(jobs), [jobs]);
  const topAgents = useMemo(() => agentCards.slice(0, 6), [agentCards]);

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, jobPayload] = await Promise.all([getHealth(), getReadiness(), getAutomationJobs()]);
      setRuntimeStatus(readiness.status || health.status);
      setRuntimeServices({ ...health.services, ...readiness.services });
      setJobs(jobPayload.jobs);
      setErr("");
    } catch (error: unknown) {
      setRuntimeStatus("running");
      setJobs([]);
      setRuntimeServices({});
      setErr((error as Error).message ?? "Unable to load automation jobs.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refresh();
  }, []);

  async function onRunAutomation(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const result = await runAutomation(goal);
      setMessage(`Automation completed: ${result.status}.`);
      setGoal("");
      await refresh();
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell
      activePath="/agents"
      title="Agents"
      runtimeStatus={runtimeStatus}
      runtimeServices={runtimeServices}
    >
      <SectionHeader
        title="Agents"
        subtitle="Discover, install, and manage AI agents across frameworks and runtimes."
        actions={
          <>
            <Button type="button" tone="neutral" disabled>
              Create Agent
            </Button>
            <Button type="button" disabled>
              Browse Library
            </Button>
          </>
        }
      />
      <Tabs tabs={TABS} value={tab} onChange={setTab} />

      {loading ? <EmptyState>Loading local agent runtime...</EmptyState> : null}
      {err ? <EmptyState>{err}</EmptyState> : null}

      {tab === "overview" ? <Overview statusSummary={statusSummary} cards={topAgents} /> : null}
      {tab === "library" ? <Library jobs={jobs} cards={agentCards} /> : null}
      {tab === "import" ? <ImportFlow importUrl={importUrl} setImportUrl={setImportUrl} /> : null}
      {tab === "runs" ? <Runs jobs={jobs} onRefresh={refresh} /> : null}
      {tab === "automation" ? (
        <AutomationTab
          goal={goal}
          setGoal={setGoal}
          busy={busy}
          message={message}
          jobs={jobs}
          onRunAutomation={onRunAutomation}
          statusSummary={statusSummary}
        />
      ) : null}
    </AppShell>
  );
}

function Overview({ statusSummary, cards }: { statusSummary: AgentStatusData; cards: AgentCard[] }): JSX.Element {
  return (
    <div className="content-with-rail">
      <section className="grid">
        <div className="metric-grid">
          <MetricCard label="Total Agents" value={statusSummary.total} detail="Automation jobs tracked" tone="blue" />
          <MetricCard label="Active Agents" value={statusSummary.running} detail="Running now" tone="green" />
          <MetricCard label="Sources" value="Runtime" detail="Single local runtime" tone="purple" />
          <MetricCard label="Successful Runs" value={statusSummary.done} detail="Completed jobs" tone="orange" />
          <MetricCard label="Blocked Runs" value={statusSummary.blocked} detail="Needs approval" tone="red" />
        </div>
        <div className="search-row">
          <Input placeholder="Search agents by name, description, or tag..." disabled />
          <select disabled><option>All Frameworks</option><option>LangGraph</option><option>CrewAI</option></select>
          <select disabled><option>All Statuses</option><option>Active</option><option>Warning</option></select>
          <Button type="button" tone="neutral" disabled>
            Grid
          </Button>
        </div>
        <AgentGrid cards={cards} />
        <div className="grid cols-2">
          <Card title="Pull agents from any framework">
            <p className="muted">Connect registries and marketplaces to discover and install agents from leading frameworks.</p>
            <div className="tag-list">
              {statusSummary.total > 0
                ? ["LangGraph", "AutoGen", "CrewAI", "OpenAI Agents", "Custom/local"].map((item) => <Badge key={item} tone="blue">{item}</Badge>)
                : <EmptyState>No job data yet.</EmptyState>}
            </div>
            <Button type="button" style={{ marginTop: 14 }} disabled>
              Browse Library
            </Button>
          </Card>
          <Card title="Import agents from GitHub">
            <p className="muted">Import agents directly from any public or private GitHub repository.</p>
            <Button type="button" tone="neutral" disabled>
              Import from GitHub
            </Button>
          </Card>
        </div>
      </section>
      <AgentRail cards={cards} />
    </div>
  );
}

function Library({ jobs, cards }: { jobs: AutomationJob[]; cards: AgentCard[] }): JSX.Element {
  const frameworkRows = useMemo(() => summarizeFrameworks(cards), [cards]);
  const mostUsed = cards.slice(0, Math.min(5, cards.length));

  return (
    <div className="content-with-rail">
      <section className="grid">
        <div className="search-row">
          <Input placeholder="Search agents by name, description, or tags..." disabled />
          <select disabled><option>All Frameworks</option><option>LangGraph</option><option>AutoGen</option></select>
          <select disabled><option>All Sources</option><option>Local</option><option>Remote</option></select>
          <Button type="button" tone="neutral" disabled>
            Local
          </Button>
        </div>
        <AgentGrid cards={cards} showInstall />
        {jobs.length > 0
          ? (
            <div className="row" style={{ justifyContent: "center", gap: 8 }}>
              <Badge tone="neutral">{jobs.length} total run records</Badge>
            </div>
          )
          : <EmptyState>No imported or remote frameworks yet.</EmptyState>}
      </section>
      <aside className="grid">
        <Card title="Top Frameworks" action="View all">
          <FrameworkBars cards={frameworkRows} />
        </Card>
        <Card title="Most Used Agents">
          {mostUsed.length > 0
            ? mostUsed.map((agent) => (
              <div key={agent.id} className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
                <span>{agent.name}</span>
                <span className="muted">{agent.framework}</span>
              </div>
            ))
            : <EmptyState>No usage data yet.</EmptyState>}
        </Card>
        <Card title="Agent Ecosystem">
          <GraphPreview title="Agent ecosystem" />
          <p className="muted">{jobs.length} jobs - {frameworkRows.length} framework tags - 1 source</p>
        </Card>
      </aside>
    </div>
  );
}

function ImportFlow({
  importUrl,
  setImportUrl,
}: {
  importUrl: string;
  setImportUrl: (value: string) => void;
}): JSX.Element {
  return (
    <div className="content-with-rail">
      <section className="grid">
        <Card title="Choose an import source">
          <div className="grid cols-4">
            {[
              "GitHub repository",
              "Registry / package / archive",
              "Local folder",
              "Custom config",
            ].map((item, index) => (
              <div key={item} className={`surface-tile ${index === 0 ? "is-selected" : ""}`}>
                <strong>{item}</strong>
                <p>{index === 0 ? "Import from any GitHub repository" : "Detect compatible agent manifests"}</p>
              </div>
            ))}
          </div>
        </Card>
        <div className="grid" style={{ gridTemplateColumns: "240px minmax(0, 1fr)" }}>
          <Card title="Import Steps">
            {[
              "Source",
              "Detect & Validate",
              "Dependencies",
              "Install Target",
              "Review & Import",
            ].map((step, index) => (
              <div key={step} className="row" style={{ gap: 10, marginBottom: 16 }}>
                <Badge tone={index === 0 ? "blue" : "neutral"}>{index + 1}</Badge>
                <span>{step}</span>
              </div>
            ))}
          </Card>
          <Card title="GitHub Repository">
            <div className="form">
              <label>Repository URL</label>
              <Input value={importUrl} onChange={(event) => setImportUrl(event.target.value)} />
              <label>Authentication (optional)</label>
              <div className="row" style={{ gap: 10 }}>
                <select disabled><option>GitHub.com (OAuth)</option><option>Token</option><option>None</option></select>
                <Button type="button" tone="neutral" disabled>
                  Disconnect
                </Button>
              </div>
              <label>Branch</label>
              <select disabled><option>main</option><option>develop</option></select>
            </div>
          </Card>
        </div>
        <Card title="Auto-detection Preview">
          <div className="grid cols-4">
            <div><span className="mini-label">Framework</span><strong>LangGraph</strong></div>
            <div><span className="mini-label">Agent Type</span><strong>Multi-Agent</strong></div>
            <div><span className="mini-label">Language</span><strong>Python</strong></div>
            <div><span className="mini-label">Confidence</span><strong>95%</strong><ProgressBar value={95} tone="purple" /></div>
          </div>
          <Button type="button" style={{ marginTop: 16, float: "right" }} disabled>
            Continue
          </Button>
        </Card>
      </section>
      <aside className="grid">
        <Card title="Supported Frameworks">
          {[
            "LangGraph",
            "CrewAI",
            "AutoGen",
            "OpenAI Agents SDK",
            "Custom/local",
          ].map((item, index) => (
            <div key={item} className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <span>{item}</span>
              {index === 0 ? <Badge tone="blue">Recommended</Badge> : null}
            </div>
          ))}
        </Card>
        <Card title="Compatibility Summary">
          {[
            "Graph Engine",
            "Python Runtime",
            "Dependencies",
            "System Requirements",
          ].map((item) => (
            <div key={item} className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <span>{item}</span>
              <Badge tone="ok">Compatible</Badge>
            </div>
          ))}
        </Card>
      </aside>
    </div>
  );
}

function Runs({ jobs, onRefresh }: { jobs: AutomationJob[]; onRefresh: () => void }): JSX.Element {
  const selected = jobs.length > 0 ? jobs[0] : null;

  return (
    <div className="content-with-rail">
      <section className="grid">
        <div className="search-row">
          <Input placeholder="Search runs by goal or run ID..." disabled />
          <select disabled><option>All Agents</option></select>
          <select disabled><option>All Statuses</option></select>
          <Button type="button" tone="neutral" onClick={onRefresh}>
            Refresh
          </Button>
        </div>
        <Card>
          <table className="table">
            <thead><tr><th>Run</th><th>Goal</th><th>Framework</th><th>Status</th><th>Started</th><th>Actions</th></tr></thead>
            <tbody>
              {jobs.map((run) => (
                <tr key={run.job_id}>
                  <td>{run.job_id.slice(-8)}</td>
                  <td>{run.goal}</td>
                  <td><Badge tone="blue">{inferFramework(run.goal)}</Badge></td>
                  <td><Badge tone={toneForStatus(run.status)}>{run.status}</Badge></td>
                  <td>{run.job_id.length > 12 ? run.job_id.slice(0, 12) : "pending"}</td>
                  <td>{run.actions_taken.length > 0 ? `${run.actions_taken.length} actions` : "none"}</td>
                </tr>
              ))}
              {jobs.length === 0 ? <tr><td colSpan={6}>No automation jobs found.</td></tr> : null}
            </tbody>
          </table>
        </Card>
        <div className="grid cols-2">
          <Card title="Runs Over Time"><ProgressBar value={Math.min(100, jobs.length * 14)} tone="blue" /><p className="muted">{jobs.length} run(s) tracked</p></Card>
          <Card title="Runs by Status"><DonutChart value={jobs.length ? Math.round((summarizeStatuses(jobs).done / jobs.length) * 100) : 0} tone="green" label={jobs.length.toString()} /></Card>
        </div>
      </section>
      <aside className="grid">
        <Card title="Run Details" action={<Badge tone="ok">Success</Badge>}>
          {selected ? (
            <>
              <h3>{selected.goal.slice(0, 48) || "No details"}</h3>
              <p className="muted">Goal ID: {selected.job_id}</p>
              <div className="divider" />
              <p><strong>Status</strong></p>
              <p>{selected.status}</p>
              <p><strong>Actions Taken</strong></p>
              <div className="tag-list">
                {selected.actions_taken.length > 0
                  ? selected.actions_taken.map((action) => <Badge key={action} tone="neutral">{action}</Badge>)
                  : <span className="muted">No actions recorded</span>}
              </div>
            </>
          ) : <EmptyState>Run a goal in the Automation tab to populate this panel.</EmptyState>}
          <p><strong>Tools Used</strong></p>
          <div className="tag-list">
            {selected?.unsafe_actions_blocked.length
              ? selected.unsafe_actions_blocked.map((tool) => <Badge key={tool} tone="neutral">{tool}</Badge>)
              : <span className="muted">No unsafe actions blocked</span>}
          </div>
        </Card>
      </aside>
    </div>
  );
}

function AutomationTab({
  goal,
  setGoal,
  busy,
  message,
  jobs,
  onRunAutomation,
  statusSummary,
}: {
  goal: string;
  setGoal: (value: string) => void;
  busy: boolean;
  message: string;
  jobs: AutomationJob[];
  onRunAutomation: (event: FormEvent<HTMLFormElement>) => void;
  statusSummary: AgentStatusData;
}): JSX.Element {
  const templateRows = useMemo(() => {
    return jobs.slice(0, 6).map((job) => ({
      name: job.goal,
      frequency: "on request",
      trigger: inferFramework(job.goal),
      approvals: job.unsafe_actions_blocked.length > 0 ? "If Risk" : "Auto",
      active: job.status,
      actions: job.actions_taken.join(", ") || "No actions",
    }));
  }, [jobs]);

  return (
    <div className="content-with-rail">
      <section className="grid">
        <div className="metric-grid" style={{ gridTemplateColumns: "repeat(5, minmax(0, 1fr))" }}>
          <MetricCard label="Active Automations" value={statusSummary.running} detail="Running now" tone="blue" />
          <MetricCard label="Scheduled Today" value={statusSummary.total ? Math.floor(statusSummary.total / 2) : 0} detail="Estimated" tone="purple" />
          <MetricCard label="Approvals Required" value={statusSummary.blocked} detail={statusSummary.blocked > 0 ? "Needs review" : "Clear"} tone="orange" />
          <MetricCard label="Success Rate" value={`${statusSummary.total ? Math.round((statusSummary.done / statusSummary.total) * 100) : 0}%`} detail="Completed jobs" tone="blue" />
          <MetricCard label="Cost Saved" value="$0" detail="Not tracked locally" tone="green" />
        </div>
        <Card title="Automation Templates" action="View all templates">
          <div className="grid cols-5">
            {templateRows.length > 0
              ? templateRows.map((item, index) => (
                <div key={`${item.name}-${index}`} className="row" style={{ gap: 12 }}>
                  <IconTile label={item.name} tone={index % 2 ? "purple" : "blue"} />
                  <div><strong>{item.name}</strong><p className="muted">Reusable workflow template</p></div>
                </div>
              ))
              : <EmptyState>No automation templates yet.</EmptyState>}
          </div>
        </Card>
        <Card title="Run Automation Goal">
          <form className="form-grid" onSubmit={onRunAutomation}>
            <Input value={goal} onChange={(event) => setGoal(event.target.value)} placeholder="Define a goal and expected scope..." />
            <Button type="submit" disabled={busy || !goal.trim()}>{busy ? "Running..." : "Run goal"}</Button>
          </form>
          {message ? <p className="muted">{message}</p> : null}
        </Card>
        <Card title="Active and Scheduled Automations">
          <table className="table">
            <thead><tr><th>Automation</th><th>Frequency</th><th>Trigger</th><th>Approvals</th><th>Status</th></tr></thead>
            <tbody>
              {templateRows.length > 0
                ? templateRows.map((item) => (
                  <tr key={item.name}>
                    <td>{item.name}</td>
                    <td>{item.frequency}</td>
                    <td>{item.trigger}</td>
                    <td>{item.approvals}</td>
                    <td><Toggle checked={item.active === "done"} /></td>
                  </tr>
                ))
                : <tr><td colSpan={5}>No templates yet.</td></tr>}
            </tbody>
          </table>
        </Card>
      </section>
      <aside className="grid">
        <Card title="Approvals Queue" action={<Badge tone={statusSummary.blocked > 0 ? "bad" : "ok"}>{statusSummary.blocked}</Badge>}>
          {jobs
            .filter((job) => job.unsafe_actions_blocked.length > 0)
            .map((job) => (
              <div key={job.job_id} className="row" style={{ justifyContent: "space-between", marginBottom: 14 }}>
                <div>
                  <strong>{job.goal.slice(0, 28) || "Pending"}</strong>
                  <p className="muted">{job.unsafe_actions_blocked.length} unsafe checks</p>
                </div>
                <Button type="button" disabled>
                  Review
                </Button>
              </div>
            ))}
          {jobs.filter((job) => job.unsafe_actions_blocked.length > 0).length === 0 ? <EmptyState>No approvals currently pending.</EmptyState> : null}
        </Card>
        <Card title="Automation Health"><DonutChart value={statusSummary.total ? Math.round((statusSummary.done / statusSummary.total) * 100) : 0} tone="blue" label={statusSummary.total.toString()} /><p className="muted">{statusSummary.done} done - {statusSummary.warnings} warnings - {statusSummary.blocked} blocked</p></Card>
        <Card title="Recent Events">
          {jobs.length > 0
            ? jobs.slice(0, 4).map((job, index) => (
              <div key={job.job_id} className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
                <span>{job.goal.slice(0, 34) || "Automation"}</span>
                <Badge tone={index === 0 ? "ok" : index === 1 ? "warn" : "neutral"}>{index === 0 ? "latest" : `${index + 1}m ago`}</Badge>
              </div>
            ))
            : <EmptyState>No recent events.</EmptyState>}
        </Card>
      </aside>
    </div>
  );
}

function AgentGrid({ cards, showInstall = false }: { cards: AgentCard[]; showInstall?: boolean }): JSX.Element {
  return (
    <div className="grid cols-3">
      {cards.map((agent) => (
        <Card key={agent.id}>
          <div className="row" style={{ gap: 12 }}>
            <IconTile label={agent.name} tone={agent.tone === "ok" ? "green" : "blue"} />
            <div><h3>{agent.name}</h3><p className="muted">{agent.description}</p></div>
          </div>
          <div className="tag-list">
            <Badge tone="blue">{agent.framework}</Badge>
            <Badge tone="ok">{agent.source}</Badge>
          </div>
          <div className="row" style={{ justifyContent: "space-between", marginTop: 14 }}>
            <span className="muted">Goal: {agent.goal.slice(0, 40) || "N/A"}</span>
            <Badge tone={agent.tone}>{agent.status}</Badge>
          </div>
          <Button
            type="button"
            tone={showInstall ? "primary" : "ghost"}
            style={{ marginTop: 10 }}
            disabled
          >
            {showInstall ? "Install" : "Open"}
          </Button>
        </Card>
      ))}
      {cards.length === 0 ? <EmptyState>No automation records yet.</EmptyState> : null}
    </div>
  );
}

function AgentRail({ cards }: { cards: AgentCard[] }): JSX.Element {
  const frameworkRows = useMemo(() => summarizeFrameworks(cards), [cards]);

  return (
    <aside className="grid">
      <Card title="Agent Network" action="View full graph">
        <GraphPreview title="Agent network" />
        <div className="tag-list">
          {[
            "LangGraph",
            "AutoGen",
            "CrewAI",
            "OpenAI Agents",
            "GitHub",
          ].map((item) => <Badge key={item} tone="blue">{item}</Badge>)}
        </div>
      </Card>
      <Card title="Framework Compatibility"><FrameworkBars cards={frameworkRows} /></Card>
      <Card title="Recent Executions">
        {cards.length > 0
          ? cards.slice(0, 5).map((agent, index) => (
            <div key={agent.id} className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <span>{agent.name}</span>
              <Badge tone={index % 2 ? "bad" : "ok"}>{index * 2 + 2}m ago</Badge>
            </div>
          ))
          : <EmptyState>No recent executions.</EmptyState>}
      </Card>
    </aside>
  );
}

function summarizeFrameworks(cards: AgentCard[]): Array<[string, number]> {
  const values = new Map<string, number>();
  cards.forEach((card) => {
    const key = card.framework;
    values.set(key, (values.get(key) ?? 0) + 1);
  });
  return Array.from(values.entries()).sort((left, right) => right[1] - left[1]);
}

function FrameworkBars({ cards }: { cards: Array<[string, number]> }): JSX.Element {
  const total = cards.reduce((acc, [, value]) => acc + value, 0) || 1;

  return (
    <div className="stack">
      {cards.length > 0
        ? cards.map(([name, value]) => {
          const percent = Math.round((value / total) * 100);
          return (
            <div key={name} className="row" style={{ gap: 10 }}>
              <span style={{ width: 110 }}>{name}</span>
              <ProgressBar value={percent} tone="blue" />
              <span>{percent}%</span>
            </div>
          );
        })
        : <EmptyState>No framework data.</EmptyState>}
    </div>
  );
}
