"use client";

import { FormEvent, useEffect, useState } from "react";
import Link from "next/link";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { LiveKnowledgeGraph } from "@/components/ui/LiveKnowledgeGraph";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { ProgressBar } from "@/components/ui/Visuals";
import { getHealth, getLearningStatus, getMemorySummary, getReadiness, rememberText } from "@/lib/api";
import type { LearningStatus, MemoryIngestResponse, MemorySummary } from "@/lib/types";

export default function MemoryPage(): JSX.Element {
  const [summary, setSummary] = useState<MemorySummary | null>(null);
  const [learningStatus, setLearningStatus] = useState<LearningStatus | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [runtimeServices, setRuntimeServices] = useState<Record<string, string>>({});
  const [note, setNote] = useState("");
  const [message, setMessage] = useState("");
  const [lastIngest, setLastIngest] = useState<MemoryIngestResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [lastRefreshAt, setLastRefreshAt] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, memoryPayload, learningPayload] = await Promise.all([
        getHealth(),
        getReadiness(),
        getMemorySummary(),
        getLearningStatus(),
      ]);
      setRuntimeStatus(readiness.status || health.status);
      setRuntimeServices({ ...health.services, ...readiness.services });
      setSummary(memoryPayload);
      setLearningStatus(learningPayload);
      setErr("");
      setLastRefreshAt(new Date().toLocaleTimeString());
    } catch (error: unknown) {
      setRuntimeStatus("disconnected");
      setRuntimeServices({});
      setSummary(null);
      setLearningStatus(null);
      setErr((error as Error).message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refresh();
    const poll = setInterval(() => {
      void refresh();
    }, 8000);
    return () => clearInterval(poll);
  }, []);

  async function onRemember(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!note.trim()) {
      return;
    }
    setBusy(true);
    setMessage("");
    try {
      const response = await rememberText(note);
      setLastIngest(response);
      setMessage("Memory note linked to graph.");
      setNote("");
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const nodes = summary?.model_status.node_count ?? summary?.graph.node_count ?? 0;
  const edges = summary?.model_status.edge_count ?? summary?.graph.edge_count ?? 0;
  const beliefs = summary?.model_status.belief_count ?? summary?.graph.belief_node_count ?? 0;
  const evidence = summary?.model_status.evidence_count ?? 0;
  const weakFacts = learningStatus?.weak_node_count ?? 0;
  const duplicateGroups = learningStatus?.duplicate_group_count ?? 0;
  const recentNodeCounts = Object.entries(summary?.graph.node_type_counts ?? {}).slice(0, 5);
  const recentSourceNodes = summary?.graph.recent_belief_nodes ?? [];
  const liveNodes = summary?.graph.live_nodes ?? [];
  const liveEdges = summary?.graph.live_edges ?? [];
  const timelineSamples = [nodes, edges, beliefs, evidence, weakFacts, duplicateGroups];

  return (
    <AppShell activePath="/memory" title="Memory" runtimeStatus={runtimeStatus} runtimeServices={runtimeServices}>
      <SectionHeader
        title="Memory Graph"
        subtitle="Live local graph memory, source clusters, bridges, contradictions, and agent context."
        actions={
          <>
            <Button type="button" tone="neutral" onClick={() => void refresh()} disabled={loading}>
              Refresh graph
            </Button>
            <Button type="button" disabled>
              Optimize graph
            </Button>
          </>
        }
      />

      <div className="memory-layout">
        <section className="grid">
          <div className="search-row" style={{ marginTop: 0 }}>
            <Input placeholder="Search memories, nodes, notes, sources..." disabled />
            <select disabled><option>All memories</option><option>Source clusters</option><option>Contradictions</option></select>
            <select disabled><option>7 days</option><option>30 days</option><option>All time</option></select>
            <Button type="button" tone="neutral" disabled>
              Focus
            </Button>
          </div>

          <LiveKnowledgeGraph
            nodes={liveNodes}
            edges={liveEdges}
            totalNodeCount={nodes}
            totalEdgeCount={edges}
          />

          <div className="grid cols-3">
            <Card title="Activity">
              <div className="stack">
                <div className="row" style={{ justifyContent: "space-between" }}><span>Graph Engine</span><span className="muted">{nodes.toLocaleString()} nodes</span></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Graph edges</span><span className="muted">{edges.toLocaleString()} edges</span></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Beliefs</span><span className="muted">{beliefs.toLocaleString()} total</span></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Evidence</span><span className="muted">{evidence.toLocaleString()} claims</span></div>
              </div>
            </Card>

            <Card title="Timeline" action={<select style={{ width: 110 }}><option>7 Days</option></select>}>
              <div className="row" style={{ alignItems: "end", gap: 18, minHeight: 160 }}>
                {[...timelineSamples, ...timelineSamples].map((value, index) => (
                  <span
                    key={`${value}-${index}`}
                    style={{
                      display: "block",
                      width: 4,
                      height: Math.max(8, value % 96 + 12),
                      borderRadius: 999,
                      background: index % 3 === 0 ? "var(--purple)" : index % 3 === 1 ? "var(--blue-soft)" : "var(--green)",
                    }}
                  />
                ))}
              </div>
            </Card>

            <Card title="Graph Console">
              <div className="console" style={{ minHeight: 155 }}>
                <div>&gt; {summary ? "Loaded summary from memory API." : "No memory API summary loaded."}</div>
                <div>&gt; Nodes: {nodes.toLocaleString()} | Edges: {edges.toLocaleString()}</div>
                <div>&gt; Beliefs: {beliefs.toLocaleString()} | Evidence: {evidence.toLocaleString()}</div>
                <div>&gt; Weak facts: {weakFacts} | Duplicate groups: {duplicateGroups}</div>
                <div>&gt; Learning status: {learningStatus?.latest_eval ?? "not run"}</div>
                {err ? <div>&gt; Error: {err}</div> : null}
              </div>
            </Card>
          </div>

          <Card title="Add Memory Note" subtitle="Stored through the existing local memory API.">
            <form className="form-grid" onSubmit={onRemember}>
              <Input
                value={note}
                onChange={(event) => setNote(event.target.value)}
                placeholder="Capture a memory note for the graph..."
                disabled={busy || disconnected}
              />
              <Button type="submit" disabled={busy || disconnected || !note.trim()}>
                {busy ? "Linking..." : "Remember"}
              </Button>
            </form>
            {lastIngest ? <p className="muted">Last document: {lastIngest.document_id}</p> : null}
            {message ? <p className="muted">{message}</p> : null}
          </Card>

          {loading ? <EmptyState>Loading memory state...</EmptyState> : null}
          {!loading && lastRefreshAt ? <EmptyState>Graph refreshed at {lastRefreshAt}</EmptyState> : null}
          {err ? <EmptyState>{err}</EmptyState> : null}
        </section>

        <aside className="grid">
          <Card title="Selected Node" action={<span className="kebab">x</span>}>
            <div className="row" style={{ gap: 12 }}>
              <span className="icon-tile blue">VE</span>
              <div>
                <h3>Vector Embeddings</h3>
                <p className="muted">Own Concept</p>
              </div>
            </div>
            <div className="divider" />
            <div className="stack">
              <div className="row" style={{ justifyContent: "space-between" }}><span>Trust</span><Badge tone="ok">High</Badge></div>
              <div className="row" style={{ gap: 12 }}><span style={{ width: 84 }}>Confidence</span><ProgressBar value={Math.max(2, evidence % 100)} tone="blue" /><span>0.{Math.min(99, evidence % 100).toString().padStart(2, "0")}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>Stability</span><span>High</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>Last updated</span><span>{summary?.graph.summary_generated_utc ?? "unknown"}</span></div>
            </div>
          </Card>

          <Card title="Graph Health">
            <div className="grid cols-2">
              <div><span className="mini-label">Nodes</span><strong>{nodes.toLocaleString()}</strong></div>
              <div><span className="mini-label">Edges</span><strong>{edges.toLocaleString()}</strong></div>
              <div><span className="mini-label">Beliefs</span><strong>{beliefs.toLocaleString()}</strong></div>
              <div><span className="mini-label">Evidence</span><strong>{evidence.toLocaleString()}</strong></div>
            </div>
            <div className="divider" />
            <div className="row" style={{ justifyContent: "space-between" }}><span>Weak facts</span><Badge tone={weakFacts > 0 ? "warn" : "ok"}>{weakFacts}</Badge></div>
            <div className="row" style={{ justifyContent: "space-between", marginTop: 8 }}><span>Duplicate groups</span><Badge tone={duplicateGroups > 0 ? "warn" : "ok"}>{duplicateGroups}</Badge></div>
          </Card>

          <Card title="Related Nodes">
            <div className="stack">
              {recentNodeCounts.length > 0 || recentSourceNodes.length > 0
                ? (
                  <>
                    {recentNodeCounts.map(([item, count]) => (
                      <div key={item} className="row" style={{ justifyContent: "space-between" }}>
                        <span>{item}</span>
                        <span className="muted">{count}</span>
                      </div>
                    ))}
                    {recentSourceNodes.slice(0, 3).map((item) => (
                      <div key={item} className="row" style={{ justifyContent: "space-between" }}>
                        <span>{item}</span>
                        <span className="muted">recent</span>
                      </div>
                    ))}
                  </>
                )
                : <EmptyState>No related nodes yet.</EmptyState>}
            </div>
          </Card>

          <Card title="Sources">
            <div className="stack">
              {Object.keys(summary?.graph.node_type_counts ?? {}).length > 0
                ? Object.entries(summary?.graph.node_type_counts ?? {}).map(([name, count]) => (
                  <span key={name}>{name} <span className="muted">{count} nodes</span></span>
                ))
                : <EmptyState>No sources loaded.</EmptyState>}
            </div>
          </Card>

          <Card title="Actions">
            <div className="grid">
              <Link href="/chat">
                <Button tone="neutral" type="button">
                  Open in Chat
                </Button>
              </Link>
              <Button type="button" tone="neutral" disabled>
                Add Note
              </Button>
              <Button type="button" tone="neutral" disabled>
                Link Node
              </Button>
              <Button type="button" tone="danger" disabled>
                Flag for Review
              </Button>
            </div>
          </Card>
        </aside>
      </div>
    </AppShell>
  );
}
