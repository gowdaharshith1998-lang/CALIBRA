"use client";

import { FormEvent, useEffect, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Textarea } from "@/components/ui/Textarea";
import { getHealth, getLearningStatus, getMemorySummary, getReadiness, ingestFile, ingestText, rememberText } from "@/lib/api";
import type { LearningStatus, MemoryIngestResponse, MemorySummary } from "@/lib/types";

function formatList(values?: string[] | null): string {
  if (!values || values.length === 0) {
    return "none";
  }
  return values.join(", ");
}

function formatNodeTypeCounts(nodeTypeCounts?: Record<string, number>): string {
  if (!nodeTypeCounts) {
    return "not available";
  }
  return Object.entries(nodeTypeCounts)
    .map(([kind, count]) => `${kind}:${count}`)
    .join(" / ");
}

export default function MemoryPage(): JSX.Element {
  const [summary, setSummary] = useState<MemorySummary | null>(null);
  const [learningStatus, setLearningStatus] = useState<LearningStatus | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [path, setPath] = useState("");
  const [message, setMessage] = useState("");
  const [rememberResult, setRememberResult] = useState<MemoryIngestResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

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
      setSummary(memoryPayload);
      setLearningStatus(learningPayload);
      setErr("");
    } catch (error: unknown) {
      setRuntimeStatus("offline");
      setErr((error as Error).message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refresh();
  }, []);

  async function onRemember(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const response = await rememberText(text);
      setRememberResult(response);
      setMessage("Text remembered.");
      setText("");
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onIngestText(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const response = await ingestText(title, text);
      setRememberResult(response);
      setMessage("Text file source ingested.");
      setTitle("");
      setText("");
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onIngestFile(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const response = await ingestFile(path);
      setRememberResult(response);
      setMessage("File path ingested.");
      setPath("");
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell activePath="/memory" title="Memory" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Memory Graph"
        subtitle="Ingest text and files into graph memory, then inspect beliefs, evidence, and quality flags."
      />

      {loading ? <EmptyState>Loading memory state...</EmptyState> : null}
      {disconnected ? <EmptyState>Backend disconnected.</EmptyState> : null}

      <div className="section-grid two-col">
        <Card title="Memory Summary">
          {!summary ? (
            <EmptyState>No memory summary available.</EmptyState>
          ) : (
            <>
              <div>Nodes: {summary.model_status.node_count}</div>
              <div>Edges: {summary.model_status.edge_count}</div>
              <div>Beliefs: {summary.model_status.belief_count}</div>
              <div>Evidence: {summary.model_status.evidence_count}</div>
              <div>Active model: {summary.model_status.active_model_id || "none"}</div>
              <div>Tools: {String(summary.tools.tool_count ?? 0)}</div>
            </>
          )}
        </Card>

        <Card title="Memory Quality">
          {!learningStatus ? (
            <EmptyState>Loading quality report...</EmptyState>
          ) : (
            <>
              <div>Weak facts: {learningStatus.weak_node_count ?? 0}</div>
              <div>Duplicate groups: {learningStatus.duplicate_group_count ?? 0}</div>
              <div>Trusted examples: {learningStatus.trusted_examples}</div>
              <div>Last eval: {learningStatus.latest_eval || "not run"}</div>
              <div>Queued jobs: {learningStatus.total_queued_jobs}</div>
              <div className="muted" style={{ marginTop: "0.4rem" }}>
                Dream/quality actions: {formatList(learningStatus.recommended_actions)}
              </div>
            </>
          )}
        </Card>
      </div>

      <div className="section-grid two-col">
        <Card title="Source & Evidence">
          {summary ? (
            <>
              <div>Recent facts: {formatList(summary.graph.recent_belief_nodes)}</div>
              <div>Node types: {formatNodeTypeCounts(summary.graph.node_type_counts)}</div>
              <div>Summary updated: {summary.graph.summary_generated_utc ?? "n/a"}</div>
            </>
          ) : (
            <EmptyState>No source information.</EmptyState>
          )}
          {rememberResult ? (
            <div className="stack" style={{ marginTop: "0.5rem" }}>
              <div className="muted">Last ingest result:</div>
              <div>Document: {rememberResult.document_id}</div>
              {rememberResult.evidence_node_id ? <div>Evidence node: {rememberResult.evidence_node_id}</div> : null}
              {rememberResult.claim_node_ids?.length ? (
                <div>Claims: {formatList(rememberResult.claim_node_ids)}</div>
              ) : null}
              {rememberResult.edge_ids?.length ? <div>Edges: {formatList(rememberResult.edge_ids)}</div> : null}
              {rememberResult.skipped_reason ? <div>Skipped reason: {rememberResult.skipped_reason}</div> : null}
              {rememberResult.source_id ? <div>Source ID: {rememberResult.source_id}</div> : null}
            </div>
          ) : null}
        </Card>

        <Card title="Learning Signals">
          {!learningStatus ? (
            <EmptyState>Loading learning state...</EmptyState>
          ) : (
            <>
              <div>Training enabled: {learningStatus.training_enabled ? "enabled" : "disabled"}</div>
              <div>Raw parameter updates: {learningStatus.raw_parameter_disabled ? "disabled" : "enabled"}</div>
              <div>Safe mode: {learningStatus.safe_mode_enabled ? "active" : "inactive"}</div>
            </>
          )}
        </Card>
      </div>

      <div className="section-grid two-col">
        <Card title="Remember Text">
          <form className="form" onSubmit={onRemember}>
            <Textarea
              required
              rows={4}
              value={text}
              onChange={(event) => setText(event.target.value)}
              placeholder="Store a short memory note."
              disabled={disconnected}
            />
            <Button type="submit" disabled={busy || disconnected}>
              Remember
            </Button>
          </form>
        </Card>

        <Card title="Ingest Text Source">
          <form className="form" onSubmit={onIngestText}>
            <Input
              required
              value={title}
              onChange={(event) => setTitle(event.target.value)}
              placeholder="Document title"
              disabled={disconnected}
            />
            <Textarea
              required
              rows={4}
              value={text}
              onChange={(event) => setText(event.target.value)}
              placeholder="Paste longform source text."
              disabled={disconnected}
            />
            <Button type="submit" disabled={busy || disconnected}>
              Ingest text source
            </Button>
          </form>
        </Card>
      </div>

      <Card title="Ingest File Source">
        <form className="form" onSubmit={onIngestFile}>
          <Input
            required
            value={path}
            onChange={(event) => setPath(event.target.value)}
            placeholder="/path/to/source.md"
            disabled={disconnected}
          />
          <Button type="submit" disabled={busy || disconnected}>
            Ingest file path
          </Button>
        </form>
      </Card>

      {message ? <div className="muted">{message}</div> : null}
      {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}
    </AppShell>
  );
}
