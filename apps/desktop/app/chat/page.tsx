"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { Globe2, Monitor, Plus, Send, SlidersHorizontal, Terminal } from "lucide-react";
import Link from "next/link";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Textarea } from "@/components/ui/Textarea";
import { IconTile } from "@/components/ui/Visuals";
import { getAutomationJobs, getMemorySummary, getModels, listSkills, rememberText, sendChat, sendSynth } from "@/lib/api";
import { useRuntimeStatus } from "@/components/runtime/RuntimeStatusContext";
import type {
  ChatResponse,
  ChatTelemetry,
  MemorySummary,
  ModelSummary,
  ModelsPayload,
  SkillPayload,
} from "@/lib/types";

const QUICK_ACTIONS = [
  { title: "Inspect runtime", detail: "Review health and readiness status.", tone: "blue", prompt: "Inspect Calibra runtime health and active model.", mode: "raw" },
  { title: "Check memory", detail: "Review current graph memory state.", tone: "green", prompt: "Summarize the current Calibra memory graph.", mode: "graph" },
  { title: "Run graph query", detail: "Ask for graph-derived facts first.", tone: "purple", prompt: "Search graph memory for the most relevant facts.", mode: "graph" },
  { title: "Ask local model", detail: "Ask a plain-text model response.", tone: "orange", prompt: "Explain what Calibra can do in this local desktop app.", mode: "raw" },
] as const;

const MODES = [
  { id: "raw", label: "Raw" },
  { id: "graph", label: "Graph" },
  { id: "skill-assisted", label: "Skills" },
  { id: "synth", label: "Synth" },
] as const;

const CHAT_SURFACES = [
  { id: "gui", label: "GUI Chat", icon: Monitor },
  { id: "terminal", label: "Terminal", icon: Terminal },
] as const;

type ConversationEntry = {
  id: string;
  role: "user" | "assistant";
  text: string;
  mode?: string;
  modelId?: string | null;
  facts?: string[];
  uncertainty?: number | null;
  verifierStatus?: string;
  telemetry?: ChatTelemetry;
};

function normalizeResponse(response: ChatResponse, requestMode: string): ConversationEntry {
  return {
    id: `${Date.now()}-${Math.random()}`,
    role: "assistant",
    text: response.response,
    mode: requestMode,
    modelId: response.model_id,
    facts: response.facts,
    uncertainty: response.uncertainty,
    verifierStatus: response.verifier_status,
    telemetry: response.telemetry,
  };
}

export default function ChatPage(): JSX.Element {
  const [models, setModels] = useState<ModelsPayload>({ models: [], active_model_id: null });
  const [memory, setMemory] = useState<MemorySummary | null>(null);
  const [skills, setSkills] = useState<SkillPayload[]>([]);
  const [activity, setActivity] = useState<string[]>([]);
  const [mode, setMode] = useState("graph");
  const [surface, setSurface] = useState<"gui" | "terminal">("gui");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ConversationEntry[]>([]);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [webEnabled, setWebEnabled] = useState(false);
  const [toolsEnabled, setToolsEnabled] = useState(false);

  const runtime = useRuntimeStatus();
  const disconnected = runtime.disconnected;
  const activeModel = useMemo(
    () => models.models.find((item) => item.id === (selectedModelId || models.active_model_id)) ?? models.models[0] ?? null,
    [models, selectedModelId],
  );

  async function refresh() {
    setLoading(true);
    try {
      const [modelPayload, memoryPayload, skillPayload, jobsPayload] = await Promise.all([
        getModels(),
        getMemorySummary(),
        listSkills(),
        getAutomationJobs(),
      ]);
      setModels(modelPayload);
      setMemory(memoryPayload);
      setSkills(skillPayload.skills);
      setActivity(jobsPayload.jobs.slice(-3).map((job) => job.goal));
      if (!selectedModelId && modelPayload.active_model_id) {
        setSelectedModelId(modelPayload.active_model_id);
      }
      setErr("");
    } catch (error: unknown) {
      setModels({ models: [], active_model_id: null });
      setErr("");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const q = params.get("q");
    if (q) {
      setQuestion(q);
    }
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function onAddContext() {
    const text = question.trim();
    if (!text) {
      setErr("Type text first, then add it to memory context.");
      return;
    }
    setBusy(true);
    setErr("");
    try {
      await rememberText(text);
      setMessages((previous) => [
        ...previous,
        { id: `${Date.now()}-m`, role: "assistant", text: "Saved that text into Calibra memory.", mode: "memory", modelId: null },
      ]);
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  function applyQuickAction(action: (typeof QUICK_ACTIONS)[number]) {
    setMode(action.mode);
    setQuestion(action.prompt);
    if (action.title === "Run graph query") {
      setToolsEnabled(true);
    }
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const userMessage = question.trim();
    if (!userMessage) {
      return;
    }

    setMessages((previous) => [
      ...previous,
      { id: `${Date.now()}-u`, role: "user", text: userMessage, mode, modelId: selectedModelId || null },
    ]);
    setQuestion("");
    setBusy(true);
    setErr("");

    try {
      const payload = {
        message: userMessage,
        mode,
        model_id: selectedModelId || null,
        web_enabled: webEnabled,
        tools_enabled: toolsEnabled,
        remember: true,
      };
      const response = mode === "synth" ? await sendSynth(payload) : await sendChat(payload);
      setMessages((previous) => [...previous, normalizeResponse(response, mode)]);
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const hasModels = models.models.length > 0;
  const canSend = !busy && !disconnected && hasModels;
  const nodeCount = memory?.model_status.node_count ?? memory?.graph.node_count ?? 0;
  const edgeCount = memory?.model_status.edge_count ?? memory?.graph.edge_count ?? 0;
  const visibleSkills = skills.length > 0 ? skills.slice(0, 4) : [];
  const recentAgentActivity = activity.length > 0 ? activity : [];
  const terminalLines = messages.flatMap((entry) => {
    const prefix = entry.role === "user" ? "you" : "calibra";
    return [`${prefix}> ${entry.text}`];
  });

  const historyRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const node = historyRef.current;
    if (!node) return;
    node.scrollTop = node.scrollHeight;
  }, [messages.length, busy]);

  return (
    <AppShell
      activePath="/chat"
      title="Chat"
      activeModelName={activeModel?.name}
    >
      <div className="chat-layout">
        <section className="chat-stream">
          <div className="chat-header">
            <div>
              <h2>{surface === "gui" ? "Chat with your live runtime." : "Calibra terminal."}</h2>
              <p className="muted">{surface === "gui" ? "What can Calibra help you build today?" : "Command-style chat backed by the same local runtime."}</p>
            </div>
            <div className="button-group">
              <Badge tone={runtime.state === "healthy" ? "ok" : runtime.state === "offline" ? "bad" : "warn"}>
                {runtime.state === "healthy" ? "Local runtime healthy" : runtime.state === "offline" ? "Local runtime offline" : "Local runtime degraded"}
              </Badge>
              <Badge tone="purple">Graph memory {memory ? "active" : "loading"}</Badge>
              <Badge tone="blue">Skills {skills.length}</Badge>
              {CHAT_SURFACES.map((item) => {
                const Icon = item.icon;
                const selected = surface === item.id;
                return (
                  <Button
                    key={item.id}
                    type="button"
                    tone={selected ? "primary" : "neutral"}
                    onClick={() => setSurface(item.id)}
                  >
                    <Icon size={16} /> {item.label}
                  </Button>
                );
              })}
            </div>
          </div>

          <div ref={historyRef} className="conversation-history">
            {surface === "terminal" ? (
              <div className="console">
                <div><strong>calibra-terminal</strong> mode={mode} model={activeModel?.name ?? "none"}</div>
                <div>- Runtime: {runtime.state}</div>
                <div>- Memory: {nodeCount.toLocaleString()} nodes / {edgeCount.toLocaleString()} edges</div>
                <br />
                {terminalLines.length > 0
                  ? terminalLines.map((line, index) => <div key={`${line}-${index}`}>{line}</div>)
                  : <div className="muted">Type a message below. Commands and questions use the same runtime path.</div>}
              </div>
            ) : messages.length === 0 ? (
              <EmptyState>Send a message to start the conversation.</EmptyState>
            ) : (
              <div className="stack">
                {messages.map((entry) => {
                  const tooled = entry.telemetry?.tool_plan;
                  const factsUsed = entry.telemetry?.facts_used ?? entry.facts ?? [];
                  const verifier = entry.telemetry?.verifier ?? entry.verifierStatus;
                  const notes = entry.telemetry?.notes ?? [];
                  const unverified = entry.role === "assistant" && entry.telemetry?.unverified === true;
                  const score = entry.telemetry?.faithfulness_score ?? null;
                  const hasDetails =
                    Boolean(tooled) || factsUsed.length > 0 || Boolean(verifier) || notes.length > 0 || score !== null;
                  return (
                    <div key={entry.id} className="surface-tile">
                      <div className="row" style={{ justifyContent: "space-between" }}>
                        <strong>{entry.role === "user" ? "You" : "Calibra"}</strong>
                        {entry.mode ? <Badge tone="neutral">{entry.mode}</Badge> : null}
                      </div>
                      {unverified ? (
                        <div className="caution-banner">
                          This response may contain unverified claims. It was not promoted to evidence/KNOW in memory.
                        </div>
                      ) : null}
                      <p>{entry.text}</p>
                      {entry.role === "assistant" && hasDetails ? (
                        <details className="reply-details">
                          <summary>Details</summary>
                          {tooled ? (
                            <p className="muted">
                              Tool plan: {tooled.actions_taken.length > 0 ? tooled.actions_taken.join(", ") : "no actions"}
                              {tooled.unsafe_actions_blocked.length > 0
                                ? `; blocked: ${tooled.unsafe_actions_blocked.join(", ")}`
                                : ""}
                              {tooled.weights_mutated ? "; weights mutated" : ""}
                            </p>
                          ) : null}
                          {factsUsed.length > 0 ? (
                            <p className="muted">Facts used: {factsUsed.join(" | ")}</p>
                          ) : null}
                          {verifier ? <p className="muted">Verifier: {verifier}</p> : null}
                          {score !== null ? (
                            <p className="muted">Faithfulness score: {score.toFixed(3)}</p>
                          ) : null}
                          {notes.length > 0 ? <p className="muted">Notes: {notes.join("; ")}</p> : null}
                        </details>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            )}
            {err ? <EmptyState>{err}</EmptyState> : null}
          </div>

          {surface === "gui" ? (
            <div className="quick-strip">
              {QUICK_ACTIONS.map((action) => (
                <button
                  key={action.title}
                  type="button"
                  className="card quick-card"
                  onClick={() => applyQuickAction(action)}
                >
                  <IconTile label={action.title} tone={action.tone} />
                  <div>
                    <strong>{action.title}</strong>
                    <p className="muted">{action.detail}</p>
                  </div>
                </button>
              ))}
            </div>
          ) : null}

          <Card className="composer-card">
            <form className="form" onSubmit={onSubmit}>
              <Textarea
                rows={surface === "terminal" ? 1 : 2}
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder={
                  surface === "terminal"
                    ? "calibra> ask, synthesize, inspect memory..."
                    : hasModels ? "Ask anything or give a command..." : "Load backend/models to start chatting"
                }
                disabled={disconnected}
              />
              <div className="row" style={{ justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
                <div className="button-group">
                  <button
                    type="button"
                    className="icon-button"
                    aria-label="Add context"
                    onClick={() => void onAddContext()}
                    disabled={busy || disconnected || !question.trim()}
                  >
                    <Plus size={18} />
                  </button>
                  <Button
                    type="button"
                    tone="neutral"
                    onClick={() => setWebEnabled((previous) => !previous)}
                    disabled={disconnected}
                  >
                    <Globe2 size={16} /> {webEnabled ? "Web on" : "Web off"}
                  </Button>
                  <Button
                    type="button"
                    tone="neutral"
                    onClick={() => setToolsEnabled((previous) => !previous)}
                    disabled={disconnected}
                  >
                    <SlidersHorizontal size={16} /> {toolsEnabled ? "Tools on" : "Tools"}
                  </Button>
                  <select
                    value={mode}
                    onChange={(event) => setMode(event.target.value)}
                    style={{ width: 122 }}
                    disabled={disconnected}
                  >
                    {MODES.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                  </select>
                  <select
                    value={selectedModelId}
                    onChange={(event) => setSelectedModelId(event.target.value)}
                    disabled={loading || disconnected || !hasModels}
                    style={{ width: 168 }}
                    aria-label="Change active model"
                  >
                    <option value="">{activeModel?.name ?? "No active model"}</option>
                    {models.models.map((item: ModelSummary) => (
                      <option key={item.id} value={item.id}>{item.name}</option>
                    ))}
                  </select>
                </div>
                <div className="button-group">
                  <button type="submit" className="icon-button" disabled={!canSend || !question.trim()} aria-label={busy ? "Running" : "Send"}>
                    <Send size={17} />
                  </button>
                </div>
              </div>
            </form>
          </Card>
        </section>

        <aside className="grid">
          <Card title="Memory" action={<Badge tone="ok">Active</Badge>}>
            <div className="stack">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <span className="mini-label">Nodes</span>
                <strong>{nodeCount.toLocaleString()}</strong>
              </div>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <span className="mini-label">Memories</span>
                <strong>{edgeCount.toLocaleString()}</strong>
              </div>
              {memory?.graph?.summary_generated_utc ? (
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="mini-label">Last update</span>
                  <span className="muted">{new Date(memory.graph.summary_generated_utc).toLocaleTimeString()}</span>
                </div>
              ) : null}
            </div>
            <Link href="/memory">
              <Button tone="neutral" type="button" style={{ width: "100%", marginTop: 12 }}>
                Open memory
              </Button>
            </Link>
          </Card>

          <Card title="Active model" action={<span className="kebab">...</span>}>
            <div className="row" style={{ gap: 12 }}>
              <span className="model-cube" style={{ width: 46, height: 46, borderRadius: 10 }} />
              <div>
                <h3>{activeModel?.name ?? "No active model"}</h3>
                <p className="muted">
                  {(activeModel?.size_label && String(activeModel.size_label)) || "Size unknown"} -
                  {activeModel?.metadata?.quantization ? ` ${String(activeModel.metadata.quantization)}` : " quantization unknown"}
                  <br />
                  Context {activeModel?.metadata?.context ? String(activeModel.metadata.context) : "unknown"}<br />
                  Path {activeModel?.local_path ?? "unknown"}
                </p>
                <Badge tone={activeModel ? "ok" : "warn"}>{activeModel ? "Running" : "Idle"}</Badge>
              </div>
            </div>
          </Card>

          <Card title="Skills in use">
            <div className="stack">
              {(visibleSkills.length > 0 ? visibleSkills.map((skill) => skill.name) : ["No skills installed"]).map((item, index) => (
                <div key={item} className="row" style={{ gap: 10 }}>
                  <IconTile label={item} tone={index % 2 === 0 ? "purple" : "blue"} />
                  <span>{item}</span>
                </div>
              ))}
            </div>
          </Card>

          <Card title="Recent agent activity">
            <div className="stack">
              {(recentAgentActivity.length > 0 ? recentAgentActivity : ["No recent automation jobs"]).map((item, index) => (
                <div key={`${item}-${index}`} className="row" style={{ justifyContent: "space-between", gap: 10 }}>
                  <span>{item}</span>
                  <Badge tone="ok">{index === 0 ? "latest" : `${index + 1} previous`}</Badge>
                </div>
              ))}
            </div>
          </Card>

          <Card title="Runtime">
            <div className="stack">
              <div className="row" style={{ justifyContent: "space-between" }}><span>Nodes</span><span>{nodeCount}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>Edges</span><span>{edgeCount}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <span>Beliefs</span>
                <span>{memory?.model_status.belief_count ?? "0"}</span>
              </div>
            </div>
          </Card>
        </aside>
      </div>
    </AppShell>
  );
}
