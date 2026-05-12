"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Tabs } from "@/components/ui/Tabs";
import { Textarea } from "@/components/ui/Textarea";
import { getHealth, getReadiness, getModels, sendChat, sendSynth } from "@/lib/api";
import { ChatResponse, ModelSummary, ModelsPayload } from "@/lib/types";

const MODES = [
  { id: "raw", label: "Raw" },
  { id: "graph", label: "Graph" },
  { id: "skill-assisted", label: "Skill-Assisted" },
  { id: "synth", label: "Deterministic Synth" },
];

type ConversationEntry = {
  id: string;
  role: "user" | "assistant";
  text: string;
  mode?: string;
  modelId?: string | null;
  facts?: string[];
  uncertainty?: number | null;
  verifierStatus?: string;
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
  };
}

export default function ChatPage(): JSX.Element {
  const [models, setModels] = useState<ModelsPayload>({ models: [], active_model_id: null });
  const [mode, setMode] = useState("raw");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ConversationEntry[]>([]);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";
  const hasModels = models.models.length > 0;

  const activeModel = useMemo(
    () => models.models.find((item) => item.id === models.active_model_id) ?? null,
    [models],
  );

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, modelPayload] = await Promise.all([getHealth(), getReadiness(), getModels()]);
      setRuntimeStatus(readiness.status || health.status);
      setModels(modelPayload);
      if (!selectedModelId && modelPayload.active_model_id) {
        setSelectedModelId(modelPayload.active_model_id);
      }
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

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const userMessage = question.trim();
    if (!userMessage) {
      return;
    }

    const userEntry: ConversationEntry = {
      id: `${Date.now()}-u`,
      role: "user",
      text: userMessage,
      mode,
      modelId: selectedModelId || null,
    };

    setMessages((previous) => [...previous, userEntry]);
    setQuestion("");
    setBusy(true);
    setErr("");

    try {
      const response =
        mode === "synth"
          ? await sendSynth({ message: userMessage, mode, model_id: selectedModelId || null })
          : await sendChat({
              message: userMessage,
              mode,
              model_id: selectedModelId || null,
            });
      const assistantEntry = normalizeResponse(response, mode);
      setMessages((previous) => [...previous, assistantEntry]);
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const canSend = !busy && !disconnected && hasModels;

  return (
    <AppShell activePath="/chat" title="Chat" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Model Chat"
        subtitle="Ask locally available models with optional graph context and skill assistance."
      />

      <Card title="Conversation">
        <form onSubmit={onSubmit} className="form">
          <label htmlFor="chat-mode">Mode</label>
          <Tabs tabs={MODES} value={mode} onChange={setMode} />

          <label htmlFor="chat-model">Model</label>
          <select
            id="chat-model"
            value={selectedModelId}
            onChange={(event) => setSelectedModelId(event.target.value)}
            className="input"
            disabled={loading || disconnected || !hasModels}
          >
            <option value="">Auto (active model)</option>
            {models.models.map((item: ModelSummary) => (
              <option key={item.id} value={item.id}>
                {item.name} ({item.provider}) {item.active ? "— active" : ""}
              </option>
            ))}
          </select>

          <Textarea
            required
            rows={3}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder={hasModels ? "What would you like to explore?" : "Load backend/models to start chatting"}
            disabled={disconnected}
          />
          <Button type="submit" disabled={!canSend || !question.trim()}>
            {busy ? "Running..." : "Send"}
          </Button>
        </form>

        {loading ? <EmptyState>Loading models and runtime state...</EmptyState> : null}
        {disconnected ? <EmptyState>Backend disconnected. Start local API to continue.</EmptyState> : null}
        {activeModel ? <div className="muted" style={{ marginTop: "0.5rem" }}>Active model: {activeModel.name}</div> : null}
        {!hasModels && !loading && !disconnected ? (
          <EmptyState>No models discovered yet. Pull a model from the Models page first.</EmptyState>
        ) : null}
      </Card>

      <Card title="Response Log">
        {messages.length === 0 ? <EmptyState>No messages yet.</EmptyState> : null}
        {messages.map((entry) => (
          <div key={entry.id} style={{ marginBottom: "0.7rem" }}>
            <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
              <strong>{entry.role === "user" ? "You" : "Calibra"}</strong>
              {entry.mode ? <Badge tone="neutral">{entry.mode}</Badge> : null}
            </div>
            <div>{entry.text}</div>
            {entry.role === "assistant" ? (
              <div className="stack" style={{ marginTop: "0.35rem" }}>
                {entry.modelId ? <div className="muted">Model: {entry.modelId}</div> : null}
                {entry.verifierStatus ? <div className="muted">Verifier: {entry.verifierStatus}</div> : null}
                {entry.uncertainty != null ? (
                  <div className="muted">Uncertainty: {Math.round(entry.uncertainty * 100)}%</div>
                ) : null}
                {entry.facts && entry.facts.length > 0 ? (
                  <div>
                    <div className="muted">Facts used:</div>
                    <ul style={{ marginTop: "0.25rem" }}>
                      {entry.facts.map((fact) => (
                        <li key={fact}>{fact}</li>
                      ))}
                    </ul>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        ))}
      </Card>

      {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}
    </AppShell>
  );
}
