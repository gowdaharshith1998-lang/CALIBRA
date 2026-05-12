"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { getHealth, getModels, getReadiness, pullModel, activateModel, unloadModel } from "@/lib/api";
import { ModelSummary, ModelsPayload } from "@/lib/types";

function providerBadgeTone(provider: string): "ok" | "purple" | "warn" {
  const value = provider.toLowerCase();
  if (value.includes("hf") || value.includes("huggingface")) {
    return "ok";
  }
  if (value.includes("ollama")) {
    return "purple";
  }
  return "warn";
}

export default function ModelsPage(): JSX.Element {
  const [payload, setPayload] = useState<ModelsPayload>({ models: [], active_model_id: null });
  const [modelId, setModelId] = useState("");
  const [provider, setProvider] = useState("");
  const [dryRun, setDryRun] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [err, setErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";

  const activeModel = useMemo(
    () => payload.models.find((item) => item.id === payload.active_model_id) ?? null,
    [payload],
  );
  const installedModels = useMemo(
    () => payload.models.filter((item) => item.local_path || item.status === "downloaded"),
    [payload.models],
  );
  const hasModels = payload.models.length > 0;

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, models] = await Promise.all([getHealth(), getReadiness(), getModels()]);
      setRuntimeStatus(readiness.status || health.status);
      setPayload(models);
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

  async function onPull(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      await pullModel(modelId, {
        provider: provider || undefined,
        dry_run: dryRun,
      });
      await refresh();
      setMessage(dryRun ? `Dry-run completed for ${modelId || "model"}` : `Pull requested for ${modelId || "model"}`);
      if (!dryRun) {
        setModelId("");
      }
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onActivate(item: ModelSummary) {
    try {
      setBusy(true);
      await activateModel(item.id);
      await refresh();
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onUnload() {
    try {
      setBusy(true);
      await unloadModel();
      await refresh();
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell activePath="/models" title="Models" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Model Hub"
        subtitle="Download, register, and switch local model runtimes."
      />

      <Card title="Model Action Center">
        <form className="form-grid form" onSubmit={onPull}>
          <Input
            required
            value={modelId}
            onChange={(event) => setModelId(event.target.value)}
            placeholder="hf:HuggingFaceTB/SmolLM2-360M-Instruct"
          />
          <Input
            value={provider}
            onChange={(event) => setProvider(event.target.value)}
            placeholder="provider hint (optional): hf, ollama, gguf"
          />
          <label className="muted" htmlFor="pullDryRun" style={{ display: "inline-flex", gap: "0.4rem" }}>
            <input
              id="pullDryRun"
              type="checkbox"
              checked={dryRun}
              onChange={(event) => setDryRun(event.target.checked)}
              disabled={busy || disconnected || loading}
            />
            simulate (dry-run)
          </label>
          <Button type="submit" disabled={busy || disconnected || loading}>
            {busy ? "Connecting..." : "Pull / Register"}
          </Button>
        </form>

        <div className="row" style={{ marginTop: "0.7rem", flexWrap: "wrap" }}>
          <Button tone="neutral" type="button" onClick={onUnload} disabled={busy || disconnected || loading}>
            Unload active model
          </Button>
          {activeModel ? <div className="muted">Active: {activeModel.name}</div> : <div className="muted">No active model</div>}
        </div>

        {message ? <div className="muted" style={{ marginTop: "0.6rem" }}>{message}</div> : null}
        {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}
      </Card>

      {loading && <EmptyState>Loading model catalog...</EmptyState>}

      <div className="section-grid two-col">
        <Card title="Model Catalog">
          {disconnected ? (
            <EmptyState>Backend disconnected.</EmptyState>
          ) : hasModels ? (
            payload.models.map((item) => (
              <Card key={item.id} title={`${item.name} (${item.provider})`}>
                <div className="row" style={{ justifyContent: "space-between", alignItems: "center", flexWrap: "wrap" }}>
                  <div className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                    <Badge tone={providerBadgeTone(item.provider)}>{item.provider}</Badge>
                    <span className="muted">{item.status}</span>
                    <span>{item.size_label || "size unknown"}</span>
                  </div>
                  <Button
                    tone={item.active ? "neutral" : "primary"}
                    onClick={() => onActivate(item)}
                    disabled={busy || disconnected || loading || item.active}
                  >
                    {item.active ? "Active" : "Activate"}
                  </Button>
                </div>

                <div className="muted" style={{ marginTop: "0.35rem" }}>Model ID: {item.model_id}</div>
                <div className="muted">Source: {item.source}</div>
                <div className="tag-list">
                  {item.capabilities.map((capability) => (
                    <Badge tone="neutral" key={capability}>
                      {capability}
                    </Badge>
                  ))}
                </div>
              </Card>
            ))
          ) : (
            <EmptyState>No models found in catalog yet.</EmptyState>
          )}
        </Card>

        <Card title="Installed Models">
          {disconnected ? (
            <EmptyState>Backend disconnected.</EmptyState>
          ) : installedModels.length > 0 ? (
            installedModels.map((item) => (
              <Card key={item.id} title={item.name}>
                <div className="row" style={{ justifyContent: "space-between", alignItems: "center", flexWrap: "wrap" }}>
                  <div className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                    <Badge tone={item.active ? "ok" : "neutral"}>{item.active ? "active" : "installed"}</Badge>
                    <span className="muted">{item.local_path ?? "not downloaded"}</span>
                  </div>
                  <div className="muted">{item.size_label || "size unknown"}</div>
                </div>
              </Card>
            ))
          ) : (
            <EmptyState>No installed models yet.</EmptyState>
          )}
        </Card>
      </div>

      <Card title="Model Health Snapshot">
        {disconnected ? (
          <EmptyState>Cannot load health snapshot while backend is disconnected.</EmptyState>
        ) : (
          <>
            <div>Catalog: {payload.models.length}</div>
            <div>Installed: {installedModels.length}</div>
            <div>Active: {activeModel ? activeModel.name : "none"}</div>
            <div>Last checked: {new Date().toLocaleTimeString()}</div>
          </>
        )}
      </Card>
    </AppShell>
  );
}
