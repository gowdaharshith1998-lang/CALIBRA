"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { IconTile } from "@/components/ui/Visuals";
import { activateModel, getModels, pullModel, unloadModel } from "@/lib/api";
import { useRuntimeStatus } from "@/components/runtime/RuntimeStatusContext";
import type { ModelSummary, ModelsPayload } from "@/lib/types";

type ProviderSummary = {
  provider: string;
  count: number;
  activeCount: number;
  status: string;
};

function normalizeModelInput(rawModelId: string): string {
  const value = rawModelId.trim();
  if (!value) {
    return "";
  }

  if (value.includes("://")) {
    try {
      const parsed = new URL(value);
      if (parsed.hostname === "huggingface.co") {
        const segments = parsed.pathname.split("/").filter(Boolean);
        const suffix = (
          segments[0] === "models" || segments[0] === "datasets"
            ? `${segments[1] ?? ""}/${segments[2] ?? ""}`
            : `${segments[0] ?? ""}/${segments[1] ?? ""}`
        ).replace(/\/+$/, "");
        return suffix ? `hf:${suffix}` : value;
      }
      if (parsed.protocol === "hf:") {
        return value.replace(/^hf:/, "hf:");
      }
    } catch {
      return value;
    }
  }

  return value;
}

function inferProviderFromModel(value: string): string | undefined {
  const trimmed = value.trim();
  if (!trimmed) {
    return undefined;
  }
  if (trimmed.toLowerCase().endsWith(".gguf")) {
    return "gguf";
  }
  if (trimmed.startsWith("hf:")) {
    return "hf";
  }
  if (trimmed.startsWith("ollama:")) {
    return "ollama";
  }
  if (trimmed.startsWith("gguf:")) {
    return "gguf";
  }
  return undefined;
}

function statusTone(status: string): "ok" | "warn" | "bad" | "neutral" {
  const value = String(status || "").toLowerCase();
  if (value.includes("run") || value.includes("active") || value.includes("download")) {
    return "ok";
  }
  if (value.includes("load") || value.includes("pull")) {
    return "warn";
  }
  if (value.includes("fail")) {
    return "bad";
  }
  return "neutral";
}

function toText(value: unknown, fallback = "unknown"): string {
  return value === undefined || value === null || value === "" ? fallback : String(value);
}

function relativeFromNow(iso: string): string {
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "—";
  const seconds = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (seconds < 5) return "just now";
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  return `${Math.floor(seconds / 3600)}h ago`;
}

const EM_DASH = "—";

export default function ModelsPage(): JSX.Element {
  const [payload, setPayload] = useState<ModelsPayload>({ models: [], active_model_id: null });
  const [modelId, setModelId] = useState("");
  const [provider, setProvider] = useState("");
  const [displayMode, setDisplayMode] = useState<"grid" | "list">("grid");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [err, setErr] = useState("");

  const runtime = useRuntimeStatus();
  const disconnected = runtime.disconnected;
  const activeModel = useMemo(
    () =>
      payload.models.find((item) => item.id === payload.active_model_id) ??
      payload.models.find((item) => item.active) ??
      payload.models[0] ??
      null,
    [payload],
  );

  const installedModels = useMemo(
    () => payload.models.filter((item) => item.local_path || item.status === "downloaded" || item.active),
    [payload.models],
  );

  const providerCards = useMemo(() => {
    const grouped = payload.models.reduce((acc, item) => {
      const key = item.provider || "Unknown";
      const value = acc.get(key) ?? { provider: key, count: 0, activeCount: 0, status: "configured" };
      value.count += 1;
      if (item.active) {
        value.activeCount += 1;
        value.status = item.status;
      }
      acc.set(key, value);
      return acc;
    }, new Map<string, ProviderSummary>());
    return Array.from(grouped.values()).map((item) => item);
  }, [payload.models]);

  const modelActivityRows = useMemo(
    () =>
      payload.models.slice(0, 5).map((item) => ({
        name: item.name,
        size: item.size_label,
        status: item.status,
        tone: statusTone(item.status),
      })),
    [payload.models],
  );

  const runtimeMemory = useMemo(() => {
    if (!activeModel) {
      return null;
    }
    const md = (activeModel.metadata ?? {}) as Record<string, unknown>;
    const quantization = toText(md.quantization, EM_DASH);
    const contextWindow = toText(md.context, EM_DASH);
    const r = activeModel.resources;
    return {
      provider: activeModel.provider || EM_DASH,
      status: activeModel.status || EM_DASH,
      size: activeModel.size_label || EM_DASH,
      quantization,
      contextWindow,
      source: activeModel.source || EM_DASH,
      localPath: activeModel.local_path || "Not configured",
      ram: r && r.ram_mb !== null && r.ram_mb !== undefined
        ? `${Math.round(r.ram_mb)} MB`
        : r && r.loaded === false
          ? "Not loaded"
          : EM_DASH,
      vram: r && r.vram_mb !== null && r.vram_mb !== undefined
        ? `${Math.round(r.vram_mb)} MB`
        : r && r.loaded === false
          ? "Not loaded"
          : EM_DASH,
      cpu: r && r.cpu_percent !== null && r.cpu_percent !== undefined
        ? `${r.cpu_percent.toFixed(1)}%`
        : EM_DASH,
      resourcesUpdatedAt: r?.last_updated_utc ?? null,
    };
  }, [activeModel]);

  const catalogCount = payload.models.length;
  const installedCount = installedModels.length;
  const activeCount = payload.models.filter((item) => item.active).length;

  const modelGridClass = displayMode === "grid" ? "grid cols-3" : "grid";

  async function refresh() {
    setLoading(true);
    try {
      const models = await getModels();
      setPayload(models);
      setErr("");
    } catch (error: unknown) {
      setPayload({ models: [], active_model_id: null });
      setErr("Runtime model catalog could not be loaded yet.");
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
      const resolvedModelId = normalizeModelInput(modelId);
      const resolvedProvider = provider || inferProviderFromModel(resolvedModelId);
      await pullModel(resolvedModelId, { provider: resolvedProvider, dry_run: false });
      await refresh();
      setMessage(`Pull requested for ${resolvedModelId}.`);
      setModelId("");
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onActivate(item: ModelSummary) {
    setBusy(true);
    try {
      await activateModel(item.id);
      await refresh();
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onUnload() {
    setBusy(true);
    try {
      await unloadModel();
      await refresh();
      setMessage("All models unloaded.");
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell
      activePath="/models"
      title="Models"
      activeModelName={activeModel?.name}
    >
      <SectionHeader
        title="Models"
        subtitle="Manage your local open-source models."
      />

      <div className="models-layout">
        <section className="grid">
          <Card className="model-hero">
            <span className="model-cube" />
            <div>
              <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
                <h2 style={{ margin: 0 }}>{activeModel?.name ?? "No active model"}</h2>
                <Badge tone="neutral">Local</Badge>
                <Badge tone={activeModel ? "ok" : "warn"}>
                  {activeModel ? "Available" : "Idle"}
                </Badge>
              </div>
              <div className="spec-row" style={{ marginTop: 12 }}>
                <div><span>Provider</span>{runtimeMemory?.provider ?? "Unknown"}</div>
                <div><span>Quantization</span>{runtimeMemory?.quantization ?? "unknown"}</div>
                <div><span>Context</span>{runtimeMemory?.contextWindow ?? "unknown"}</div>
                <div><span>Runtime</span>{runtimeMemory?.source ?? "unknown"}</div>
              </div>
            </div>
            <div className="button-group" style={{ justifyContent: "flex-end" }}>
              <Button type="button" tone="neutral" disabled>
                Configure
              </Button>
              <Button
                type="button"
                tone="neutral"
                onClick={onUnload}
                disabled={busy || disconnected || !activeModel}
              >
                Unload
              </Button>
            </div>
          </Card>

            <div className="row" style={{ justifyContent: "space-between" }}>
              <h3 style={{ margin: 0 }}>
                Installed Models <Badge tone="neutral">{installedModels.length}</Badge>
              </h3>
              <div className="button-group">
                <Button
                  tone="neutral"
                  type="button"
                  onClick={() => setDisplayMode("grid")}
                  disabled={displayMode === "grid"}
                >
                  Grid
                </Button>
                <Button
                  tone="ghost"
                  type="button"
                  onClick={() => setDisplayMode("list")}
                  disabled={displayMode === "list"}
                >
                  List
                </Button>
              </div>
            </div>

          {loading ? <EmptyState>Loading model catalog...</EmptyState> : null}
          {err ? <EmptyState>{err}</EmptyState> : null}

          <div className={modelGridClass}>
            {(installedModels.length > 0 ? installedModels : payload.models).map((item) => (
              <Card key={item.id}>
                <div className="row" style={{ justifyContent: "space-between", gap: 12 }}>
                  <div className="row" style={{ gap: 12 }}>
                    <span className="model-cube" style={{ width: 36, height: 36, borderRadius: 9 }} />
                    <div>
                      <h3>{item.name}</h3>
                      <p className="muted">{item.provider}</p>
                    </div>
                  </div>
                  <Badge tone={item.active ? "ok" : statusTone(item.status)}>{item.active ? "Active" : item.status}</Badge>
                </div>
                <div className="tag-list" style={{ marginTop: 10 }}>
                  <Badge tone="neutral">{item.size_label || "size unknown"}</Badge>
                  {item.capabilities.slice(0, 2).map((capability) => (
                    <Badge key={capability} tone="blue">{capability}</Badge>
                  ))}
                </div>
                <Button
                  tone={item.active ? "neutral" : "primary"}
                  type="button"
                  onClick={() => onActivate(item)}
                  disabled={busy || disconnected || item.active}
                  style={{ width: "100%", marginTop: 14 }}
                >
                  {item.active ? "Active" : "Activate"}
                </Button>
              </Card>
            ))}
          </div>

          <Card
            title="Discover / Download Models"
            subtitle="Pull or register a local model through the existing runtime API."
          >
            <form className="form-grid" onSubmit={onPull}>
                <Input
                  required
                  value={modelId}
                  onChange={(event) => setModelId(event.target.value)}
                  placeholder="hf:org/model, https://huggingface.co/org/model, ollama:model, or /path/model.gguf"
                  disabled={busy || disconnected}
                />
              <Input
                value={provider}
                onChange={(event) => setProvider(event.target.value)}
                placeholder="provider hint: hf, ollama, gguf"
                disabled={busy || disconnected}
              />
              <Button type="submit" disabled={busy || disconnected || !modelId.trim()}>Pull / Install</Button>
              <Button type="button" tone="neutral" disabled>
                Open model folder (API not exposed)
              </Button>
            </form>
            {catalogCount > 0 ? (
              <p className="muted" style={{ margin: 14, marginBottom: 0 }}>
                Catalog: {catalogCount} · Installed: {installedCount} · Active: {activeCount}
              </p>
            ) : (
              <p className="muted" style={{ margin: 14, marginBottom: 0 }}>No local models yet. Use the form above.</p>
            )}
          </Card>

          <div className="grid cols-3">
            {providerCards.map((card) => (
              <Card key={card.provider}>
                <div className="row" style={{ gap: 12 }}>
                  <IconTile label={card.provider} tone={card.activeCount > 0 ? "green" : "blue"} />
                  <div>
                    <strong>{card.provider}</strong>
                    <p className="muted">{card.count} installed model(s)</p>
                    <Badge tone={card.activeCount > 0 ? "ok" : "neutral"}>
                      {card.activeCount > 0 ? "Active" : "Configured"}
                    </Badge>
                  </div>
                </div>
              </Card>
            ))}
            {providerCards.length === 0 ? (
              <Card title="Providers">
                <p className="muted">No active providers yet. Pull and activate one model to bootstrap runtime providers.</p>
              </Card>
            ) : null}
          </div>

          <Card title="Model Activity">
            {modelActivityRows.length > 0 ? (
              <table className="table">
                <tbody>
                  {modelActivityRows.map((row) => (
                    <tr key={row.name}>
                      <td><Badge tone={row.tone}>{row.status}</Badge></td>
                      <td>{row.name}</td>
                      <td>{row.size}</td>
                      <td>local</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : <EmptyState>No model activity captured yet.</EmptyState>}
          </Card>

          {message ? <EmptyState>{message}</EmptyState> : null}
        </section>

        <aside className="grid">
          <Card title={activeModel?.name ?? "No active model"} action={<Badge tone="neutral">Local</Badge>}>
            <div className="row" style={{ gap: 12 }}>
              <span className="model-cube" style={{ width: 46, height: 46, borderRadius: 10 }} />
              <div>
                <h3>{activeModel?.name ?? "No active model"}</h3>
                <Badge tone={activeModel ? "ok" : "warn"}>{runtimeMemory?.status ?? "Unavailable"}</Badge>
              </div>
            </div>
            <div className="divider" />
            <div className="stack">
              <div className="row" style={{ justifyContent: "space-between" }}><span>Status</span><Badge tone={activeModel ? "ok" : "warn"}>{runtimeMemory?.status ?? "Idle"}</Badge></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>Provider</span><span>{runtimeMemory?.provider ?? "Unknown"}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>Quantization</span><span>{runtimeMemory?.quantization ?? "unknown"}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>Context Window</span><span>{runtimeMemory?.contextWindow ?? "unknown"}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>Local Path</span><span className="muted">{runtimeMemory?.localPath ?? "Not configured"}</span></div>
            </div>
            <div className="divider" />
            <h3>Resources</h3>
            <div className="stack">
              <div className="row" style={{ justifyContent: "space-between" }}><span>RAM</span><span>{runtimeMemory?.ram ?? EM_DASH}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>VRAM</span><span>{runtimeMemory?.vram ?? EM_DASH}</span></div>
              <div className="row" style={{ justifyContent: "space-between" }}><span>CPU</span><span>{runtimeMemory?.cpu ?? EM_DASH}</span></div>
              {runtimeMemory?.resourcesUpdatedAt ? (
                <p className="muted" style={{ margin: 0, fontSize: 12 }}>
                  Updated {relativeFromNow(runtimeMemory.resourcesUpdatedAt)}
                </p>
              ) : null}
            </div>
            <div className="divider" />
            <h3>Capabilities</h3>
            <div className="tag-list">
              {(activeModel?.capabilities.length ? activeModel.capabilities : ["Text Generation", "Chat", "Tool Use"]).map((item) => (
                <Badge key={item} tone="neutral">{item}</Badge>
              ))}
            </div>
            <div className="divider" />
              <div className="grid">
                <Button type="button" tone="neutral" disabled>
                  Configure Model
                </Button>
                <Button type="button" tone="neutral" disabled>
                  Benchmark
                </Button>
                <Button type="button" tone="danger" disabled>
                  Remove Model
                </Button>
              </div>
            </Card>
        </aside>
      </div>
    </AppShell>
  );
}
