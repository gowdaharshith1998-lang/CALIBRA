"use client";

import { FormEvent, useEffect, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Toggle } from "@/components/ui/Visuals";
import { getHealth, getModels, getReadiness, getSettings, updateSettings } from "@/lib/api";
import type { SettingsPayload } from "@/lib/types";

const DEFAULT_SETTINGS: SettingsPayload = {
  vault_path: null,
  model_cache_path: null,
  local_api_port: 8765,
  enable_ollama: true,
  enable_huggingface: true,
  enable_llama_cpp: true,
  safe_mode: true,
  training_enabled: false,
  raw_param_enabled: false,
  telemetry_enabled: false,
};

export default function SettingsPage(): JSX.Element {
  const [payload, setPayload] = useState<{ settings: SettingsPayload }>({ settings: DEFAULT_SETTINGS });
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [runtimeServices, setRuntimeServices] = useState<Record<string, string>>({});
  const [modelNames, setModelNames] = useState<string[]>([]);
  const [activeModelName, setActiveModelName] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [err, setErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";
  const runtimeLabel = runtimeStatus === "offline" || runtimeStatus === "disconnected" ? "Offline" :
    runtimeStatus === "unknown" ? "Unknown" : runtimeStatus;
  const runtimeOk = runtimeStatus === "ok" || runtimeStatus === "running";

  function updateField<K extends keyof SettingsPayload>(field: K, value: SettingsPayload[K]): void {
    setPayload((previous) => ({ settings: { ...previous.settings, [field]: value } }));
  }

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, next, modelsPayload] = await Promise.all([
        getHealth(),
        getReadiness(),
        getSettings(),
        getModels(),
      ]);
      setRuntimeStatus(readiness.status || health.status);
      setRuntimeServices({ ...health.services, ...readiness.services });
      setPayload(next);
      const names = modelsPayload.models.map((model) => model.name);
      setModelNames(Array.from(new Set(names)));
      const activeModel = modelsPayload.models.find((model) => model.active) ??
        modelsPayload.models.find((model) => model.id === modelsPayload.active_model_id);
      setActiveModelName(activeModel?.name ?? "");
      setErr("");
    } catch (error: unknown) {
      setRuntimeStatus("running");
      setRuntimeServices({});
      setErr((error as Error).message ?? "Unable to load runtime settings.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refresh();
  }, []);

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const next = await updateSettings(payload.settings);
      setPayload(next);
      setMessage("Settings updated.");
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell
      activePath="/settings"
      title="Settings"
      runtimeStatus={runtimeStatus}
      runtimeServices={runtimeServices}
      activeModelName={activeModelName}
    >
      <SectionHeader title="Settings" subtitle="Manage your local Calibra preferences." />

      {loading ? <EmptyState>Loading settings...</EmptyState> : null}
      {err ? <EmptyState>{err}</EmptyState> : null}

      <form className="settings-stack" onSubmit={onSubmit}>
        <Card title="Account">
          <div className="row" style={{ justifyContent: "space-between", gap: 18, flexWrap: "wrap" }}>
            <div className="row" style={{ gap: 14 }}>
              <span className="avatar">A</span>
              <div>
                <h3>Local Operator</h3>
                <p className="muted">Runtime-managed profile</p>
              </div>
              <Badge tone="ok">Local Mode</Badge>
            </div>
            <p className="muted" style={{ maxWidth: 360 }}>
              This profile is managed entirely on your local machine and does not require external authentication.
            </p>
          </div>
        </Card>

        <Card title="Appearance">
          <div className="row" style={{ justifyContent: "space-between", gap: 18, flexWrap: "wrap" }}>
            <p className="muted">Theme is handled by your host shell and remains stable for production usage.</p>
          </div>
        </Card>

        <Card title="Local Runtime">
          <div className="grid cols-4">
            <SettingReadout label="Status" value={runtimeLabel} tone={runtimeStatus === "offline" || runtimeStatus === "disconnected" ? "bad" : runtimeOk ? "ok" : "warn"} />
            <SettingReadout label="API" value={`127.0.0.1:${payload.settings.local_api_port || 8765}`} />
            <SettingReadout label="Ollama" value={payload.settings.enable_ollama ? "Connected" : "Disabled"} tone={payload.settings.enable_ollama ? "ok" : "warn"} />
            <SettingReadout
              label="Graph Engine"
              value={runtimeOk ? "Connected" : "Disconnected"}
              tone={runtimeOk ? "ok" : "warn"}
            />
          </div>
          <div className="button-group" style={{ marginTop: 14 }}>
            <Button type="button" tone="neutral" disabled>
              Restart Runtime
            </Button>
            <Button type="button" tone="neutral" disabled>
              Open Logs
            </Button>
          </div>
        </Card>

        <Card title="Models">
          <div className="grid" style={{ gridTemplateColumns: "250px minmax(0, 1fr) 240px auto" }}>
            <label>
              <span className="mini-label">Default model</span>
              <select value={activeModelName} disabled>
                {modelNames.length > 0 ? (
                  modelNames.map((name) => <option key={name}>{name}</option>)
                ) : (
                  <option>No model detected</option>
                )}
              </select>
            </label>
            <label>
              <span className="mini-label">Model cache path</span>
              <Input
                value={payload.settings.model_cache_path || ""}
                onChange={(event) => updateField("model_cache_path", event.target.value || null)}
                placeholder="Model cache path"
                disabled={disconnected}
              />
            </label>
            <div>
              <span className="mini-label">Auto unload inactive models</span>
              <Toggle checked label="Enabled" />
            </div>
            <Button type="button" tone="neutral" disabled>
              Manage Models
            </Button>
          </div>
        </Card>

        <Card title="Memory">
          <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1fr) 210px 210px 180px auto" }}>
            <label>
              <span className="mini-label">Memory vault path</span>
              <Input
                value={payload.settings.vault_path || ""}
                onChange={(event) => updateField("vault_path", event.target.value || null)}
                placeholder="Memory vault path"
                disabled={disconnected}
              />
            </label>
            <div><span className="mini-label">Auto-index new files</span><Toggle checked /></div>
            <div><span className="mini-label">Memory quality checks</span><Toggle checked /></div>
            <div><span className="mini-label">Dream cleanup</span><Toggle checked /></div>
            <Button type="button" tone="neutral" disabled>
              Open Memory Graph
            </Button>
          </div>
        </Card>

        <Card title="Privacy & Safety">
          <div className="grid cols-6">
            <SafetyToggle label="Local-only mode" checked={payload.settings.safe_mode} />
            <SafetyToggle label="Telemetry" checked={payload.settings.telemetry_enabled} offPreferred />
            <SafetyToggle label="Ask before file writes" checked />
            <SafetyToggle label="Training" checked={payload.settings.training_enabled} offPreferred />
            <SafetyToggle label="Raw parameter sandbox" checked={payload.settings.raw_param_enabled} offPreferred />
            <SafetyToggle label="Hugging Face provider" checked={payload.settings.enable_huggingface} />
          </div>
        </Card>

        <Card title="About">
          <div className="row" style={{ justifyContent: "space-between", gap: 18, flexWrap: "wrap" }}>
            <SettingReadout label="Ollama provider" value={payload.settings.enable_ollama ? "Enabled" : "Disabled"} tone={payload.settings.enable_ollama ? "ok" : "warn"} />
            <SettingReadout label="Llama.cpp provider" value={payload.settings.enable_llama_cpp ? "Enabled" : "Disabled"} tone={payload.settings.enable_llama_cpp ? "ok" : "warn"} />
            <SettingReadout label="Safe mode" value={payload.settings.safe_mode ? "On" : "Off"} tone={payload.settings.safe_mode ? "ok" : "warn"} />
            <SettingReadout label="Training" value={payload.settings.training_enabled ? "Enabled" : "Disabled"} tone={payload.settings.training_enabled ? "ok" : "warn"} />
          </div>
        </Card>

        <div className="button-group">
          <Button type="submit" disabled={busy || disconnected}>Save settings</Button>
          {message ? <span className="muted">{message}</span> : null}
        </div>
      </form>
    </AppShell>
  );
}

function SettingReadout({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone?: "ok" | "warn" | "bad";
}): JSX.Element {
  return (
    <div>
      <span className="mini-label">{label}</span>
      {tone ? <Badge tone={tone}>{value}</Badge> : <strong>{value}</strong>}
    </div>
  );
}

function SafetyToggle({
  label,
  checked,
  offPreferred = false,
}: {
  label: string;
  checked: boolean;
  offPreferred?: boolean;
}): JSX.Element {
  const isOn = offPreferred ? false : checked;
  return (
    <div>
      <span className="mini-label">{label}</span>
      <Toggle checked={isOn} label={isOn ? "ON" : "OFF"} />
    </div>
  );
}
