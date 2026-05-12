"use client";

import { FormEvent, useEffect, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { getHealth, getReadiness, getSettings, updateSettings } from "@/lib/api";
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
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [err, setErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";

  function updateField<K extends keyof SettingsPayload>(field: K, value: SettingsPayload[K]): void {
    setPayload((previous) => ({
      settings: {
        ...previous.settings,
        [field]: value,
      },
    }));
  }

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, next] = await Promise.all([getHealth(), getReadiness(), getSettings()]);
      setRuntimeStatus(readiness.status || health.status);
      setPayload(next);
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
    <AppShell activePath="/settings" title="Settings" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Settings"
        subtitle="Runtime, providers, and local governance settings."
      />

      {loading ? <EmptyState>Loading settings...</EmptyState> : null}
      {disconnected ? <EmptyState>Backend disconnected.</EmptyState> : null}

      <form onSubmit={onSubmit}>
        <div className="section-grid two-col">
          <Card title="Runtime">
            <div className="form">
              <label>Local API port</label>
              <Input
                type="number"
                value={String(payload.settings.local_api_port || 8765)}
                onChange={(event) => updateField("local_api_port", Number(event.target.value || "8765"))}
                min={1}
                max={65535}
                disabled={disconnected}
              />
              <div className="muted">
                Local API is expected to be bound to <code>127.0.0.1</code>. Reconfigure in runtime launcher when required.
              </div>
            </div>
          </Card>

          <Card title="Models">
            <div className="form">
              <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={payload.settings.enable_huggingface}
                  onChange={(event) => updateField("enable_huggingface", event.target.checked)}
                  disabled={disconnected}
                />
                Enable Hugging Face provider
              </label>
              <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={payload.settings.enable_ollama}
                  onChange={(event) => updateField("enable_ollama", event.target.checked)}
                  disabled={disconnected}
                />
                Enable Ollama provider
              </label>
              <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={payload.settings.enable_llama_cpp}
                  onChange={(event) => updateField("enable_llama_cpp", event.target.checked)}
                  disabled={disconnected}
                />
                Enable GGUF / llama.cpp provider
              </label>
            </div>
          </Card>

          <Card title="Memory Vault">
            <div className="form">
              <label>Vault path</label>
              <Input
                value={payload.settings.vault_path || ""}
                onChange={(event) => updateField("vault_path", event.target.value || null)}
                placeholder="~/.calibra/vault"
                disabled={disconnected}
              />
              <div className="muted">
                Vault contains local graph store and memories. No remote sync is configured.
              </div>
            </div>
          </Card>

          <Card title="API Server">
            <div className="form">
              <label>Model cache path</label>
              <Input
                value={payload.settings.model_cache_path || ""}
                onChange={(event) => updateField("model_cache_path", event.target.value || null)}
                placeholder="~/.calibra/model_hub"
                disabled={disconnected}
              />
              <div className="muted">
                Endpoint: <code>http://127.0.0.1:{payload.settings.local_api_port || 8765}</code>
              </div>
              <div className="muted">Local API is used for all runtime actions.</div>
            </div>
          </Card>

          <Card title="Privacy">
            <div className="form">
              <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={payload.settings.telemetry_enabled}
                  onChange={(event) => updateField("telemetry_enabled", event.target.checked)}
                  disabled={disconnected}
                />
                Enable anonymous telemetry
              </label>
              <div className="muted">Telemetry is off by default and local mode stays primary.</div>
            </div>
          </Card>

          <Card title="Skills">
            <div className="form">
              <div className="muted">Installed skills are managed on the Skills page.</div>
              <div className="muted">Current toggles do not apply skill-level runtime overrides.</div>
            </div>
          </Card>

          <Card title="Training Safety">
            <div className="form">
              <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={payload.settings.safe_mode}
                  onChange={(event) => updateField("safe_mode", event.target.checked)}
                  disabled={disconnected}
                />
                Safe mode
              </label>
              <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={payload.settings.training_enabled}
                  onChange={(event) => updateField("training_enabled", event.target.checked)}
                  disabled={disconnected}
                />
                Enable training
              </label>
              <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={payload.settings.raw_param_enabled}
                  onChange={(event) => updateField("raw_param_enabled", event.target.checked)}
                  disabled={disconnected}
                />
                Enable raw parameter adaptation
              </label>
              <div className="muted">
                Raw parameter adaptation is disabled by default and should stay disabled unless explicitly approved.
              </div>
            </div>
          </Card>

          <Card title="Advanced">
            <div className="form">
              <div className="muted">No additional backend flags exposed here.</div>
              <div className="muted">Runtime defaults prioritize local-only behavior.</div>
            </div>
          </Card>
        </div>

        <div style={{ marginTop: "0.8rem" }}>
          <Button type="submit" disabled={busy || disconnected}>
            Save settings
          </Button>
        </div>
      </form>

      {busy ? <EmptyState>Saving settings...</EmptyState> : null}
      {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}
      {message ? <div className="muted">{message}</div> : null}
      {!loading && !disconnected && !err && !message ? <EmptyState>Changes are persisted for this runtime session.</EmptyState> : null}
    </AppShell>
  );
}
