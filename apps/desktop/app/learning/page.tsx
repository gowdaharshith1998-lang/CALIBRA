"use client";

import { FormEvent, useEffect, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import {
  adapterDryRun,
  exportDataset,
  getHealth,
  getLearningEvals,
  getLearningStatus,
  getReadiness,
} from "@/lib/api";
import type { LearningEvalResponse, LearningStatus } from "@/lib/types";

type EvalResult = {
  training_enabled: boolean;
  raw_parameter_disabled: boolean;
  raw_parameter_updates: unknown[];
};

export default function LearningPage(): JSX.Element {
  const [learningStatus, setLearningStatus] = useState<LearningStatus | null>(null);
  const [evalResult, setEvalResult] = useState<LearningEvalResponse | EvalResult | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [adapterName, setAdapterName] = useState("smollm2-qa");
  const [targetModel, setTargetModel] = useState("");
  const [datasetPath, setDatasetPath] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [allowRawUpdate, setAllowRawUpdate] = useState(false);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";
  const rawUpdateAvailable = Boolean(learningStatus?.training_enabled && !learningStatus?.raw_parameter_disabled);

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, statusPayload, evalPayload] = await Promise.all([
        getHealth(),
        getReadiness(),
        getLearningStatus(),
        getLearningEvals(),
      ]);
      setRuntimeStatus(readiness.status || health.status);
      setLearningStatus(statusPayload);
      setEvalResult(evalPayload);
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

  async function onExport(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const payload = await exportDataset();
      setMessage(`Dataset export: ${payload.message}`);
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onAdapterDryRun(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const payload = await adapterDryRun({
        adapter_name: adapterName || "default",
        allow_raw_parameter_update: allowRawUpdate,
        base_model_id: targetModel || "smollm2",
        dataset_path: datasetPath || undefined,
        output_dir: outputDir || undefined,
      });
      setMessage(`${payload.accepted ? "Accepted" : "Rejected"}: ${payload.message}`);
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell activePath="/learning" title="Learning" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Learning & Training Lab"
        subtitle="Inspect safe learning workflows. Raw parameter adaptation is disabled by default."
      />

      {loading ? <EmptyState>Loading learning status...</EmptyState> : null}
      {disconnected ? <EmptyState>Backend disconnected.</EmptyState> : null}

      <Card title="Training Safety">
        <div className="stack">
          <div className="row" style={{ gap: "0.5rem", flexWrap: "wrap" }}>
            <Badge tone={learningStatus?.training_enabled ? "warn" : "ok"}>
              {`training=${String(Boolean(learningStatus?.training_enabled))}`}
            </Badge>
            <Badge tone={learningStatus?.raw_parameter_disabled ? "ok" : "warn"}>
              raw_parameter_updates={String(Boolean(!learningStatus?.raw_parameter_disabled))}
            </Badge>
            <Badge tone={learningStatus?.safe_mode_enabled ? "ok" : "warn"}>
              safe_mode={String(Boolean(learningStatus?.safe_mode_enabled))}
            </Badge>
          </div>
          <div className="muted">
            Adapter dry-runs are blocked unless training and raw adaptation are both explicitly enabled.
          </div>
          <div className="muted">
            Raw adaptation gate state: {rawUpdateAvailable ? "open" : "closed"}
          </div>
        </div>
      </Card>

      <div className="section-grid two-col">
        <Card title="Learning State">
          {!learningStatus ? (
            <EmptyState>No learning state available.</EmptyState>
          ) : (
            <>
              <div>Training: {learningStatus.training_enabled ? "enabled" : "disabled"}</div>
              <div>Raw parameter sandbox: {learningStatus.raw_parameter_disabled ? "disabled" : "enabled"}</div>
              <div>Safe mode: {learningStatus.safe_mode_enabled ? "active" : "inactive"}</div>
              <div>Queued jobs: {learningStatus.total_queued_jobs}</div>
              <div>Trusted examples: {learningStatus.trusted_examples}</div>
              <div>Latest eval: {learningStatus.latest_eval || "not run"}</div>
              <div className="muted" style={{ marginTop: "0.4rem" }}>
                Training disabled lockout: {learningStatus.training_enabled ? "off" : "on"}
              </div>
            </>
          )}
        </Card>

        <Card title="Eval Gate">
          {!evalResult ? (
            <EmptyState>Loading eval report...</EmptyState>
          ) : (
            <>
              <div>Training enabled: {evalResult.training_enabled ? "true" : "false"}</div>
              <div>Raw updates disabled: {evalResult.raw_parameter_disabled ? "true" : "false"}</div>
              <div>Raw update updates: {evalResult.raw_parameter_updates.length}</div>
              <div className="stack">
                <Badge tone={evalResult.training_enabled ? "warn" : "ok"}>
                  {evalResult.training_enabled ? "Training lock on" : "Safe profile"}
                </Badge>
                {Array.isArray(evalResult.raw_parameter_updates) && evalResult.raw_parameter_updates.length > 0 ? (
                  <div className="pre">{JSON.stringify(evalResult.raw_parameter_updates, null, 2)}</div>
                ) : null}
              </div>
            </>
          )}
        </Card>
      </div>

      <div className="section-grid two-col">
        <Card title="Dataset Export (Dry Run)">
          <form className="form" onSubmit={onExport}>
            <div className="muted">
              Dry-run export validates dataset generation settings and returns a deterministic preview hash.
            </div>
            <Button type="submit" disabled={busy || disconnected}>
              Export trusted dataset (dry-run)
            </Button>
            <div className="muted">Defaults to ~/.calibra/datasets.</div>
          </form>
        </Card>

        <Card title="Adapter Dry-Run (Safety Gate)">
          <form className="form" onSubmit={onAdapterDryRun}>
            <Input
              required
              value={adapterName}
              onChange={(event) => setAdapterName(event.target.value)}
              placeholder="adapter name"
              disabled={disconnected}
            />
            <Input
              value={targetModel}
              onChange={(event) => setTargetModel(event.target.value)}
              placeholder="base model id (optional)"
              disabled={disconnected}
            />
            <Input
              value={datasetPath}
              onChange={(event) => setDatasetPath(event.target.value)}
              placeholder="dataset path (optional)"
              disabled={disconnected}
            />
            <Input
              value={outputDir}
              onChange={(event) => setOutputDir(event.target.value)}
              placeholder="output dir (optional)"
              disabled={disconnected}
            />
            <label className="row" style={{ gap: "0.4rem", alignItems: "center" }}>
              <input
                checked={allowRawUpdate}
                type="checkbox"
                onChange={(event) => setAllowRawUpdate(event.target.checked)}
                disabled={disconnected}
              />
              allow raw parameter adaptation
            </label>
            <Button type="submit" disabled={busy || disconnected}>
              Run adapter dry-run
            </Button>
          </form>
          <div className="muted">
            Raw parameter checks are rejected unless both training and allowance are enabled.
          </div>
        </Card>
      </div>

      <Card title="Safety Controls">
        <div className="stack">
          <div>
            <strong>Danger zone:</strong>{" "}
            <Badge tone={learningStatus?.training_enabled ? "warn" : "ok"}>
              {learningStatus?.training_enabled ? "Training enabled" : "Training disabled"}
            </Badge>
          </div>
          <div>
            <strong>Raw update path:</strong>{" "}
            <Badge tone={learningStatus?.raw_parameter_disabled ? "ok" : "warn"}>
              {learningStatus?.raw_parameter_disabled ? "blocked" : "enabled"}
            </Badge>
          </div>
        </div>
        <div className="muted" style={{ marginTop: "0.5rem" }}>
          Keep training disabled and raw-parameter adaptation off unless explicitly approved.
        </div>
      </Card>

      {message ? <div className="muted">{message}</div> : null}
      {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}
    </AppShell>
  );
}
