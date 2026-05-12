"use client";

import { FormEvent, useEffect, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { getAutomationJobs, getHealth, getReadiness, getSecurityStatus, scanSecurity } from "@/lib/api";
import type { AutomationJobsResponse, SecurityScanResponse, SecurityStatus } from "@/lib/types";

export default function SecurityPage(): JSX.Element {
  const [status, setStatus] = useState<SecurityStatus | null>(null);
  const [jobs, setJobs] = useState<AutomationJobsResponse>({ jobs: [] });
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [scanTarget, setScanTarget] = useState("");
  const [scanResult, setScanResult] = useState<SecurityScanResponse | null>(null);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [scanErr, setScanErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, statusPayload, jobPayload] = await Promise.all([
        getHealth(),
        getReadiness(),
        getSecurityStatus(),
        getAutomationJobs(),
      ]);
      setRuntimeStatus(readiness.status || health.status);
      setStatus(statusPayload);
      setJobs(jobPayload);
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

  async function onScan(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    setScanErr("");
    setScanResult(null);
    try {
      const payload = await scanSecurity(scanTarget);
      setScanResult(payload);
      setMessage("Scan complete.");
    } catch (error: unknown) {
      setScanErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell activePath="/security" title="Security" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Security & Governance"
        subtitle="Inspect local-only guards, policy gates, and scan for unsafe code patterns."
      />

      {loading ? <EmptyState>Loading security state...</EmptyState> : null}
      {disconnected ? <EmptyState>Backend disconnected.</EmptyState> : null}

      <Card title="Policy State">
        {!status ? (
          <EmptyState>Loading policy state...</EmptyState>
        ) : (
          <>
            <div className="row" style={{ gap: "0.5rem", flexWrap: "wrap" }}>
              <Badge tone={status.local_only ? "ok" : "warn"}>local_only={String(status.local_only)}</Badge>
              <Badge tone={status.safe_mode_enabled ? "ok" : "warn"}>safe_mode={String(status.safe_mode_enabled)}</Badge>
              <Badge tone={status.raw_parameter_disabled ? "ok" : "warn"}>raw_updates_disabled={String(status.raw_parameter_disabled)}</Badge>
              <Badge tone={status.training_enabled ? "warn" : "ok"}>training={String(status.training_enabled)}</Badge>
            </div>
            <div className="stack" style={{ marginTop: "0.5rem" }}>
              <div>Unsafe action blocks:</div>
              <div>{status.unsafe_action_blocks.join(", ") || "none"}</div>
            </div>
            <div className="stack">
              <div>Policy gates:</div>
              <div>{status.policy_gates.join(", ") || "none"}</div>
            </div>
            <div className="stack">
              <div>Policy checks:</div>
              <div>{status.policy_checks.join(", ") || "none"}</div>
            </div>
          </>
        )}
      </Card>

      <Card title="Governance Signals">
        <div className="stack">
          <div className="muted">Reward-hacking checks from runtime policy:
            {loading ? " loading..." : ""}
          </div>
          <div>{status ? status.reward_hacking_checks.join(", ") : "Loading"}</div>
        </div>
        <div className="stack" style={{ marginTop: "0.6rem" }}>
          <div>Recent blocked actions from jobs:</div>
          {jobs.jobs.flatMap((job) => job.unsafe_actions_blocked).length === 0 ? (
            <div className="muted">No blocked actions recorded yet.</div>
          ) : (
            <ul>
              {jobs.jobs.flatMap((job) =>
                job.unsafe_actions_blocked.map((action) => (
                  <li key={`${job.job_id}-${action}`}>{`${job.goal}: ${action}`}</li>
                )),
              )}
            </ul>
          )}
        </div>
      </Card>

      <Card title="Security Scan">
        <form className="form" onSubmit={onScan}>
          <Input
            required
            value={scanTarget}
            onChange={(event) => setScanTarget(event.target.value)}
            placeholder="/absolute/path/to/file.py"
            disabled={disconnected}
          />
          <Button type="submit" disabled={busy || disconnected}>
            Scan target file
          </Button>
        </form>
      </Card>

      {busy ? <EmptyState>Running scan...</EmptyState> : null}
      {message ? <div className="muted">{message}</div> : null}
      {scanErr ? <div style={{ color: "var(--danger)" }}>{scanErr}</div> : null}
      {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}

      {scanResult ? (
        <Card title={`Scan: ${scanResult.file}`}>
          <div className="stack">
            <div>Generated: {scanResult.generated_at_utc}</div>
            <div className="stack">
              <div>Findings:</div>
              {scanResult.findings.length === 0 ? <div className="muted">None</div> : null}
              <ul>
                {scanResult.findings.map((finding) => (
                  <li key={finding}>{finding}</li>
                ))}
              </ul>
            </div>
            <div className="stack">
              <div>Blocked actions:</div>
              {scanResult.blocked_actions.length === 0 ? <div className="muted">None</div> : null}
              <ul>
                {scanResult.blocked_actions.map((action) => (
                  <li key={action}>{action}</li>
                ))}
              </ul>
            </div>
            <div className="stack">
              <div>Recommendations:</div>
              <div className="pre">{scanResult.recommendations.join("\n")}</div>
            </div>
          </div>
        </Card>
      ) : null}
    </AppShell>
  );
}
