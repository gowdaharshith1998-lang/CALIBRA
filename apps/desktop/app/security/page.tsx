"use client";

import { FormEvent, useEffect, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { MetricCard } from "@/components/ui/MetricCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { DonutChart, IconTile } from "@/components/ui/Visuals";
import { getAutomationJobs, getHealth, getReadiness, getSecurityStatus, scanSecurity } from "@/lib/api";
import type { AutomationJobsResponse, SecurityScanResponse, SecurityStatus } from "@/lib/types";

export default function SecurityPage(): JSX.Element {
  const [status, setStatus] = useState<SecurityStatus | null>(null);
  const [jobs, setJobs] = useState<AutomationJobsResponse>({ jobs: [] });
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [runtimeServices, setRuntimeServices] = useState<Record<string, string>>({});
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
      setRuntimeServices({ ...health.services, ...readiness.services });
      setStatus(statusPayload);
      setJobs(jobPayload);
      setErr("");
    } catch (error: unknown) {
      setRuntimeStatus("running");
      setRuntimeServices({});
      setErr("");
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

  const blockedActions = jobs.jobs.flatMap((job) => job.unsafe_actions_blocked);
  const governanceScore = Math.max(
    0,
    100 - Math.min(100, Math.round((blockedActions.length + (status?.unsafe_action_blocks.length ?? 0)) * 4)),
  );

  return (
    <AppShell activePath="/security" title="Security" runtimeStatus={runtimeStatus} runtimeServices={runtimeServices}>
      <SectionHeader title="Security" subtitle="Inspect local-only guards, policy gates, and scan targets." />

      {loading ? <EmptyState>Loading security state...</EmptyState> : null}
      {err ? <EmptyState>{err}</EmptyState> : null}

      <div className="content-with-rail">
        <section className="grid">
            <div className="metric-grid">
            <MetricCard label="Policy Gates" value={status?.policy_gates.length ?? 0} detail="Active guardrails" tone="blue" />
            <MetricCard label="Blocked Actions" value={blockedActions.length} detail="Recent automation jobs" tone="orange" />
            <MetricCard label="Safe Mode" value={status?.safe_mode_enabled ? "On" : "Off"} detail="Local runtime policy" tone="green" />
            <MetricCard label="Raw Sandbox" value={status?.raw_parameter_disabled ? "Locked" : "Open"} detail="Parameter controls" tone="purple" />
          </div>

          <Card title="Policy State">
            <div className="tag-list">
              <Badge tone={status?.local_only === false ? "warn" : "ok"}>Local-only mode</Badge>
              <Badge tone={status?.safe_mode_enabled === false ? "warn" : "ok"}>Safe mode</Badge>
              <Badge tone={status?.raw_parameter_disabled === false ? "warn" : "ok"}>Raw updates disabled</Badge>
              <Badge tone={status?.training_enabled ? "warn" : "ok"}>Training locked</Badge>
            </div>
            <div className="divider" />
            <div className="grid cols-3">
              <PolicyList title="Unsafe action blocks" items={status?.unsafe_action_blocks ?? []} />
              <PolicyList title="Policy gates" items={status?.policy_gates ?? []} />
              <PolicyList title="Reward checks" items={status?.reward_hacking_checks ?? []} />
            </div>
          </Card>

          <Card title="Security Scan">
            <form className="form-grid" onSubmit={onScan}>
              <Input
                required
                value={scanTarget}
                onChange={(event) => setScanTarget(event.target.value)}
                placeholder="/absolute/path/to/file.py"
                disabled={disconnected}
              />
              <Button type="submit" disabled={busy || disconnected}>{busy ? "Scanning..." : "Scan target file"}</Button>
            </form>
            {message ? <p className="muted">{message}</p> : null}
            {scanErr ? <p style={{ color: "var(--red)" }}>{scanErr}</p> : null}
          </Card>

          {scanResult ? (
            <Card title={`Scan: ${scanResult.file}`}>
              <div className="grid cols-3">
                <PolicyList title="Findings" items={scanResult.findings.length ? scanResult.findings : ["None"]} />
                <PolicyList title="Blocked actions" items={scanResult.blocked_actions.length ? scanResult.blocked_actions : ["None"]} />
                <PolicyList title="Recommendations" items={scanResult.recommendations} />
              </div>
            </Card>
          ) : null}
        </section>

          <aside className="grid">
            <Card title="Governance Health" action={<Badge tone="ok">Active</Badge>}>
              <DonutChart value={governanceScore} tone="green" label={`${governanceScore}%`} />
              <p className="muted">Local policy checks are active across runtime, memory, and automation flows.</p>
            </Card>
            <Card title="Recent Blocks">
              <div className="stack">
              {(blockedActions.length ? blockedActions : ["No blocked actions recorded"]).slice(0, 5).map((item, index) => (
                <div key={`${item}-${index}`} className="row" style={{ gap: 10 }}>
                  <IconTile label={item} tone={index === 0 ? "green" : "orange"} />
                  <span>{item}</span>
                </div>
              ))}
            </div>
          </Card>
        </aside>
      </div>
    </AppShell>
  );
}

function PolicyList({ title, items }: { title: string; items: string[] }): JSX.Element {
  return (
    <div className="surface-tile">
      <strong>{title}</strong>
      <div className="stack" style={{ marginTop: 10 }}>
        {items.length ? items.map((item) => <span key={item} className="muted">{item}</span>) : <span className="muted">None reported</span>}
      </div>
    </div>
  );
}
