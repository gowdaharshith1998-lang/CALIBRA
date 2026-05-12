"use client";

import { FormEvent, useEffect, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Textarea } from "@/components/ui/Textarea";
import { getAutomationJobs, getHealth, getReadiness, runAutomation } from "@/lib/api";
import type { AutomationJobsResponse } from "@/lib/types";

type AutomationResult = {
  status: string;
  unsafe_actions_blocked: string[];
  actions_taken: string[];
  weights_mutated: boolean;
  goal: string;
};

export default function AutomationPage(): JSX.Element {
  const [jobs, setJobs] = useState<AutomationJobsResponse>({ jobs: [] });
  const [goal, setGoal] = useState("");
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState("");
  const [lastRun, setLastRun] = useState<AutomationResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, jobPayload] = await Promise.all([getHealth(), getReadiness(), getAutomationJobs()]);
      setRuntimeStatus(readiness.status || health.status);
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

  async function onRun(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    setLastRun(null);
    try {
      const payload = await runAutomation(goal);
      setLastRun({
        status: payload.status,
        unsafe_actions_blocked: payload.unsafe_actions_blocked || [],
        actions_taken: payload.actions_taken || [],
        weights_mutated: payload.weights_mutated,
        goal,
      });
      setMessage(`Automation executed: ${payload.status}.`);
      setGoal("");
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell activePath="/automation" title="Automation" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Automation"
        subtitle="Run an approval-gated action plan. Unsafe actions remain blocked by policy."
      />

      {loading ? <EmptyState>Loading automation state...</EmptyState> : null}
      {disconnected ? <EmptyState>Backend disconnected.</EmptyState> : null}

      <Card title="Run Automation Goal">
        <form className="form" onSubmit={onRun}>
          <Textarea
            required
            rows={4}
            value={goal}
            onChange={(event) => setGoal(event.target.value)}
            placeholder="Define goal and expected scope."
            disabled={disconnected}
          />
          <Button type="submit" disabled={busy || disconnected}>
            {busy ? "Running..." : "Run goal"}
          </Button>
        </form>
        {message ? <div className="muted">{message}</div> : null}
      </Card>

      {lastRun ? (
        <Card title="Last Run">
          <div>Goal: {lastRun.goal || "(none)"}</div>
          <div>Result: {lastRun.status}</div>
          <div>Weights mutated: {lastRun.weights_mutated ? "yes" : "no"}</div>
          <div className="stack" style={{ marginTop: "0.5rem" }}>
            <div className="muted">Actions taken</div>
            {lastRun.actions_taken.length === 0 ? <div className="muted">none</div> : null}
            <ul>
              {lastRun.actions_taken.map((action) => (
                <li key={action}>{action}</li>
              ))}
            </ul>
            <div className="muted">Unsafe actions blocked</div>
            {lastRun.unsafe_actions_blocked.length === 0 ? <div className="muted">none</div> : null}
            <ul>
              {lastRun.unsafe_actions_blocked.map((action) => (
                <li key={action}>{action}</li>
              ))}
            </ul>
          </div>
        </Card>
      ) : null}

      <Card title="Job History">
        {jobs.jobs.length === 0 ? (
          <EmptyState>No automation jobs yet.</EmptyState>
        ) : (
          jobs.jobs
            .slice()
            .reverse()
            .map((job) => (
              <Card key={job.job_id} title={job.goal}>
                <div className="row" style={{ gap: "0.4rem", flexWrap: "wrap", alignItems: "center" }}>
                  <span>ID: {job.job_id}</span>
                  <Badge tone={job.status === "done" ? "ok" : "warn"}>{job.status}</Badge>
                  <span>Weights mutated: {job.weights_mutated ? "yes" : "no"}</span>
                </div>
                <div className="stack" style={{ marginTop: "0.5rem" }}>
                  <div className="muted">Actions taken</div>
                  {job.actions_taken.length === 0 ? <div className="muted">none</div> : null}
                  <ul>
                    {job.actions_taken.map((action) => (
                      <li key={action}>{action}</li>
                    ))}
                  </ul>
                  <div className="muted">Unsafe actions blocked</div>
                  {job.unsafe_actions_blocked.length === 0 ? <div className="muted">none</div> : null}
                  <ul>
                    {job.unsafe_actions_blocked.map((action) => (
                      <li key={action}>{action}</li>
                    ))}
                  </ul>
                </div>
              </Card>
            ))
        )}
      </Card>

      {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}
    </AppShell>
  );
}
