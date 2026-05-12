"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Textarea } from "@/components/ui/Textarea";
import { getHealth, getReadiness, installSkill, listSkills, teachSkill } from "@/lib/api";
import type { SkillPayload, SkillResponse } from "@/lib/types";

type SkillReport = {
  topic: string;
  lessons: string[];
  ingested_count: number;
  learning_status: string;
};

function evaluateSkill(skill: SkillPayload): string {
  const hasDescription = skill.description.trim().length >= 8;
  const hasTriggers = skill.triggers.length > 0;
  const hasTaskType = Boolean(skill.task_type);
  if (hasDescription && hasTriggers && hasTaskType) {
    return "stable";
  }
  if (hasDescription || hasTriggers) {
    return "needs-review";
  }
  return "draft";
}

export default function SkillsPage(): JSX.Element {
  const [skills, setSkills] = useState<SkillResponse>({ skills: [] });
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [loading, setLoading] = useState(true);
  const [installName, setInstallName] = useState("");
  const [installTopic, setInstallTopic] = useState("");
  const [markdown, setMarkdown] = useState("# New skill");
  const [topic, setTopic] = useState("");
  const [message, setMessage] = useState("");
  const [teachReport, setTeachReport] = useState<SkillReport | null>(null);
  const [selectedSkillId, setSelectedSkillId] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";
  const selectedSkill = useMemo(
    () => skills.skills.find((skill) => skill.id === selectedSkillId) ?? null,
    [skills.skills, selectedSkillId],
  );

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, skillPayload] = await Promise.all([getHealth(), getReadiness(), listSkills()]);
      setRuntimeStatus(readiness.status || health.status);
      setSkills(skillPayload);
      setErr("");
      if (!selectedSkillId && skillPayload.skills.length > 0) {
        setSelectedSkillId(skillPayload.skills[0].id);
      }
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

  async function onInstall(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      await installSkill({
        name: installName,
        markdown,
        triggers: installTopic ? [installTopic] : [],
      });
      setMessage("Skill install requested.");
      setInstallName("");
      setMarkdown("# New skill");
      setInstallTopic("");
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function onTeach(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const payload = await teachSkill(topic);
      setTeachReport(payload);
      setMessage(`Teach job completed for ${payload.topic}.`);
      setTopic("");
      await refresh();
    } catch (error: unknown) {
      setErr((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell activePath="/skills" title="Skills" runtimeStatus={runtimeStatus}>
      <SectionHeader
        title="Skill Runtime"
        subtitle="Manage local skills that guide reasoning and workflow execution."
      />

      {loading ? <EmptyState>Loading skills...</EmptyState> : null}
      {disconnected ? <EmptyState>Backend disconnected.</EmptyState> : null}

      <Card title="Installed Skills">
        {skills.skills.length === 0 ? (
          <EmptyState>No skills installed yet.</EmptyState>
        ) : (
          skills.skills.map((skill: SkillPayload) => (
            <Card key={skill.id} title={skill.name}>
              <div className="muted">{skill.description}</div>
              <div>ID: {skill.id}</div>
              <div>Task Type: {skill.task_type}</div>
              <div className="muted">Refinement: {evaluateSkill(skill)}</div>
              <div className="row" style={{ gap: "0.4rem", flexWrap: "wrap", marginTop: "0.35rem" }}>
                {skill.triggers.map((trigger) => (
                  <span className="muted" key={trigger}>
                    {trigger}
                  </span>
                ))}
              </div>
              <div style={{ marginTop: "0.5rem" }}>
                <Button tone="neutral" onClick={() => setSelectedSkillId(skill.id)} type="button">
                  Select for usage report
                </Button>
              </div>
            </Card>
          ))
        )}
      </Card>

      <div className="section-grid two-col">
        <Card title="Add Skill">
          <form className="form" onSubmit={onInstall}>
            <Input
              required
              value={installName}
              onChange={(event) => setInstallName(event.target.value)}
              placeholder="Skill name"
              disabled={disconnected}
            />
            <Input
              value={installTopic}
              onChange={(event) => setInstallTopic(event.target.value)}
              placeholder="Trigger (optional)"
              disabled={disconnected}
            />
            <Textarea
              rows={6}
              value={markdown}
              onChange={(event) => setMarkdown(event.target.value)}
              placeholder="# markdown payload"
              disabled={disconnected}
            />
            <Button type="submit" disabled={busy || disconnected}>
              Install skill
            </Button>
          </form>
        </Card>

        <Card title="Teach Topic">
          <form className="form" onSubmit={onTeach}>
            <Input
              required
              value={topic}
              onChange={(event) => setTopic(event.target.value)}
              placeholder="Topic to teach memory/runtime"
              disabled={disconnected}
            />
            <Button type="submit" disabled={busy || disconnected}>
              Teach from topic
            </Button>
          </form>
          {teachReport ? (
            <div className="stack" style={{ marginTop: "0.5rem" }}>
              <div>Topic: {teachReport.topic}</div>
              <div>Learning status: {teachReport.learning_status}</div>
              <div>Ingested: {teachReport.ingested_count}</div>
              <ul>
                {teachReport.lessons.map((lesson) => (
                  <li key={lesson}>{lesson}</li>
                ))}
              </ul>
            </div>
          ) : null}
        </Card>
      </div>

      <Card title="Selected Skill Usage Report">
        {!selectedSkill ? (
          <EmptyState>Select a skill from the left to view usage summary.</EmptyState>
        ) : (
          <div className="stack">
            <div>Skill: {selectedSkill.name}</div>
            <div>Triggers configured: {selectedSkill.triggers.length}</div>
            <div>Refinement status: {evaluateSkill(selectedSkill)}</div>
            <div>Task type: {selectedSkill.task_type}</div>
            <div className="muted">
              Usage summary uses installed skill metadata and local availability from the runtime registry.
            </div>
          </div>
        )}
      </Card>

      {message ? <div className="muted">{message}</div> : null}
      {err ? <div style={{ color: "var(--danger)" }}>{err}</div> : null}
    </AppShell>
  );
}
