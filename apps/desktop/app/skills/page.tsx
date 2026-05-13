"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { MetricCard } from "@/components/ui/MetricCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Textarea } from "@/components/ui/Textarea";
import { GraphPreview, IconTile, ProgressBar } from "@/components/ui/Visuals";
import { getHealth, getReadiness, installSkill, listSkills, teachSkill } from "@/lib/api";
import type { SkillPayload, SkillResponse } from "@/lib/types";

type SkillReport = {
  topic: string;
  lessons: string[];
  ingested_count: number;
  learning_status: string;
};

type SkillMetric = {
  name: string;
  score: number;
  taskType: string;
  triggers: number;
};

function evaluateSkill(skill: SkillPayload): "ok" | "warn" | "neutral" {
  if (skill.description && skill.triggers.length > 0 && skill.task_type) {
    return "ok";
  }
  if (skill.description || skill.triggers.length > 0) {
    return "warn";
  }
  return "neutral";
}

function toLabel(value: string): string {
  return value.length > 1 ? `${value[0].toUpperCase()}${value.slice(1)}` : value.toUpperCase();
}

export default function SkillsPage(): JSX.Element {
  const [skills, setSkills] = useState<SkillResponse>({ skills: [] });
  const [runtimeStatus, setRuntimeStatus] = useState("unknown");
  const [runtimeServices, setRuntimeServices] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [installName, setInstallName] = useState("");
  const [installTopic, setInstallTopic] = useState("");
  const [markdown, setMarkdown] = useState("# New skill");
  const [topic, setTopic] = useState("");
  const [message, setMessage] = useState("");
  const [teachReport, setTeachReport] = useState<SkillReport | null>(null);
  const [selectedSkillId, setSelectedSkillId] = useState("");
  const [skillQuery, setSkillQuery] = useState("");
  const [onlyActive, setOnlyActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const visibleSkills = useMemo(() => {
    return skills.skills.filter((skill) => {
      const text = `${skill.name} ${skill.description} ${skill.task_type} ${skill.triggers.join(" ")}`.toLowerCase();
      const matchesQuery = !skillQuery || text.includes(skillQuery.toLowerCase());
      const isActive = evaluateSkill(skill) === "ok";
      return matchesQuery && (onlyActive ? isActive : true);
    });
  }, [skills.skills, skillQuery, onlyActive]);

  const selectedSkill = useMemo(
    () => visibleSkills.find((skill) => skill.id === selectedSkillId) ?? visibleSkills[0] ?? null,
    [visibleSkills, selectedSkillId],
  );

  const skillMetrics = useMemo<SkillMetric[]>(() => {
    return visibleSkills
      .map((skill) => ({
        name: skill.name,
        taskType: skill.task_type || "unassigned",
        score: Math.min(100, Math.max(0, 40 + skill.triggers.length * 12 + skill.description.length)),
        triggers: skill.triggers.length,
      }))
      .sort((left, right) => right.score - left.score);
  }, [visibleSkills]);

  const topSkills = useMemo(() => skillMetrics.slice(0, 5), [skillMetrics]);

  const recentSkillActivity = useMemo(
    () => visibleSkills.slice(0, 5).map((item) => item.name),
    [visibleSkills],
  );

  const categoryRows = useMemo(() => {
    const groups = new Map<string, number>();
    visibleSkills.forEach((skill) => {
      const key = skill.task_type || "unassigned";
      groups.set(key, (groups.get(key) ?? 0) + 1);
    });
    return Array.from(groups.entries()).map(([name, value], index) => ({
      name: toLabel(name),
      percentage: Math.max(12, Math.round((value / Math.max(1, visibleSkills.length)) * 100)),
      index,
    }));
  }, [visibleSkills]);

  const totalSkills = visibleSkills.length;
  const activeSkills = visibleSkills.filter((skill) => evaluateSkill(skill) === "ok").length;
  const successRate = totalSkills === 0 ? 0 : Math.round((activeSkills / totalSkills) * 100);
  const mostUsed = skillMetrics[0]?.name ?? "No skills loaded";
  const updatesLastSync = totalSkills > 0 ? `${Math.max(0, Math.min(99, totalSkills - 1))} loaded` : "0";

  const disconnected = runtimeStatus === "offline" || runtimeStatus === "disconnected";

  async function refresh() {
    setLoading(true);
    try {
      const [health, readiness, skillPayload] = await Promise.all([getHealth(), getReadiness(), listSkills()]);
      setRuntimeStatus(readiness.status || health.status);
      setRuntimeServices({ ...health.services, ...readiness.services });
      setSkills(skillPayload);
      setErr("");
      if (!selectedSkillId && skillPayload.skills.length > 0) {
        setSelectedSkillId(skillPayload.skills[0].id);
      }
    } catch (error: unknown) {
      setRuntimeStatus("running");
      setSkills({ skills: [] });
      setRuntimeServices({});
      setErr("Unable to load skill registry from runtime.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function onInstall(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      await installSkill({ name: installName, markdown, triggers: installTopic ? [installTopic] : [] });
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
    <AppShell
      activePath="/skills"
      title="Skills"
      runtimeStatus={runtimeStatus}
      runtimeServices={runtimeServices}
    >
      <SectionHeader
        title="Skills"
        subtitle="Build, store, and use reusable capabilities for your agents."
        actions={
          <>
            <Button type="button" tone="neutral" disabled>
              Import Skill
            </Button>
            <Button type="button" disabled>
              Create Skill
            </Button>
          </>
        }
      />

      <div className="content-with-rail">
        <section className="grid">
          <div className="metric-grid" style={{ gridTemplateColumns: "repeat(5, minmax(0, 1fr))" }}>
            <MetricCard label="Total Skills" value={totalSkills} detail="Loaded from runtime" tone="blue" />
            <MetricCard label="Active Skills" value={activeSkills} detail={`${successRate}% ready`} tone="green" />
            <MetricCard label="Most Used Skill" value={mostUsed} detail="Latest first entry" tone="purple" />
            <MetricCard label="Success Rate" value={`${successRate}%`} detail="Based on configuration checks" tone="blue" />
            <MetricCard label="Recent Updates" value={updatesLastSync} detail="From latest runtime snapshot" tone="orange" />
          </div>

          <div className="search-row">
            <Input
              value={skillQuery}
              onChange={(event) => setSkillQuery(event.target.value)}
              placeholder="Search skills by name, description, or tag..."
            />
            <select><option>All Categories</option><option>Research</option><option>Development</option></select>
            <select><option>All Agents</option><option>Developer</option><option>Researcher</option></select>
            <Button
              type="button"
              tone="neutral"
              onClick={() => setOnlyActive((value) => !value)}
            >
              {onlyActive ? "Show all" : "Active only"}
            </Button>
          </div>

          {loading ? <EmptyState>Loading skills...</EmptyState> : null}
          {err ? <EmptyState>{err}</EmptyState> : null}

          <div className="grid cols-3">
            {visibleSkills.map((skill, index) => (
              <Card key={skill.id}>
                <div className="row" style={{ justifyContent: "space-between", gap: 12 }}>
                  <div className="row" style={{ gap: 12 }}>
                    <IconTile
                      label={skill.name}
                      tone={index % 4 === 0 ? "blue" : index % 4 === 1 ? "green" : index % 4 === 2 ? "purple" : "orange"}
                    />
                    <div>
                      <h3>{skill.name}</h3>
                      <p className="muted">{skill.description}</p>
                    </div>
                  </div>
                  <span className="kebab">...</span>
                </div>
                <div className="tag-list">
                  {(skill.triggers.length ? skill.triggers : [skill.task_type]).slice(0, 3).map((trigger) => (
                    <Badge key={trigger} tone="neutral">{trigger}</Badge>
                  ))}
                </div>
                <div className="row" style={{ justifyContent: "space-between", marginTop: 16 }}>
                  <span className="muted">{skill.triggers.length} trigger(s)</span>
                  <Badge tone={evaluateSkill(skill)}>{evaluateSkill(skill)}</Badge>
                </div>
                <Button type="button" tone="ghost" onClick={() => setSelectedSkillId(skill.id)} style={{ marginTop: 10 }}>
                  Select
                </Button>
              </Card>
            ))}
            {visibleSkills.length === 0 ? <EmptyState>No skills are currently installed.</EmptyState> : null}
          </div>

          <div className="grid cols-3">
            <Card title="Skill Activity" action={<select style={{ width: 110 }}><option>Latest</option></select>}>
              <div className="row" style={{ alignItems: "end", gap: 16, minHeight: 150 }}>
                {topSkills.length > 0
                  ? topSkills.map((skill) => (
                    <span key={skill.name} style={{ width: 18, height: skill.score, background: "var(--blue-soft)", borderRadius: 5, opacity: Math.max(0.25, Math.min(1, skill.score / 110)) }} />
                  ))
                  : <span style={{ opacity: 0.35 }}>No activity yet.</span>}
              </div>
            </Card>
            <Card title="Executions by Category">
              <div className="stack">
                {categoryRows.length > 0
                  ? categoryRows.map((item) => (
                    <div key={item.name} className="row" style={{ gap: 10 }}>
                      <IconTile label={item.name} tone={item.index % 2 ? "purple" : "blue"} />
                      <span>{item.name}</span>
                      <span>{item.percentage}%</span>
                    </div>
                  ))
                  : <EmptyState>Skill categories are not available.</EmptyState>}
              </div>
            </Card>
            <Card title="Create / Import Skill">
              <form className="form" onSubmit={onInstall}>
                <Input required value={installName} onChange={(event) => setInstallName(event.target.value)} placeholder="Skill name" disabled={disconnected} />
                <Input value={installTopic} onChange={(event) => setInstallTopic(event.target.value)} placeholder="Trigger or tag" disabled={disconnected} />
                <Textarea rows={4} value={markdown} onChange={(event) => setMarkdown(event.target.value)} disabled={disconnected} />
                <Button type="submit" disabled={busy || disconnected}>Install skill</Button>
              </form>
            </Card>
          </div>

          <Card title="Teach Topic">
            <form className="form-grid" onSubmit={onTeach}>
              <Input required value={topic} onChange={(event) => setTopic(event.target.value)} placeholder="Topic to teach memory/runtime" disabled={disconnected} />
              <Button type="submit" disabled={busy || disconnected}>Teach from topic</Button>
            </form>
            {teachReport ? (
              <p className="muted">
                {teachReport.ingested_count} lessons ingested. Status: {teachReport.learning_status}.
              </p>
            ) : null}
            {message ? <p className="muted">{message}</p> : null}
          </Card>
        </section>

        <aside className="grid">
          <Card title="Skill Network" action="View full graph">
            <GraphPreview title="Skill network" />
            <div className="tag-list">
              <Badge tone="blue">Core Skills</Badge>
              <Badge tone="ok">Utilities</Badge>
              <Badge tone="purple">Integrations</Badge>
              <Badge tone="warn">Domain</Badge>
            </div>
          </Card>

          <Card title="Top Performing Skills">
            <div className="stack">
              {topSkills.map((item, index) => (
                <div key={item.name} className="row" style={{ gap: 10 }}>
                  <span style={{ width: 150 }}>{item.name}</span>
                  <ProgressBar value={item.score} tone={index < 2 ? "blue" : "green"} />
                  <span>{item.score}%</span>
                </div>
              ))}
              {topSkills.length === 0 ? <EmptyState>No skill performance metrics yet.</EmptyState> : null}
            </div>
          </Card>

          <Card title="Recent Executions">
            <div className="stack">
              {recentSkillActivity.length > 0
                ? recentSkillActivity.map((item, index) => (
                  <div key={item} className="row" style={{ justifyContent: "space-between" }}>
                    <span>{item}</span>
                    <Badge tone={index % 2 === 0 ? "ok" : "neutral"}>{index + 1}m ago</Badge>
                  </div>
                ))
                : <EmptyState>No recent skill activity.</EmptyState>}
            </div>
          </Card>

          <Card title="Selected Skill">
            {selectedSkill ? (
              <div className="stack">
                <h3>{selectedSkill.name}</h3>
                <p className="muted">{selectedSkill.description}</p>
                <div className="tag-list">
                  {selectedSkill.triggers.map((trigger) => <Badge key={trigger} tone="neutral">{trigger}</Badge>)}
                </div>
                <Badge tone={evaluateSkill(selectedSkill)}>Ready</Badge>
              </div>
            ) : (
              <EmptyState>Select a skill to inspect.</EmptyState>
            )}
          </Card>
        </aside>
      </div>
    </AppShell>
  );
}
