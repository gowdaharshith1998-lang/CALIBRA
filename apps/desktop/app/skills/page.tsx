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
import { GraphPreview, IconTile } from "@/components/ui/Visuals";
import { installSkill, listSkills, teachSkill } from "@/lib/api";
import { useRuntimeStatus } from "@/components/runtime/RuntimeStatusContext";
import type { SkillPayload, SkillResponse } from "@/lib/types";

type SkillReport = {
  topic: string;
  lessons: string[];
  ingested_count: number;
  learning_status: string;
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

export default function SkillsPage(): JSX.Element {
  const [skills, setSkills] = useState<SkillResponse>({ skills: [] });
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

  const totalSkills = visibleSkills.length;
  const activeSkills = visibleSkills.filter((skill) => evaluateSkill(skill) === "ok").length;

  const runtime = useRuntimeStatus();
  const disconnected = runtime.disconnected;

  async function refresh() {
    setLoading(true);
    try {
      const skillPayload = await listSkills();
      setSkills(skillPayload);
      setErr("");
      if (!selectedSkillId && skillPayload.skills.length > 0) {
        setSelectedSkillId(skillPayload.skills[0].id);
      }
    } catch (error: unknown) {
      setSkills({ skills: [] });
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
          <div className="metric-grid" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}>
            <MetricCard label="Total Skills" value={totalSkills} detail="Loaded from runtime" tone="blue" />
            <MetricCard
              label="Active Skills"
              value={activeSkills}
              detail="Skill has description, task_type, and at least one trigger"
              tone="green"
            />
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

          <Card title="Create / Import Skill">
            <form className="form" onSubmit={onInstall}>
              <Input required value={installName} onChange={(event) => setInstallName(event.target.value)} placeholder="Skill name" disabled={disconnected} />
              <Input value={installTopic} onChange={(event) => setInstallTopic(event.target.value)} placeholder="Trigger or tag" disabled={disconnected} />
              <Textarea rows={4} value={markdown} onChange={(event) => setMarkdown(event.target.value)} disabled={disconnected} />
              <Button type="submit" disabled={busy || disconnected}>Install skill</Button>
            </form>
          </Card>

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
