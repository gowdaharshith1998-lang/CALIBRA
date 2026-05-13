import type { AutomationJob, ModelSummary, SkillPayload } from "@/lib/types";

export const quickActions = [] as const;
export const fallbackModels: ModelSummary[] = [];
export const fallbackSkills: SkillPayload[] = [];
export const topSkills = [] as const;
export const recentSkillExecutions = [] as const;
export const modelCatalog = [] as const;
export const providerCards = [] as const;
export const agentCards = [] as const;
export const frameworkStats = [] as const;
export const agentRuns = [] as const;
export const automationTemplates = [] as const;
export const automationRows = [] as const;

export function normalizeAutomationJobs(jobs: AutomationJob[]): AutomationJob[] {
  return jobs;
}
