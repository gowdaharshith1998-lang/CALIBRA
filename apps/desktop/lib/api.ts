import type {
  AutomationJobsResponse,
  ChatPayload,
  ChatResponse,
  HealthStatus,
  LearningEvalResponse,
  LearningStatus,
  MemorySummary,
  MemoryDetail,
  MemoryIngestResponse,
  ModelSummary,
  ModelsPayload,
  SecurityScanResponse,
  SecurityStatus,
  SettingsPayload,
  SettingsResponse,
  AgentDetectResponse,
  SkillMetricsResponse,
  SkillPayload,
  SkillResponse,
} from "@/lib/types";

const API_BASE_URL = process.env.NEXT_PUBLIC_CALIBRA_API_URL || "";

function toArray<T>(value: T | T[]): T[] {
  if (Array.isArray(value)) {
    return value;
  }
  if (value == null) {
    return [];
  }
  return [value];
}

async function requestJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init.headers || {}),
    },
    ...init,
  });

  if (!response.ok) {
    let message = `API call failed: ${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      if (payload?.detail) {
        message = `${message}: ${payload.detail}`;
      }
    } catch {
      // Keep generic message.
    }
    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

export function getHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>("/health");
}

export function getReadiness(): Promise<HealthStatus> {
  return requestJson<HealthStatus>("/readiness");
}

export async function getModels(): Promise<ModelsPayload> {
  const response = await requestJson<ModelsPayload>("/models");
  const items = toArray(response.models).map((item) => ({
    ...item,
    capabilities: toArray(item.capabilities),
  }));
  return { ...response, models: items };
}

export async function getModelCatalog(): Promise<ModelsPayload> {
  const response = await requestJson<{ catalog: Array<Record<string, unknown>> }>("/models/catalog");
  const models = toArray(response.catalog).map((item) => ({
    ...item,
    id: String(item.id),
    capabilities: toArray(item.capabilities as string[]),
  }));
  return { models: models as ModelsPayload["models"], active_model_id: null };
}

export async function pullModel(
  model_id: string,
  payload: { provider?: string; dry_run?: boolean } = {},
): Promise<ModelSummary> {
  return requestJson<ModelSummary>("/models/pull", {
    method: "POST",
    body: JSON.stringify({ model_id, dry_run: payload.dry_run || false, provider: payload.provider }),
  });
}

export async function activateModel(model_id: string): Promise<ModelSummary> {
  return requestJson<ModelSummary>("/models/activate", {
    method: "POST",
    body: JSON.stringify({ model_id }),
  });
}

export async function unloadModel(): Promise<{ status: string; active_model_id: string | null }> {
  return requestJson("/models/unload", {
    method: "POST",
  });
}

export function sendChat(payload: ChatPayload): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function sendSynth(payload: ChatPayload): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/synth", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function rememberText(text: string): Promise<MemoryIngestResponse> {
  return requestJson("/memory/remember", {
    method: "POST",
    body: JSON.stringify({ text }),
  });
}

export function ingestText(title: string, text: string): Promise<MemoryIngestResponse> {
  return requestJson("/memory/ingest-text", {
    method: "POST",
    body: JSON.stringify({ title, text }),
  });
}

export function ingestFile(path: string): Promise<MemoryIngestResponse> {
  return requestJson("/memory/ingest-file", {
    method: "POST",
    body: JSON.stringify({ path }),
  });
}

export function getMemorySummary(): Promise<MemorySummary> {
  return requestJson<MemorySummary>("/memory/summary");
}

export function getMemoryDetail(memoryId: string): Promise<MemoryDetail> {
  return requestJson<MemoryDetail>(`/memory/${encodeURIComponent(memoryId)}`);
}

export function listSkills(): Promise<SkillResponse> {
  return requestJson<SkillResponse>("/skills");
}

export function getSkillMetrics(): Promise<SkillMetricsResponse> {
  return requestJson<SkillMetricsResponse>("/skills/metrics");
}

export function detectAgentRepo(url: string): Promise<AgentDetectResponse> {
  return requestJson<AgentDetectResponse>("/agents/detect", {
    method: "POST",
    body: JSON.stringify({ url }),
  });
}

export function installSkill(payload: {
  skill_id?: string;
  name: string;
  markdown: string;
  triggers?: string[];
}): Promise<{ skill: SkillPayload; status: string }> {
  return requestJson("/skills/install", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function teachSkill(topic: string): Promise<{
  topic: string;
  lessons: string[];
  ingested_count: number;
  learning_status: string;
}> {
  return requestJson("/skills/teach", {
    method: "POST",
    body: JSON.stringify({ topic }),
  });
}

export function runAutomation(goal: string): Promise<{
  goal: string;
  unsafe_actions_blocked: string[];
  actions_taken: string[];
  weights_mutated: boolean;
  status: string;
}> {
  return requestJson("/automation/run", {
    method: "POST",
    body: JSON.stringify({ goal }),
  });
}

export function getAutomationJobs(): Promise<AutomationJobsResponse> {
  return requestJson("/automation/jobs");
}

export function getLearningStatus(): Promise<LearningStatus> {
  return requestJson("/learning/status");
}

export function exportDataset(): Promise<{ accepted: boolean; message: string; path?: string; dataset_hash: string }> {
  return requestJson("/learning/export-dataset", {
    method: "POST",
    body: JSON.stringify({ dry_run: true }),
  });
}

export function adapterDryRun(payload: {
  adapter_name: string;
  base_model_id?: string;
  allow_raw_parameter_update: boolean;
  dataset_path?: string;
  output_dir?: string;
  r?: number;
  alpha?: number;
  dropout?: number;
  target_modules?: string[];
  max_steps?: number;
  learning_rate?: number;
}): Promise<{ accepted: boolean; message: string; adapter_id: string; dataset_hash: string }> {
  return requestJson("/learning/adapter-dry-run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getLearningEvals(): Promise<LearningEvalResponse> {
  return requestJson("/learning/evals");
}

export function getSecurityStatus(): Promise<SecurityStatus> {
  return requestJson("/security/status");
}

export function scanSecurity(target: string): Promise<SecurityScanResponse> {
  return requestJson("/security/scan", {
    method: "POST",
    body: JSON.stringify({ target }),
  });
}

export function getSettings(): Promise<SettingsResponse> {
  return requestJson("/settings");
}

export function updateSettings(settings: Partial<SettingsPayload>): Promise<SettingsResponse> {
  return requestJson("/settings", {
    method: "POST",
    body: JSON.stringify(settings),
  });
}
