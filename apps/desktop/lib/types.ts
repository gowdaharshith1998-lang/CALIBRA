export interface HealthStatus {
  status: string;
  checks: string[];
  services: Record<string, string>;
}

export interface ModelResources {
  ram_mb: number | null;
  vram_mb: number | null;
  cpu_percent: number | null;
  loaded: boolean;
  last_updated_utc: string | null;
}

export interface ModelSummary {
  id: string;
  name: string;
  provider: string;
  source: string;
  model_id: string;
  local_path: string | null;
  status: string;
  active: boolean;
  size_label: string;
  capabilities: string[];
  downloaded_at: string | null;
  metadata: Record<string, unknown>;
  resources?: ModelResources;
}

export interface ModelsPayload {
  models: ModelSummary[];
  active_model_id: string | null;
}

export interface ChatPayload {
  message: string;
  mode: string;
  model_id?: string | null;
  web_enabled?: boolean;
  tools_enabled?: boolean;
  remember?: boolean;
}

export interface ChatToolPlan {
  actions_taken: string[];
  unsafe_actions_blocked: string[];
  weights_mutated: boolean;
}

export interface ChatTelemetry {
  tool_plan: ChatToolPlan | null;
  facts_used: string[];
  verifier: string;
  notes: string[];
  unverified?: boolean;
  faithfulness_score?: number | null;
}

export interface ChatResponse {
  message: string;
  response: string;
  mode: string;
  model_id: string | null;
  facts: string[];
  uncertainty: number | null;
  verifier_status: string;
  telemetry?: ChatTelemetry;
}

export interface MemorySummary {
  model_status: {
    node_count: number;
    edge_count: number;
    belief_count: number;
    evidence_count: number;
    active_model_id: string | null;
  };
  graph: {
    summary_generated_utc?: string;
    node_count?: number;
    edge_count?: number;
    live_node_count?: number;
    live_edge_count?: number;
    live_nodes?: {
      id: string;
      node_type: string;
      text: string;
      confidence: number;
      trust: number;
      phase: number;
      updated_at_utc?: string;
      created_at_utc?: string;
      source_count?: number;
    }[];
    live_edges?: {
      id: string;
      source_id: string;
      target_id: string;
      edge_type: string;
      weight: number;
      confidence: number;
      created_at_utc?: string;
    }[];
    node_type_counts?: Record<string, number>;
    belief_node_count?: number;
    recent_belief_count?: number;
    recent_belief_nodes?: string[];
  };
  tools: {
    tool_count?: number;
    tool_allowance?: {
      auto_allowed?: boolean;
      requires_approval?: boolean;
    };
    [key: string]: unknown;
  };
}

export interface MemoryIngestResponse {
  document_id: string;
  source_id?: string;
  evidence_node_id?: string;
  claim_node_ids?: string[];
  edge_ids?: string[];
  skipped_reason?: string | null;
}

export interface LiveMemoryNode {
  id: string;
  node_type: string;
  text: string;
  confidence: number;
  trust: number;
  phase: number;
  knowledge_state: "KNOW" | "UNCERTAIN" | "UNKNOWN" | string;
  activation: number;
  staleness: number;
  updated_at_utc?: string | null;
  created_at_utc?: string | null;
  source_count?: number;
  metadata?: Record<string, unknown>;
}

export interface LiveMemoryEdge {
  id: string;
  source_id: string;
  target_id: string;
  edge_type: string;
  weight: number;
  effective_weight: number;
  weight_fast: number;
  weight_slow: number;
  confidence: number;
  created_at_utc?: string | null;
  metadata?: Record<string, unknown>;
}

export interface MemoryDetail extends LiveMemoryNode {
  found?: boolean;
}

export interface SkillPayload {
  id: string;
  name: string;
  description: string;
  task_type: string;
  triggers: string[];
}

export interface SkillResponse {
  skills: SkillPayload[];
}

export interface SkillMetricEntry {
  skill_id: string;
  name?: string;
  invocations_total: number;
  invocations_24h: number;
  success_rate: number | null;
  avg_duration_ms: number | null;
  last_invoked_utc: string | null;
}

export interface SkillMetricsSummary {
  total_invocations_24h: number;
  overall_success_rate: number | null;
}

export interface SkillMetricsResponse {
  skills: SkillMetricEntry[];
  summary: SkillMetricsSummary;
}

export interface AgentEvidence {
  file: string;
  match: string;
}

export interface AgentCompatibility {
  graph_engine: "compatible" | "unknown" | "incompatible";
  python_runtime: "compatible" | "unknown" | "incompatible";
  dependencies: "compatible" | "unknown" | "incompatible";
  system_requirements: "compatible" | "unknown" | "incompatible";
}

export interface AgentDetectResponse {
  framework: string;
  agent_type: string;
  language: string;
  confidence: number;
  evidence: AgentEvidence[];
  compatibility: AgentCompatibility;
}

export interface AutomationJob {
  job_id: string;
  goal: string;
  unsafe_actions_blocked: string[];
  actions_taken: string[];
  weights_mutated: boolean;
  status: string;
}

export interface AutomationJobsResponse {
  jobs: AutomationJob[];
}

export interface LearningStatus {
  training_enabled: boolean;
  raw_parameter_disabled: boolean;
  safe_mode_enabled: boolean;
  total_queued_jobs: number;
  trusted_examples: number;
  latest_eval: string;
  active_model_id?: string | null;
  weak_node_count?: number;
  duplicate_group_count?: number;
  recommended_actions?: string[];
}

export interface LearningEvalResponse {
  training_enabled: boolean;
  raw_parameter_disabled: boolean;
  raw_parameter_updates: unknown[];
  eval_gate_passed?: boolean;
  eval_summary?: string;
}

export interface SecurityStatus {
  local_only: boolean;
  raw_parameter_disabled: boolean;
  safe_mode_enabled: boolean;
  training_enabled: boolean;
  unsafe_action_blocks: string[];
  reward_hacking_checks: string[];
  policy_gates: string[];
  policy_checks: string[];
}

export interface SecurityScanResponse {
  file: string;
  findings: string[];
  recommendations: string[];
  blocked_actions: string[];
  generated_at_utc: string;
}

export interface SettingsPayload {
  vault_path: string | null;
  model_cache_path: string | null;
  local_api_port: number;
  enable_ollama: boolean;
  enable_huggingface: boolean;
  enable_llama_cpp: boolean;
  safe_mode: boolean;
  training_enabled: boolean;
  raw_param_enabled: boolean;
  telemetry_enabled: boolean;
}

export interface SettingsResponse {
  settings: SettingsPayload;
}
