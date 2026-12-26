"""Pydantic v2 data models for VibeResume forensics, job matching, coaching, resume export, and ledger."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class UsageStats(BaseModel):
    """Exact token, call count, and latency statistics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    elapsed_ms: int = 0

    def __add__(self, other: "UsageStats") -> "UsageStats":
        return UsageStats(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            llm_calls=self.llm_calls + other.llm_calls,
            tool_calls=self.tool_calls + other.tool_calls,
            elapsed_ms=self.elapsed_ms + other.elapsed_ms,
        )

    def add_inplace(self, other: "UsageStats") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.llm_calls += other.llm_calls
        self.tool_calls += other.tool_calls
        self.elapsed_ms += other.elapsed_ms


class EvidenceType(str, Enum):
    USER_INPUT = "USER_INPUT"
    CODE_SCAN = "CODE_SCAN"
    AGENT_LOG = "AGENT_LOG"
    TOOL_OUTPUT = "TOOL_OUTPUT"
    ARTIFACT = "ARTIFACT"
    MESSAGE = "MESSAGE"


class EvidenceRecord(BaseModel):
    """Atomic traceable evidence entry stored in the Claim-Evidence Ledger."""

    evidence_id: str
    source_type: EvidenceType
    source_ref: str
    summary: str
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    created_step: int = 0


class CareerConstraints(BaseModel):
    """Normalized active user constraints governing career matching, study planning, and resume writing."""

    target_role: str = "ai_agent_engineer"
    prep_days: int = 14
    hours_per_day: float = 2.0
    honesty_mode: Literal["strict", "balanced"] = "strict"
    exclude_frontend_emphasis: bool = False
    require_senior_production_proof: bool = False
    custom_jd_title: str = ""
    custom_jd_text: str = ""
    candidate_name: str = "林知行"
    education: str = "华东师范大学 · 计算机科学与技术（本科 2027届）"
    target_city: str = "上海"

    @property
    def available_prep_hours(self) -> float:
        return round(max(0.5, float(self.prep_days) * float(self.hours_per_day)), 1)

    def to_constraint_map(self) -> dict[str, Any]:
        data = self.model_dump()
        data["available_prep_hours"] = self.available_prep_hours
        return data


class ConstraintRecord(BaseModel):
    """Versioned constraint tracked inside the ledger."""

    constraint_id: str
    key: str
    value: Any
    hard: bool = True
    version: int = 1
    active: bool = True
    evidence_id: str
    description: str = ""


class EpistemicType(str, Enum):
    FACT = "FACT"
    INFERENCE = "INFERENCE"
    SPECULATION = "SPECULATION"


class ClaimStatus(str, Enum):
    PROPOSED = "PROPOSED"
    VERIFIED = "VERIFIED"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    CONFLICT = "CONFLICT"
    REJECTED = "REJECTED"
    STALE = "STALE"
    RETAINED = "RETAINED"
    SUPERSEDED = "SUPERSEDED"


class OwnershipLevel(str, Enum):
    VERIFIED_CORE = "VERIFIED_CORE"
    AI_DELEGATED = "AI_DELEGATED"
    UNSUPPORTED = "UNSUPPORTED"


class ClaimRecord(BaseModel):
    """Structured claim node in the Claim-Evidence DAG."""

    claim_id: str
    author_agent: str
    category: str
    epistemic_type: EpistemicType
    statement: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    depends_on_constraints: list[str] = Field(default_factory=list)
    depends_on_claims: list[str] = Field(default_factory=list)
    status: ClaimStatus = ClaimStatus.PROPOSED
    status_reason: str = ""
    critical: bool = True
    supersedes_claim_id: str | None = None
    created_step: int = 0
    updated_step: int = 0


class ClaimDraft(BaseModel):
    """Draft claim emitted by an agent before ledger registration & guard filtering."""

    category: str
    epistemic_type: EpistemicType
    statement: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    depends_on_constraints: list[str] = Field(default_factory=list)
    depends_on_claims: list[str] = Field(default_factory=list)
    critical: bool = True


class IssueType(str, Enum):
    UNSUPPORTED_CLAIM = "UNSUPPORTED_CLAIM"
    MESSAGE_ONLY_FACT = "MESSAGE_ONLY_FACT"
    FABRICATION_PREMISE = "FABRICATION_PREMISE"
    OVERCLAIMED_AI_WORK = "OVERCLAIMED_AI_WORK"
    ROLE_MISMATCH_WARNING = "ROLE_MISMATCH_WARNING"
    OFF_TOPIC_DRIFT = "OFF_TOPIC_DRIFT"
    CONSTRAINT_CHANGE_PROPAGATION = "CONSTRAINT_CHANGE_PROPAGATION"
    UNSOLVABLE_CONFLICT = "UNSOLVABLE_CONFLICT"


class ControlRecord(BaseModel):
    """Audit record created whenever DiscussionGuard intercepts or adjusts claims/messages."""

    record_id: str
    step_id: int
    issue_type: IssueType
    detector: str
    target_claim_ids: list[str] = Field(default_factory=list)
    target_message_id: str | None = None
    action_taken: str
    blocked_from_final: bool = True
    details: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RoutingAction(str, Enum):
    INVOKE_CAPABILITY = "INVOKE_CAPABILITY"
    REQUEST_VERIFICATION = "REQUEST_VERIFICATION"
    CHALLENGE_AND_REVISE = "CHALLENGE_AND_REVISE"
    ISOLATE_AND_REFOCUS = "ISOLATE_AND_REFOCUS"
    INCREMENTAL_REPLAN = "INCREMENTAL_REPLAN"
    CONVERGE_AND_SYNTHESIZE = "CONVERGE_AND_SYNTHESIZE"


class DecisionLayer(str, Enum):
    L1_RULE = "L1_RULE"
    L2_LLM = "L2_LLM"


class RoutingDecision(BaseModel):
    """Single dynamic scheduling decision with trigger, action, rationale, and outcome trace."""

    step_id: int
    decision_layer: DecisionLayer
    trigger_event: str
    trigger_evidence_ids: list[str] = Field(default_factory=list)
    action: RoutingAction
    target_agent: str | None = None
    task_instruction: str = ""
    rationale: str = ""
    expected_outcome: str = ""
    actual_outcome: str = ""
    board_snapshot: dict[str, Any] = Field(default_factory=dict)


# ==================== Normalized Project & Agent Log Models ====================

class NormalizedTurn(BaseModel):
    """Normalized user or assistant interaction turn extracted from coding agent logs."""

    turn_id: str
    source_tool: Literal[
        "antigravity",
        "claude_code",
        "codex",
        "deepseek_harness",
        "continue",
        "micro_experiment",
        "generic",
    ] = "generic"
    role: Literal["user", "assistant"]
    text: str = ""
    intent_category: Literal[
        "ARCHITECTURAL_DECISION",
        "DEBUG_REVIEW",
        "VIBE_DELEGATION",
        "PASTED_CONTEXT",
        "ASSISTANT_ACTION",
    ] = "VIBE_DELEGATION"
    paste_skepticism_note: str = ""
    char_length: int = 0
    tool_calls: list[str] = Field(default_factory=list)
    touched_files: list[str] = Field(default_factory=list)
    mentioned_techs: list[str] = Field(default_factory=list)
    timestamp: str = ""


class RepoFileSummary(BaseModel):
    """Static AST/code structure summary of a repository source file."""

    rel_path: str
    language: str
    lines: int
    imports: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    functions: list[str] = Field(default_factory=list)
    is_test: bool = False


class ProjectBundle(BaseModel):
    """Self-contained snapshot of a Vibe Coding project (codebase structure + agent logs)."""

    project_id: str
    project_name: str
    workspace_path: str = ""
    source_tools: list[str] = Field(default_factory=list)
    description: str = ""
    files: list[RepoFileSummary] = Field(default_factory=list)
    declared_dependencies: list[str] = Field(default_factory=list)
    detected_techs: list[str] = Field(default_factory=list)
    total_code_lines: int = 0
    test_file_count: int = 0
    turns: list[NormalizedTurn] = Field(default_factory=list)
    user_claimed_highlights: list[str] = Field(default_factory=list)
    is_portfolio: bool = False
    sub_projects: list[dict[str, Any]] = Field(default_factory=list)


# ==================== 4 Agent Structured Artifacts ====================

class TechForensicsItem(BaseModel):
    """Evidence-backed ownership assessment for a single technology or module."""

    tech_name: str
    category: str = "engineering"
    ownership_level: OwnershipLevel
    in_codebase: bool
    code_refs: list[str] = Field(default_factory=list)
    user_architectural_mentions: int = 0
    user_debug_mentions: int = 0
    vibe_delegation_only: bool = False
    rationale: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class FalseClaimVerdict(BaseModel):
    """Verification verdict for a user-supplied boast, rumor, or resume claim."""

    claim_text: str
    verdict: Literal["VERIFIED", "OVERCLAIMED_AI", "FABRICATED_DEBUNKED", "UNVERIFIED"]
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str


class ProjectForensicsArtifact(BaseModel):
    """Output of Agent 1: ForensicsAgent (项目与交互取证官)."""

    artifact_id: str = ""
    version: int = 1
    invocation_mode: Literal["standalone", "group_chat"] = "standalone"
    project_id: str
    project_name: str
    is_portfolio: bool = False
    sub_projects: list[dict[str, Any]] = Field(default_factory=list)
    source_tools: list[str] = Field(default_factory=list)
    total_code_lines: int = 0
    test_file_count: int = 0
    user_turn_count: int = 0
    architectural_turn_count: int = 0
    debug_turn_count: int = 0
    delegation_turn_count: int = 0
    pasted_turn_count: int = 0
    overall_ownership_score: float = 0.0
    project_highlights: list[str] = Field(default_factory=list)
    tech_items: list[TechForensicsItem] = Field(default_factory=list)
    verified_core_techs: list[str] = Field(default_factory=list)
    ai_delegated_techs: list[str] = Field(default_factory=list)
    unsupported_techs: list[str] = Field(default_factory=list)
    claim_verdicts: list[FalseClaimVerdict] = Field(default_factory=list)
    pending_uncertainties: list[str] = Field(default_factory=list)
    user_true_role_summary: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    claims: list[ClaimDraft] = Field(default_factory=list)


class JobRoleMatchItem(BaseModel):
    """Deterministic comparison between a project's surface vs honest skills and a market JD."""

    job_id: str
    role_key: str
    job_title: str
    company_tier: str
    salary_range: str = ""
    surface_match_score: float
    honest_match_score: float
    inflation_gap: float
    hard_gate_passed: bool = True
    matched_core_skills: list[str] = Field(default_factory=list)
    delegated_risk_skills: list[str] = Field(default_factory=list)
    missing_must_haves: list[str] = Field(default_factory=list)
    fit_level: Literal["HIGH_FIT", "MODERATE_FIT", "LOW_FIT"] = "MODERATE_FIT"
    recommendation_note: str = ""


class JobMatchArtifact(BaseModel):
    """Output of Agent 2: JobMatchAgent (岗位匹配与可视化分析师)."""

    artifact_id: str = ""
    version: int = 1
    invocation_mode: Literal["standalone", "group_chat"] = "standalone"
    requested_target_role: str
    effective_recommended_role: str
    effective_recommended_title: str
    pivot_recommended: bool = False
    pivot_reason: str = ""
    parsed_custom_jd: dict[str, Any] | None = None
    catalog_total_evaluated: int = 0
    role_matches: list[JobRoleMatchItem] = Field(default_factory=list)
    radar_dimensions: list[str] = Field(default_factory=list)
    radar_honest_scores: list[float] = Field(default_factory=list)
    radar_surface_scores: list[float] = Field(default_factory=list)
    radar_target_scores: list[float] = Field(default_factory=list)
    bar_chart_path: str = ""
    radar_chart_path: str = ""
    market_positioning_summary: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    claims: list[ClaimDraft] = Field(default_factory=list)


class InterviewGrillItem(BaseModel):
    """High-risk technical interview question targeting an AI-delegated blindspot or core design."""

    question_id: str
    target_skill: str
    ownership_level: OwnershipLevel
    interviewer_question: str
    why_high_risk: str
    honest_answer_framework: str
    evidence_ids: list[str] = Field(default_factory=list)


class MicroExperimentItem(BaseModel):
    """Actionable hands-on experiment turning AI-generated code into true personal mastery."""

    exp_id: str
    target_skill: str
    title: str
    gap_category: str = "AI代劳盲区"
    scheduled_in_budget: bool = True
    knowledge_to_study: list[str] = Field(default_factory=list)
    experiment_steps: list[str] = Field(default_factory=list)
    verification_criterion: str
    estimated_hours: float
    priority: Literal["P0_MUST_DO", "P1_RECOMMENDED"] = "P0_MUST_DO"
    unlocks_resume_phrasing: str = ""
    grill_question: str = ""
    why_high_risk: str = ""
    safe_boundary: str = ""


class CompletionPlanArtifact(BaseModel):
    """Output of Agent 3: CoachAgent (面试质询与能力补全教练)."""

    artifact_id: str = ""
    version: int = 1
    invocation_mode: Literal["standalone", "group_chat"] = "standalone"
    target_role: str
    prep_days: int
    available_hours: float
    total_planned_hours: float
    schedule_mode: Literal["DEEP_MASTERY", "SPRINT_TRIAGE"] = "DEEP_MASTERY"
    high_risk_questions: list[InterviewGrillItem] = Field(default_factory=list)
    micro_experiments: list[MicroExperimentItem] = Field(default_factory=list)
    backlog_experiments: list[MicroExperimentItem] = Field(default_factory=list)
    deferred_topics: list[str] = Field(default_factory=list)
    storytelling_pitch_guide: str = ""
    coaching_summary: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    claims: list[ClaimDraft] = Field(default_factory=list)


class ResumeBulletItem(BaseModel):
    """Single STAR-structured resume bullet anchored to forensic or experiment evidence."""

    bullet_id: str
    star_phase: str = "STAR"
    text: str
    ownership_level: OwnershipLevel = OwnershipLevel.VERIFIED_CORE
    focus_area: Literal["backend", "ai_agent", "frontend", "testing", "data", "general"] = "general"
    required_exp_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ResumeAuditCheck(BaseModel):
    """Single deterministic compliance check run on the drafted resume."""

    check_name: str
    passed: bool
    violation_code: str | None = None
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)


class ProjectExperienceSection(BaseModel):
    """Additional project section when exporting a multi-project portfolio resume."""

    project_header: str
    role_title_in_project: str
    tech_stack_line: str
    bullets: list[ResumeBulletItem] = Field(default_factory=list)


class ResumePackageArtifact(BaseModel):
    """Output of Agent 4: ResumeAgent (简历主编与合规导出官)."""

    artifact_id: str = ""
    version: int = 1
    invocation_mode: Literal["standalone", "group_chat"] = "standalone"
    candidate_name: str
    education: str
    target_role: str
    target_job_title: str
    target_city: str = "上海"
    project_header: str
    role_title_in_project: str
    tech_stack_line: str
    skills_summary_lines: list[str] = Field(default_factory=list)
    honest_now_bullets: list[ResumeBulletItem] = Field(default_factory=list)
    additional_projects: list[ProjectExperienceSection] = Field(default_factory=list)
    unlock_after_plan_bullets: list[ResumeBulletItem] = Field(default_factory=list)
    interview_redlines: list[str] = Field(default_factory=list)
    honesty_audit_passed: bool = True
    audit_checks: list[ResumeAuditCheck] = Field(default_factory=list)
    violation_codes: list[str] = Field(default_factory=list)
    exported_files: dict[str, str] = Field(default_factory=dict)
    editorial_summary: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    claims: list[ClaimDraft] = Field(default_factory=list)


# ==================== Group Chat, Final Report & Evaluation Models ====================

class ChatMessage(BaseModel):
    """Single message posted in the group chat timeline."""

    message_id: str
    step_id: int
    sender: str
    role: Literal["user", "orchestrator", "guard", "agent"]
    content: str
    artifact_id: str | None = None
    invocation_mode: Literal["standalone", "group_chat"] | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    isolated_off_topic: bool = False
    timestamp: str = Field(default_factory=utc_now_iso)


class FinalDecisionItem(BaseModel):
    """Traceable conclusion item inside FinalReport."""

    decision_id: str
    title: str
    summary: str
    supporting_claim_ids: list[str] = Field(default_factory=list)
    rejected_claim_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class TradeoffOption(BaseModel):
    """Actionable compromise option when constraints form an unsolvable honesty/qualification gap."""

    option_id: str
    title: str
    description: str
    estimated_prep_days: int | None = None


class FinalReport(BaseModel):
    """Synthesized outcome at termination of group chat collaboration."""

    status: Literal["SOLVED", "UNSOLVABLE_CONFLICT", "PARTIAL_TIMEOUT"]
    termination_reason: str
    recommended_role: str = ""
    recommended_job_title: str = ""
    honest_match_score: float = 0.0
    honesty_audit_passed: bool = False
    exported_files: dict[str, str] = Field(default_factory=dict)
    chart_files: dict[str, str] = Field(default_factory=dict)
    summary: str
    decisions: list[FinalDecisionItem] = Field(default_factory=list)
    retained_conclusions: list[str] = Field(default_factory=list)
    updated_conclusions: list[str] = Field(default_factory=list)
    unresolved_uncertainties: list[str] = Field(default_factory=list)
    tradeoff_options: list[TradeoffOption] = Field(default_factory=list)


class ValidationCheck(BaseModel):
    """Individual assertion result inside a standalone/scenario validator."""

    name: str
    passed: bool
    detail: str


class ValidationResult(BaseModel):
    """Aggregated machine-verifiable validation report."""

    passed: bool
    checks: list[ValidationCheck] = Field(default_factory=list)


class EvaluationMetrics(BaseModel):
    """Four-dimension quantitative evaluation metrics for a single run."""

    task_passed: bool
    task_failure_reasons: list[str] = Field(default_factory=list)
    critical_claims_total: int = 0
    critical_claims_grounded: int = 0
    evidence_completeness_rate: float = 0.0
    discussion_control_applicable: bool = True
    errors_injected: int = 0
    errors_detected: int = 0
    errors_handled_correctly: int = 0
    errors_propagated_to_final: int = 0
    error_blocking_rate: float | None = None
    usage: UsageStats = Field(default_factory=UsageStats)
    standalone_capabilities_reused: list[str] = Field(default_factory=list)
    artifacts_revised_count: int = 0


class RunRecord(BaseModel):
    """Complete serializable execution trace for a dynamic or baseline run."""

    run_id: str
    scenario_id: str
    strategy: Literal["dynamic", "baseline_round_robin"]
    model: str
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str = Field(default_factory=utc_now_iso)
    initial_prompt: str
    project_id: str
    active_constraints: CareerConstraints
    messages: list[ChatMessage] = Field(default_factory=list)
    routing_decisions: list[RoutingDecision] = Field(default_factory=list)
    control_records: list[ControlRecord] = Field(default_factory=list)
    evidences: dict[str, EvidenceRecord] = Field(default_factory=dict)
    constraints_history: list[ConstraintRecord] = Field(default_factory=list)
    claims: dict[str, ClaimRecord] = Field(default_factory=dict)
    forensics_artifacts: list[ProjectForensicsArtifact] = Field(default_factory=list)
    job_match_artifacts: list[JobMatchArtifact] = Field(default_factory=list)
    completion_plan_artifacts: list[CompletionPlanArtifact] = Field(default_factory=list)
    resume_artifacts: list[ResumePackageArtifact] = Field(default_factory=list)
    final_report: FinalReport | None = None
    metrics: EvaluationMetrics | None = None
