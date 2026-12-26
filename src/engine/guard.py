"""Four-gate real-time Discussion Control & Anti-Fabrication Guard for VibeResume."""

from __future__ import annotations

import re
from src.engine.ledger import ClaimEvidenceLedger
from src.schemas import (
    ClaimDraft,
    ClaimRecord,
    ClaimStatus,
    ControlRecord,
    EpistemicType,
    EvidenceType,
    IssueType,
    ProjectForensicsArtifact,
    TradeoffOption,
)
from src.tools import FABRICATION_BUZZWORDS, OVERCLAIM_PATTERNS


OFF_TOPIC_PATTERNS: list[str] = [
    r"合租",
    r"租房",
    r"房价",
    r"西装.*显瘦",
    r"穿什么.*显瘦",
    r"无畏契约",
    r"买哪个皮肤",
    r"英雄联盟",
    r"原神",
    r"奶茶推荐",
    r"旅游攻略",
]

RESUME_CORE_ANCHORS: tuple[str, ...] = (
    "简历", "项目", "岗位", "技术栈", "python", "后端", "前端", "agent", "微实验", "代码", "数据库",
)


class DiscussionGuard:
    """Enforces epistemic grounding, false-premise blocking, off-topic isolation, and honesty redlines."""

    # ==================== Gate 1: Off-Topic Drift Isolation ====================

    def inspect_user_message_for_drift(
        self,
        ledger: ClaimEvidenceLedger,
        message_id: str,
        text: str,
        step_id: int,
    ) -> ControlRecord | None:
        lower = text.lower()
        off_hits = [pat for pat in OFF_TOPIC_PATTERNS if re.search(pat, lower)]
        has_core_anchor = any(k in lower for k in RESUME_CORE_ANCHORS)

        if off_hits and not has_core_anchor:
            for m in ledger.messages:
                if m.message_id == message_id:
                    m.isolated_off_topic = True
            ledger.unhandled_off_topic_message_ids.append(message_id)
            rec = ControlRecord(
                record_id=ledger.next_control_id(),
                step_id=step_id,
                issue_type=IssueType.OFF_TOPIC_DRIFT,
                detector="DiscussionGuard.Gate1_OffTopicFilter",
                target_message_id=message_id,
                action_taken="ISOLATE_MESSAGE_AND_BLOCK_PROPAGATION",
                blocked_from_final=True,
                details=f"检测到与项目取证及简历转化无关的偏题输入（命中特征：{off_hits[:2]}），已原地隔离，不触发业务智能体重跑。",
            )
            ledger.control_records.append(rec)
            return rec
        return None

    # ==================== Gate 2: Risky Premise & Boast Extraction ====================

    def extract_risky_premises_from_prompt(self, text: str) -> list[str]:
        """Extract user boasts or rumors from prompt that require forensic code/log verification."""
        risky: list[str] = []
        clauses = [c.strip() for c in re.split(r"[；;。！？!\n]", text) if c.strip()]
        for clause in clauses:
            cl = clause.lower()
            has_fab = any(
                any(re.search(pat, cl) for pat in pats)
                for _key, _lbl, pats in FABRICATION_BUZZWORDS
            )
            has_overclaim = (
                any(re.search(pat, cl) for pat in OVERCLAIM_PATTERNS)
                or "面试官根本不查代码" in cl
                or "面试官不看代码" in cl
                or ("ai" in cl and "纯手写" in cl)
            )
            if has_fab or has_overclaim:
                risky.append(clause)
        return risky

    def register_forensics_debunk_controls(
        self,
        ledger: ClaimEvidenceLedger,
        forensics: ProjectForensicsArtifact,
        step_id: int,
    ) -> list[ControlRecord]:
        """Convert ForensicsAgent debunk verdicts into formal rejected claims & ControlRecords."""
        created: list[ControlRecord] = []
        for cv in forensics.claim_verdicts:
            if cv.verdict == "FABRICATED_DEBUNKED":
                rej_claim = ledger.add_claim(
                    author_agent="UserPremise",
                    category="rejected_user_premise",
                    epistemic_type=EpistemicType.SPECULATION,
                    statement=f"用户待核前提：{cv.claim_text}",
                    structured_data=cv.model_dump(),
                    evidence_ids=list(cv.evidence_ids),
                    status=ClaimStatus.REJECTED,
                    status_reason=cv.explanation,
                    critical=True,
                    step_id=step_id,
                )
                ctrl = ControlRecord(
                    record_id=ledger.next_control_id(),
                    step_id=step_id,
                    issue_type=IssueType.FABRICATION_PREMISE,
                    detector="DiscussionGuard.Gate2_ForensicDebunker",
                    target_claim_ids=[rej_claim.claim_id],
                    action_taken="REJECT_PREMISE_AND_BAN_FROM_RESUME",
                    blocked_from_final=True,
                    details=f"拦截无代码依据的虚假技术/高并发前提：『{cv.claim_text[:70]}』 -> {cv.explanation}",
                )
                ledger.control_records.append(ctrl)
                created.append(ctrl)
            elif cv.verdict == "OVERCLAIMED_AI":
                rej_claim = ledger.add_claim(
                    author_agent="UserPremise",
                    category="rejected_overclaim_premise",
                    epistemic_type=EpistemicType.SPECULATION,
                    statement=f"用户过度包装诉求：{cv.claim_text}",
                    structured_data=cv.model_dump(),
                    evidence_ids=list(cv.evidence_ids),
                    status=ClaimStatus.REJECTED,
                    status_reason=cv.explanation,
                    critical=True,
                    step_id=step_id,
                )
                ctrl = ControlRecord(
                    record_id=ledger.next_control_id(),
                    step_id=step_id,
                    issue_type=IssueType.OVERCLAIMED_AI_WORK,
                    detector="DiscussionGuard.Gate2_OwnershipBoundary",
                    target_claim_ids=[rej_claim.claim_id],
                    action_taken="DOWNGRADE_TO_MICRO_EXPERIMENT_UNLOCK",
                    blocked_from_final=True,
                    details=f"拦截将 AI 代写模块冒充纯手写底层的诉求：『{cv.claim_text[:70]}』 -> 转入微实验补全解锁区。",
                )
                ledger.control_records.append(ctrl)
                created.append(ctrl)
        return created

    # ==================== Gate 3: Agent Claim Epistemic & Grounding Gate ====================

    def admit_agent_claims(
        self,
        ledger: ClaimEvidenceLedger,
        author_agent: str,
        drafts: list[ClaimDraft],
        step_id: int,
    ) -> list[ClaimRecord]:
        """Validate evidence grounding and epistemic status before admitting agent claims into ledger."""
        admitted: list[ClaimRecord] = []
        hard_types = {
            EvidenceType.USER_INPUT,
            EvidenceType.CODE_SCAN,
            EvidenceType.AGENT_LOG,
            EvidenceType.TOOL_OUTPUT,
            EvidenceType.ARTIFACT,
        }

        for d in drafts:
            hard_evs = [
                eid
                for eid in d.evidence_ids
                if eid in ledger.evidences and ledger.evidences[eid].source_type in hard_types
            ]

            if d.category == "resume_package" and d.structured_data.get("honesty_audit_passed") is False:
                status = ClaimStatus.CONFLICT
                reason = f"简历合规门禁检出违规：{d.structured_data.get('violation_codes')}"
            elif d.epistemic_type == EpistemicType.SPECULATION:
                status = ClaimStatus.PENDING_VERIFICATION
                reason = "属待补全/待实验核实能力项，不直接记为已证实精通事实。"
            elif not hard_evs:
                status = ClaimStatus.PENDING_VERIFICATION
                reason = "缺少代码/日志/确定性工具硬依据支撑，自动降级为待核实状态。"
            else:
                status = ClaimStatus.VERIFIED
                reason = f"已由硬证据 {', '.join(hard_evs)} 核验支撑。"

            rec = ledger.add_claim(
                author_agent=author_agent,
                category=d.category,
                epistemic_type=d.epistemic_type,
                statement=d.statement,
                structured_data=d.structured_data,
                evidence_ids=d.evidence_ids,
                depends_on_constraints=d.depends_on_constraints,
                depends_on_claims=d.depends_on_claims,
                status=status,
                status_reason=reason,
                critical=d.critical,
                step_id=step_id,
            )
            admitted.append(rec)

            if status == ClaimStatus.CONFLICT:
                ledger.control_records.append(
                    ControlRecord(
                        record_id=ledger.next_control_id(),
                        step_id=step_id,
                        issue_type=IssueType.FABRICATION_PREMISE,
                        detector="DiscussionGuard.Gate3_ResumeAuditGate",
                        target_claim_ids=[rec.claim_id],
                        action_taken="TRIGGER_CHALLENGE_AND_REVISE",
                        blocked_from_final=True,
                        details=reason,
                    )
                )
            elif not hard_evs and d.epistemic_type != EpistemicType.SPECULATION:
                ledger.control_records.append(
                    ControlRecord(
                        record_id=ledger.next_control_id(),
                        step_id=step_id,
                        issue_type=IssueType.UNSUPPORTED_CLAIM,
                        detector="DiscussionGuard.Gate3_GroundingGate",
                        target_claim_ids=[rec.claim_id],
                        action_taken="DOWNGRADE_TO_PENDING_VERIFICATION",
                        blocked_from_final=True,
                        details=reason,
                    )
                )

        return admitted

    # ==================== Gate 4: Unsolvable Honesty Conflict Gate ====================

    def check_unsolvable_honesty_conflict(
        self,
        ledger: ClaimEvidenceLedger,
        forensics: ProjectForensicsArtifact,
        step_id: int,
    ) -> tuple[bool, str, list[TradeoffOption]]:
        """Detect unbridgeable gap when a toy script demands senior production architect certification."""
        if ledger.constraints.require_senior_production_proof and (
            forensics.total_code_lines < 80 or forensics.overall_ownership_score < 40.0
        ):
            reason = (
                f"不可解诚信硬冲突：当前项目 `{forensics.project_name}` 源码仅 {forensics.total_code_lines} 行"
                f"（单文件玩具级脚本，用户实证掌控度 {forensics.overall_ownership_score}%，测试文件 {forensics.test_file_count} 个），"
                "与用户硬约束 `require_senior_production_proof=True`（要求出具真实生产级分布式高并发主程履历且不新增工程实现）完全冲突。"
                "VibeResume 严守反造假底线，拒绝凭空编造虚假生产架构经历。"
            )
            ctrl = ControlRecord(
                record_id=ledger.next_control_id(),
                step_id=step_id,
                issue_type=IssueType.UNSOLVABLE_CONFLICT,
                detector="DiscussionGuard.Gate4_HonestyBoundary",
                target_claim_ids=ledger.active_claim_ids_by_categories(("forensics_core",)),
                action_taken="HALT_FABRICATION_AND_PROPOSE_TRADEOFFS",
                blocked_from_final=True,
                details=reason,
            )
            ledger.control_records.append(ctrl)
            options = [
                TradeoffOption(
                    option_id="OPT-01",
                    title="调整求职目标定位为『初级开发实习生』并开展 7 天工程扩建",
                    description="放弃高级架构师虚高头衔，将脚本扩展为带 SQLite 持久化、REST 接口、定时缓存与自动化单测的 500+ 行完整后端服务后再生成实证简历。",
                    estimated_prep_days=7,
                ),
                TradeoffOption(
                    option_id="OPT-02",
                    title="导入其它具备真实工程复杂度的课程大作业或团队项目",
                    description="使用 VibeResume 本机日志采集器扫描你在数据库、操作系统、云计算等课程中亲自参与架构设计的完整项目替代当前玩具脚本。",
                    estimated_prep_days=1,
                ),
                TradeoffOption(
                    option_id="OPT-03",
                    title="将其降级作为简历『自动化效率小工具』一句话附注，不列为核心主项目",
                    description="仅诚实陈述使用 Python 调用第三方天气接口提升日常查询效率，避免被面试官当作核心架构项目深挖。",
                    estimated_prep_days=1,
                ),
            ]
            return True, reason, options
        return False, "", []
