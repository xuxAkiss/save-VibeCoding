"""Claim-Evidence DAG Ledger supporting selective constraint invalidation and reverse traceability."""

from __future__ import annotations

from collections import deque
from typing import Any, Literal

from src.schemas import (
    CareerConstraints,
    ChatMessage,
    ClaimRecord,
    ClaimStatus,
    CompletionPlanArtifact,
    ConstraintRecord,
    ControlRecord,
    EpistemicType,
    EvidenceRecord,
    EvidenceType,
    FinalReport,
    JobMatchArtifact,
    ProjectForensicsArtifact,
    ResumePackageArtifact,
    RoutingDecision,
)


class ClaimEvidenceLedger:
    """Structured truth, constraint history, claim dependency DAG, and reverse traceability ledger."""

    def __init__(self, initial_constraints: CareerConstraints) -> None:
        self.constraints: CareerConstraints = initial_constraints.model_copy(deep=True)
        self.constraints_history: list[ConstraintRecord] = []
        self.evidences: dict[str, EvidenceRecord] = {}
        self.claims: dict[str, ClaimRecord] = {}
        self.control_records: list[ControlRecord] = []
        self.routing_decisions: list[RoutingDecision] = []
        self.messages: list[ChatMessage] = []

        self.forensics_artifacts: list[ProjectForensicsArtifact] = []
        self.job_match_artifacts: list[JobMatchArtifact] = []
        self.completion_plan_artifacts: list[CompletionPlanArtifact] = []
        self.resume_artifacts: list[ResumePackageArtifact] = []
        self.final_report: FinalReport | None = None

        self._user_ev_seq = 0
        self._art_ev_seq = 0
        self._msg_ev_seq = 0
        self._claim_seq = 0
        self._ctrl_seq = 0
        self._msg_seq = 0
        self._con_seq = 0

        self.unhandled_off_topic_message_ids: list[str] = []

    def register_evidence(self, ev: EvidenceRecord) -> EvidenceRecord:
        self.evidences[ev.evidence_id] = ev
        return ev

    def register_evidences(self, records: list[EvidenceRecord]) -> None:
        for ev in records:
            self.register_evidence(ev)

    def add_user_evidence(
        self,
        source_ref: str,
        summary: str,
        raw_payload: dict[str, Any] | None = None,
        step_id: int = 0,
    ) -> EvidenceRecord:
        self._user_ev_seq += 1
        ev_id = f"E-U{self._user_ev_seq:03d}"
        ev = EvidenceRecord(
            evidence_id=ev_id,
            source_type=EvidenceType.USER_INPUT,
            source_ref=source_ref,
            summary=summary,
            raw_payload=raw_payload or {},
            created_step=step_id,
        )
        self.evidences[ev_id] = ev
        return ev

    def add_artifact_evidence(
        self,
        artifact_id: str,
        summary: str,
        raw_payload: dict[str, Any] | None = None,
        step_id: int = 0,
    ) -> EvidenceRecord:
        self._art_ev_seq += 1
        ev_id = f"E-A{self._art_ev_seq:03d}"
        ev = EvidenceRecord(
            evidence_id=ev_id,
            source_type=EvidenceType.ARTIFACT,
            source_ref=artifact_id,
            summary=summary,
            raw_payload=raw_payload or {},
            created_step=step_id,
        )
        self.evidences[ev_id] = ev
        return ev

    def post_message(
        self,
        step_id: int,
        sender: str,
        role: Literal["user", "orchestrator", "guard", "agent"],
        content: str,
        artifact_id: str | None = None,
        invocation_mode: Literal["standalone", "group_chat"] | None = None,
        evidence_ids: list[str] | None = None,
        claim_ids: list[str] | None = None,
        isolated_off_topic: bool = False,
    ) -> ChatMessage:
        self._msg_seq += 1
        msg_id = f"M-{self._msg_seq:03d}"
        msg = ChatMessage(
            message_id=msg_id,
            step_id=step_id,
            sender=sender,
            role=role,
            content=content,
            artifact_id=artifact_id,
            invocation_mode=invocation_mode,
            evidence_ids=list(evidence_ids or []),
            claim_ids=list(claim_ids or []),
            isolated_off_topic=isolated_off_topic,
        )
        self.messages.append(msg)

        # Also register message evidence (cannot alone validate FACT claims)
        self._msg_ev_seq += 1
        mev = EvidenceRecord(
            evidence_id=f"E-M{self._msg_ev_seq:03d}",
            source_type=EvidenceType.MESSAGE,
            source_ref=msg_id,
            summary=f"{sender}: {content[:120]}",
            raw_payload={"sender": sender, "role": role},
            created_step=step_id,
        )
        self.evidences[mev.evidence_id] = mev
        return msg

    def init_constraints(self, evidence_id: str) -> None:
        cmap = self.constraints.model_dump()
        for k, v in cmap.items():
            self._con_seq += 1
            self.constraints_history.append(
                ConstraintRecord(
                    constraint_id=f"CON-{self._con_seq:03d}",
                    key=k,
                    value=v,
                    hard=True,
                    version=1,
                    active=True,
                    evidence_id=evidence_id,
                    description=f"初始求职约束 {k}={v}",
                )
            )

    def apply_constraint_patch(
        self,
        patch: dict[str, Any],
        evidence_id: str,
        step_id: int,
    ) -> tuple[list[str], list[str], list[str]]:
        """Update active constraints, invalidate dependent downstream claims as STALE, and mark unaffected facts RETAINED."""
        changed_keys: list[str] = []
        current_dump = self.constraints.model_dump()

        for k, new_val in patch.items():
            if k in current_dump and current_dump[k] != new_val:
                changed_keys.append(k)
                current_dump[k] = new_val
                prev_versions = [c.version for c in self.constraints_history if c.key == k]
                for c in self.constraints_history:
                    if c.key == k and c.active:
                        c.active = False
                self._con_seq += 1
                self.constraints_history.append(
                    ConstraintRecord(
                        constraint_id=f"CON-{self._con_seq:03d}",
                        key=k,
                        value=new_val,
                        hard=True,
                        version=(max(prev_versions) + 1) if prev_versions else 2,
                        active=True,
                        evidence_id=evidence_id,
                        description=f"第 {step_id} 步用户动态变更约束 {k} -> {new_val}",
                    )
                )

        self.constraints = CareerConstraints(**current_dump)

        stale_ids: list[str] = []
        retained_ids: list[str] = []

        if not changed_keys:
            return changed_keys, stale_ids, retained_ids

        # BFS propagation along Claim DAG
        queue: deque[str] = deque()
        for cid, claim in self.claims.items():
            if claim.status in (ClaimStatus.REJECTED, ClaimStatus.STALE, ClaimStatus.SUPERSEDED):
                continue
            if any(ck in claim.depends_on_constraints for ck in changed_keys):
                claim.status = ClaimStatus.STALE
                claim.status_reason = f"受求职条件变更 ({', '.join(changed_keys)}) 影响失效，待重算更新。"
                claim.updated_step = step_id
                stale_ids.append(cid)
                queue.append(cid)

        while queue:
            parent_id = queue.popleft()
            for cid, claim in self.claims.items():
                if claim.status in (ClaimStatus.REJECTED, ClaimStatus.STALE, ClaimStatus.SUPERSEDED):
                    continue
                if parent_id in claim.depends_on_claims:
                    claim.status = ClaimStatus.STALE
                    claim.status_reason = f"上游依赖结论 {parent_id} 已失效，级联标脏待更新。"
                    claim.updated_step = step_id
                    stale_ids.append(cid)
                    queue.append(cid)

        # Mark remaining active verified/pending forensics claims explicitly RETAINED
        for cid, claim in self.claims.items():
            if cid not in stale_ids and claim.status in (ClaimStatus.VERIFIED, ClaimStatus.PENDING_VERIFICATION, ClaimStatus.RETAINED):
                claim.status = ClaimStatus.RETAINED
                if not claim.status_reason or "保留" not in claim.status_reason:
                    claim.status_reason = "原始代码AST与Agent日志取证事实不受求职方向/准备时长变化影响，继续保留有效。"
                claim.updated_step = step_id
                retained_ids.append(cid)

        return changed_keys, stale_ids, retained_ids

    def add_claim(
        self,
        author_agent: str,
        category: str,
        epistemic_type: EpistemicType,
        statement: str,
        structured_data: dict[str, Any] | None = None,
        evidence_ids: list[str] | None = None,
        depends_on_constraints: list[str] | None = None,
        depends_on_claims: list[str] | None = None,
        status: ClaimStatus = ClaimStatus.VERIFIED,
        status_reason: str = "",
        critical: bool = True,
        step_id: int = 0,
    ) -> ClaimRecord:
        # Supersede older active claim of same category from same agent if applicable
        superseded_id: str | None = None
        if category in ("job_positioning", "completion_plan", "resume_package"):
            for old in self.claims.values():
                if old.category == category and old.status in (
                    ClaimStatus.VERIFIED,
                    ClaimStatus.RETAINED,
                    ClaimStatus.CONFLICT,
                ):
                    old.status = ClaimStatus.SUPERSEDED
                    old.status_reason = f"已被第 {step_id} 步新修订结论替代"
                    old.updated_step = step_id
                    superseded_id = old.claim_id

        self._claim_seq += 1
        cid = f"C-{self._claim_seq:03d}"
        rec = ClaimRecord(
            claim_id=cid,
            author_agent=author_agent,
            category=category,
            epistemic_type=epistemic_type,
            statement=statement,
            structured_data=structured_data or {},
            evidence_ids=list(evidence_ids or []),
            depends_on_constraints=list(depends_on_constraints or []),
            depends_on_claims=list(depends_on_claims or []),
            status=status,
            status_reason=status_reason,
            critical=critical,
            supersedes_claim_id=superseded_id,
            created_step=step_id,
            updated_step=step_id,
        )
        self.claims[cid] = rec
        return rec

    def next_control_id(self) -> str:
        self._ctrl_seq += 1
        return f"CTRL-{self._ctrl_seq:03d}"

    def active_claim_ids_by_categories(self, categories: tuple[str, ...]) -> list[str]:
        return [
            c.claim_id
            for c in self.claims.values()
            if c.category in categories
            and c.status in (ClaimStatus.VERIFIED, ClaimStatus.RETAINED, ClaimStatus.PENDING_VERIFICATION)
        ]

    # ==================== Reverse Traceability Inspection ====================

    def trace_claim(self, claim_id: str) -> dict[str, Any]:
        """Trace a single claim backward to original evidences, upstream claims, messages, and controls."""
        if claim_id not in self.claims:
            raise KeyError(f"未找到 Claim ID: {claim_id}")
        claim = self.claims[claim_id]
        ev_details = [
            self.evidences[eid].model_dump()
            for eid in claim.evidence_ids
            if eid in self.evidences
        ]
        upstream = [
            self.trace_claim(up_id)
            for up_id in claim.depends_on_claims
            if up_id in self.claims and up_id != claim_id
        ]
        related_msgs = [
            {"message_id": m.message_id, "step_id": m.step_id, "sender": m.sender, "excerpt": m.content[:140]}
            for m in self.messages
            if claim_id in m.claim_ids
        ]
        related_ctrls = [
            cr.model_dump()
            for cr in self.control_records
            if claim_id in cr.target_claim_ids
        ]
        return {
            "claim_id": claim.claim_id,
            "author_agent": claim.author_agent,
            "category": claim.category,
            "epistemic_type": claim.epistemic_type.value,
            "status": claim.status.value,
            "status_reason": claim.status_reason,
            "statement": claim.statement,
            "evidences": ev_details,
            "upstream_claims": upstream,
            "related_messages": related_msgs,
            "control_records": related_ctrls,
        }

    def trace_decision(self, decision_id: str) -> dict[str, Any]:
        """Reverse-trace a FinalReport decision item all the way back to raw code/log/tool evidences."""
        if not self.final_report:
            raise RuntimeError("当前运行记录尚未生成 FinalReport。")
        target = next((d for d in self.final_report.decisions if d.decision_id == decision_id), None)
        if target is None:
            available = [d.decision_id for d in self.final_report.decisions]
            raise KeyError(f"未找到决策编号 {decision_id}（可用：{available}）")

        return {
            "decision_id": target.decision_id,
            "title": target.title,
            "summary": target.summary,
            "direct_evidences": [
                self.evidences[eid].model_dump()
                for eid in target.evidence_ids
                if eid in self.evidences
            ],
            "supporting_claim_trees": [
                self.trace_claim(cid) for cid in target.supporting_claim_ids if cid in self.claims
            ],
            "rejected_claim_trees": [
                self.trace_claim(cid) for cid in target.rejected_claim_ids if cid in self.claims
            ],
            "unresolved_uncertainties": list(self.final_report.unresolved_uncertainties),
        }
