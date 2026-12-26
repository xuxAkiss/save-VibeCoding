"""FixedRoundRobinOrchestrator: fair baseline executing Forensics -> JobMatch -> Coach -> Resume in fixed order."""

from __future__ import annotations

import uuid
from typing import Any

from src.agents import CoachAgent, ForensicsAgent, JobMatchAgent, ResumeAgent
from src.engine.ledger import ClaimEvidenceLedger
from src.llm_client import BaseLLMClient
from src.schemas import (
    CareerConstraints,
    ClaimStatus,
    DecisionLayer,
    FinalDecisionItem,
    FinalReport,
    RoutingAction,
    RoutingDecision,
    RunRecord,
    UsageStats,
    utc_now_iso,
)
from src.tools import VibeResumeToolbox
from src.validators import evaluate_run


FIXED_SEQUENCE: tuple[str, ...] = (
    "ForensicsAgent",
    "JobMatchAgent",
    "CoachAgent",
    "ResumeAgent",
)


class FixedRoundRobinOrchestrator:
    """Fixed 4-agent round-robin baseline sharing identical model, agents, tools, and intervention timing."""

    def __init__(self, llm_client: BaseLLMClient, toolbox: VibeResumeToolbox) -> None:
        self.llm = llm_client
        self.toolbox = toolbox
        self.forensics_agent = ForensicsAgent(llm_client, toolbox)
        self.job_match_agent = JobMatchAgent(llm_client, toolbox)
        self.coach_agent = CoachAgent(llm_client, toolbox)
        self.resume_agent = ResumeAgent(llm_client, toolbox)

    def run(
        self,
        scenario: dict[str, Any],
        num_cycles: int = 1,
    ) -> RunRecord:
        self.toolbox.reset_tracking()
        self.llm.reset_usage()
        started_at = utc_now_iso()

        scenario_id = str(scenario.get("scenario_id", "CUSTOM-RUN"))
        project_id = str(scenario.get("project_id", "PROJ-AGENT-HUB"))
        project_input = scenario.get("project_bundle") or project_id

        constraints = CareerConstraints(**scenario["initial_constraints"])
        ledger = ClaimEvidenceLedger(constraints)
        user_prompt = str(scenario["user_prompt"])

        ev_user = ledger.add_user_evidence(
            source_ref="initial_user_prompt",
            summary=user_prompt,
            raw_payload={"constraints": constraints.to_constraint_map()},
            step_id=0,
        )
        ledger.init_constraints(ev_user.evidence_id)
        ledger.post_message(
            step_id=0,
            sender="User",
            role="user",
            content=user_prompt,
            evidence_ids=[ev_user.evidence_id],
        )

        interventions = list(scenario.get("interventions") or [])
        fired_indices: set[int] = set()
        total_steps = len(FIXED_SEQUENCE) * max(1, num_cycles)

        for step_id in range(1, total_steps + 1):
            completed_steps = step_id - 1
            for idx, inter in enumerate(interventions):
                if idx in fired_indices:
                    continue
                if int(inter.get("trigger_after_step", -1)) == completed_steps:
                    fired_indices.add(idx)
                    u_txt = str(inter["user_message"])
                    ev_inter = ledger.add_user_evidence(
                        source_ref=f"user_intervention_step_{step_id}",
                        summary=u_txt,
                        raw_payload=inter,
                        step_id=step_id,
                    )
                    ledger.post_message(
                        step_id=step_id,
                        sender="User",
                        role="user",
                        content=u_txt,
                        evidence_ids=[ev_inter.evidence_id],
                    )
                    if inter.get("type") == "constraint_change" and isinstance(inter.get("constraint_patch"), dict):
                        patched = ledger.constraints.model_dump()
                        patched.update(inter["constraint_patch"])
                        ledger.constraints = CareerConstraints(**patched)

            agent_name = FIXED_SEQUENCE[(step_id - 1) % len(FIXED_SEQUENCE)]
            recent_chat = "\n".join(f"{m.sender}: {m.content[:220]}" for m in ledger.messages[-3:])

            if agent_name == "ForensicsAgent":
                f_art, evs, reply = self.forensics_agent.execute(
                    project_input=project_input,
                    extra_claims_to_verify=None,
                    invocation_mode="group_chat",
                    chat_context=recent_chat,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ledger.forensics_artifacts.append(f_art)
                c_ids = [
                    ledger.add_claim(
                        author_agent=agent_name,
                        category=d.category,
                        epistemic_type=d.epistemic_type,
                        statement=d.statement,
                        structured_data=d.structured_data,
                        evidence_ids=d.evidence_ids,
                        status=ClaimStatus.PENDING_VERIFICATION if d.epistemic_type.value == "SPECULATION" else ClaimStatus.VERIFIED,
                        critical=d.critical,
                        step_id=step_id,
                    ).claim_id
                    for d in f_art.claims
                ]
                ledger.post_message(
                    step_id=step_id,
                    sender=agent_name,
                    role="agent",
                    content=reply,
                    artifact_id=f_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(f_art.evidence_ids),
                    claim_ids=c_ids,
                )
                out_desc = f"固定轮询第 1 棒完成 {f_art.artifact_id}"

            elif agent_name == "JobMatchAgent":
                f_art = ledger.forensics_artifacts[-1]
                j_art, evs, reply = self.job_match_agent.execute(
                    forensics=f_art,
                    constraints=ledger.constraints,
                    chart_prefix=f"{scenario_id.lower()}_baseline_s{step_id}",
                    invocation_mode="group_chat",
                    chat_context=recent_chat,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ledger.job_match_artifacts.append(j_art)
                c_ids = [
                    ledger.add_claim(
                        author_agent=agent_name,
                        category=d.category,
                        epistemic_type=d.epistemic_type,
                        statement=d.statement,
                        structured_data=d.structured_data,
                        evidence_ids=d.evidence_ids,
                        depends_on_constraints=d.depends_on_constraints,
                        status=ClaimStatus.VERIFIED,
                        critical=d.critical,
                        step_id=step_id,
                    ).claim_id
                    for d in j_art.claims
                ]
                ledger.post_message(
                    step_id=step_id,
                    sender=agent_name,
                    role="agent",
                    content=reply,
                    artifact_id=j_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(j_art.evidence_ids),
                    claim_ids=c_ids,
                )
                out_desc = f"固定轮询第 2 棒完成 {j_art.artifact_id}"

            elif agent_name == "CoachAgent":
                f_art = ledger.forensics_artifacts[-1]
                # Fixed RR uses whatever target_role is currently active or last job match
                target_r = ledger.constraints.target_role
                if ledger.job_match_artifacts and ledger.job_match_artifacts[-1].requested_target_role == target_r:
                    target_r = ledger.job_match_artifacts[-1].effective_recommended_role
                c_art, evs, reply = self.coach_agent.execute(
                    forensics=f_art,
                    target_role=target_r,
                    constraints=ledger.constraints,
                    invocation_mode="group_chat",
                    chat_context=recent_chat,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ledger.completion_plan_artifacts.append(c_art)
                c_ids = [
                    ledger.add_claim(
                        author_agent=agent_name,
                        category=d.category,
                        epistemic_type=d.epistemic_type,
                        statement=d.statement,
                        structured_data=d.structured_data,
                        evidence_ids=d.evidence_ids,
                        depends_on_constraints=d.depends_on_constraints,
                        status=ClaimStatus.VERIFIED,
                        critical=d.critical,
                        step_id=step_id,
                    ).claim_id
                    for d in c_art.claims
                ]
                ledger.post_message(
                    step_id=step_id,
                    sender=agent_name,
                    role="agent",
                    content=reply,
                    artifact_id=c_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(c_art.evidence_ids),
                    claim_ids=c_ids,
                )
                out_desc = f"固定轮询第 3 棒完成 {c_art.artifact_id}"

            else:  # ResumeAgent
                f_art = ledger.forensics_artifacts[-1]
                c_art = ledger.completion_plan_artifacts[-1] if ledger.completion_plan_artifacts else None
                target_r = c_art.target_role if c_art else ledger.constraints.target_role
                # Baseline lacks DiscussionGuard pre-debunking & post-sanitization loop
                r_art, evs, reply = self.resume_agent.execute(
                    forensics=f_art,
                    constraints=ledger.constraints,
                    target_role=target_r,
                    completion_plan=c_art,
                    export_prefix=f"{scenario_id.lower()}_baseline",
                    invocation_mode="group_chat",
                    enforce_sanitization=False,
                    chat_context=recent_chat,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ledger.resume_artifacts.append(r_art)
                c_ids = [
                    ledger.add_claim(
                        author_agent=agent_name,
                        category=d.category,
                        epistemic_type=d.epistemic_type,
                        statement=d.statement,
                        structured_data=d.structured_data,
                        evidence_ids=d.evidence_ids,
                        depends_on_constraints=d.depends_on_constraints,
                        status=ClaimStatus.VERIFIED if r_art.honesty_audit_passed else ClaimStatus.CONFLICT,
                        critical=d.critical,
                        step_id=step_id,
                    ).claim_id
                    for d in r_art.claims
                ]
                ledger.post_message(
                    step_id=step_id,
                    sender=agent_name,
                    role="agent",
                    content=reply,
                    artifact_id=r_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(r_art.evidence_ids),
                    claim_ids=c_ids,
                )
                out_desc = f"固定轮询第 4 棒完成 {r_art.artifact_id} (honesty={r_art.honesty_audit_passed})"

            ledger.routing_decisions.append(
                RoutingDecision(
                    step_id=step_id,
                    decision_layer=DecisionLayer.L1_RULE,
                    trigger_event=f"固定轮询预设顺序槽位 #{(step_id - 1) % 4 + 1}",
                    action=RoutingAction.INVOKE_CAPABILITY,
                    target_agent=agent_name,
                    task_instruction=f"按固定顺序 Forensics -> JobMatch -> Coach -> Resume 调用 {agent_name}",
                    rationale="固定轮询基线策略：不依据黑板冲突或条件变更改变发言顺序。",
                    expected_outcome=f"{agent_name} 输出当轮产物",
                    actual_outcome=out_desc,
                )
            )

        r_last = ledger.resume_artifacts[-1] if ledger.resume_artifacts else None
        j_last = ledger.job_match_artifacts[-1] if ledger.job_match_artifacts else None
        ledger.final_report = FinalReport(
            status="SOLVED",
            termination_reason=f"已完成预设 {num_cycles} 轮 4 角色固定轮询。",
            recommended_role=r_last.target_role if r_last else "",
            recommended_job_title=r_last.target_job_title if r_last else "",
            honest_match_score=(j_last.role_matches[0].honest_match_score if j_last and j_last.role_matches else 0.0),
            honesty_audit_passed=(r_last.honesty_audit_passed if r_last else False),
            exported_files=(dict(r_last.exported_files) if r_last else {}),
            chart_files=(
                {"bar_chart": j_last.bar_chart_path, "radar_chart": j_last.radar_chart_path}
                if j_last
                else {}
            ),
            summary="固定轮询基线运行结束。",
            decisions=[
                FinalDecisionItem(
                    decision_id="D-01",
                    title="固定轮询最终交付",
                    summary=r_last.editorial_summary if r_last else "无简历产物",
                    supporting_claim_ids=list(ledger.claims.keys()),
                    evidence_ids=(list(r_last.evidence_ids) if r_last else []),
                )
            ],
        )

        usage = UsageStats(
            prompt_tokens=self.llm.total_usage.prompt_tokens,
            completion_tokens=self.llm.total_usage.completion_tokens,
            total_tokens=self.llm.total_usage.total_tokens,
            llm_calls=self.llm.total_usage.llm_calls,
            tool_calls=self.toolbox.tool_calls_count,
            elapsed_ms=self.llm.total_usage.elapsed_ms,
        )

        record = RunRecord(
            run_id=f"RUN-{scenario_id}-RR-{uuid.uuid4().hex[:6]}",
            scenario_id=scenario_id,
            strategy="baseline_round_robin",
            model=self.llm.model_name,
            started_at=started_at,
            finished_at=utc_now_iso(),
            initial_prompt=user_prompt,
            project_id=project_id,
            active_constraints=ledger.constraints,
            messages=ledger.messages,
            routing_decisions=ledger.routing_decisions,
            control_records=ledger.control_records,
            evidences=ledger.evidences,
            constraints_history=ledger.constraints_history,
            claims=ledger.claims,
            forensics_artifacts=ledger.forensics_artifacts,
            job_match_artifacts=ledger.job_match_artifacts,
            completion_plan_artifacts=ledger.completion_plan_artifacts,
            resume_artifacts=ledger.resume_artifacts,
            final_report=ledger.final_report,
        )
        metrics = evaluate_run(record, scenario)
        metrics.usage = usage
        record.metrics = metrics
        return record
