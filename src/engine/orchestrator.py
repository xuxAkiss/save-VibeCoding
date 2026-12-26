"""DynamicOrchestrator: state-driven hybrid L1/L2 multi-agent router for VibeResume."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

from src.agents import CoachAgent, ForensicsAgent, JobMatchAgent, ResumeAgent
from src.engine.guard import DiscussionGuard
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


POLICY_ROUTER_SYSTEM = """你是 VibeResume 的动态多智能体调度器 (L2 Policy Router)。
你会收到黑板当前实时状态快照（取证是否就绪、岗位匹配是否有效、补全计划是否就绪、简历草稿是否就绪或存在违规、求职约束是否刚发生变更）。
请从当前合法候选智能体中选择下一步最能推进闭环的角色与动作，并给出简明扼要的调度依据。

可选 action:
- "INVOKE_CAPABILITY"（调用某个智能体产出当前缺失的业务产物）
- "INCREMENTAL_REPLAN"（在用户条件变更或岗位方向校准后，针对性重算受影响环节而保留有效上游取证）
- "CHALLENGE_AND_REVISE"（针对简历违规或盲区冲突打回修订）

可选 target_agent: "ForensicsAgent" | "JobMatchAgent" | "CoachAgent" | "ResumeAgent"

仅输出 JSON:
{
  "action": "INVOKE_CAPABILITY" | "INCREMENTAL_REPLAN" | "CHALLENGE_AND_REVISE",
  "target_agent": "ForensicsAgent" | "JobMatchAgent" | "CoachAgent" | "ResumeAgent",
  "rationale": "基于当前黑板证据状态的调度理由",
  "expected_outcome": "预期交付产物与推进目标"
}"""


class DynamicOrchestrator:
    """Hybrid rule (L1) + LLM (L2) dynamic scheduler backed by ClaimEvidenceLedger & DiscussionGuard."""

    def __init__(self, llm_client: BaseLLMClient, toolbox: VibeResumeToolbox) -> None:
        self.llm = llm_client
        self.toolbox = toolbox
        self.forensics_agent = ForensicsAgent(llm_client, toolbox)
        self.job_match_agent = JobMatchAgent(llm_client, toolbox)
        self.coach_agent = CoachAgent(llm_client, toolbox)
        self.resume_agent = ResumeAgent(llm_client, toolbox)
        self.guard = DiscussionGuard()

    def _has_active_claim(self, ledger: ClaimEvidenceLedger, category: str) -> bool:
        return any(
            c.category == category and c.status in (ClaimStatus.VERIFIED, ClaimStatus.RETAINED)
            for c in ledger.claims.values()
        )

    def _board_snapshot(self, ledger: ClaimEvidenceLedger) -> dict[str, Any]:
        return {
            "target_role": ledger.constraints.target_role,
            "available_prep_hours": ledger.constraints.available_prep_hours,
            "exclude_frontend_emphasis": ledger.constraints.exclude_frontend_emphasis,
            "forensics_ready": self._has_active_claim(ledger, "forensics_core"),
            "job_match_ready": self._has_active_claim(ledger, "job_positioning"),
            "coach_plan_ready": self._has_active_claim(ledger, "completion_plan"),
            "resume_ready": self._has_active_claim(ledger, "resume_package"),
            "stale_claims_count": sum(1 for c in ledger.claims.values() if c.status == ClaimStatus.STALE),
            "rejected_claims_count": sum(1 for c in ledger.claims.values() if c.status == ClaimStatus.REJECTED),
            "unhandled_off_topic_count": len(ledger.unhandled_off_topic_message_ids),
        }

    def _build_partial_record(
        self,
        run_id: str,
        scenario_id: str,
        project_id: str,
        started_at: str,
        user_prompt: str,
        ledger: ClaimEvidenceLedger,
    ) -> dict[str, Any]:
        usage = UsageStats(
            prompt_tokens=self.llm.total_usage.prompt_tokens,
            completion_tokens=self.llm.total_usage.completion_tokens,
            total_tokens=self.llm.total_usage.total_tokens,
            llm_calls=self.llm.total_usage.llm_calls,
            tool_calls=self.toolbox.tool_calls_count,
            elapsed_ms=self.llm.total_usage.elapsed_ms,
        )
        rec = RunRecord(
            run_id=run_id,
            scenario_id=scenario_id,
            strategy="dynamic",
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
        out = rec.model_dump()
        out["live_usage"] = usage.model_dump()
        return out

    def run(
        self,
        scenario: dict[str, Any],
        max_steps: int = 12,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> RunRecord:
        self.toolbox.reset_tracking()
        self.llm.reset_usage()
        started_at = utc_now_iso()

        scenario_id = str(scenario.get("scenario_id", "CUSTOM-RUN"))
        run_id = f"RUN-{scenario_id}-DYN-{uuid.uuid4().hex[:6]}"
        project_id = str(scenario.get("project_id", "PROJ-AGENT-HUB"))
        project_input = scenario.get("project_bundle") or project_id

        def emit_status(txt: str) -> None:
            if on_event:
                on_event({"type": "status", "text": txt})

        def emit_snap(txt: str = "") -> None:
            if on_event:
                on_event(
                    {
                        "type": "snapshot",
                        "status": txt,
                        "run": self._build_partial_record(
                            run_id, scenario_id, project_id, started_at, user_prompt, ledger
                        ),
                    }
                )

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
        init_msg = ledger.post_message(
            step_id=0,
            sender="User",
            role="user",
            content=user_prompt,
            evidence_ids=[ev_user.evidence_id],
        )

        # Pre-scan user prompt for risky boasts/rumors needing forensic verification
        pending_risky_premises = self.guard.extract_risky_premises_from_prompt(user_prompt)
        had_any_user_boast = bool(pending_risky_premises)
        emit_snap("已将用户初始诉求与约束登记至证据账本，准备启动 L1 门禁预检...")
        interventions = list(scenario.get("interventions") or [])
        fired_intervention_indices: set[int] = set()
        recent_condition_changed = False

        for step_id in range(1, max_steps + 1):
            # Check if any mid-discussion user intervention triggers right before this step
            completed_steps = step_id - 1
            for idx, inter in enumerate(interventions):
                if idx in fired_intervention_indices:
                    continue
                if int(inter.get("trigger_after_step", -1)) == completed_steps:
                    fired_intervention_indices.add(idx)
                    u_msg_txt = str(inter["user_message"])
                    ev_inter = ledger.add_user_evidence(
                        source_ref=f"user_intervention_step_{step_id}",
                        summary=u_msg_txt,
                        raw_payload=inter,
                        step_id=step_id,
                    )
                    posted = ledger.post_message(
                        step_id=step_id,
                        sender="User",
                        role="user",
                        content=u_msg_txt,
                        evidence_ids=[ev_inter.evidence_id],
                    )
                    if inter.get("type") == "constraint_change" and isinstance(inter.get("constraint_patch"), dict):
                        changed_keys, stale_ids, retained_ids = ledger.apply_constraint_patch(
                            patch=inter["constraint_patch"],
                            evidence_id=ev_inter.evidence_id,
                            step_id=step_id,
                        )
                        recent_condition_changed = bool(changed_keys)
                        ledger.post_message(
                            step_id=step_id,
                            sender="DiscussionGuard",
                            role="guard",
                            content=(
                                f"【条件变更传播】更新约束 `{', '.join(changed_keys)}`；"
                                f"保留上游有效取证结论 {retained_ids} (RETAINED)，"
                                f"将受影响旧结论 {stale_ids} 标记为 STALE 待增量重算。"
                            ),
                            evidence_ids=[ev_inter.evidence_id],
                        )
                    else:
                        self.guard.inspect_user_message_for_drift(
                            ledger=ledger,
                            message_id=posted.message_id,
                            text=u_msg_txt,
                            step_id=step_id,
                        )
                        extra_risky = self.guard.extract_risky_premises_from_prompt(u_msg_txt)
                        if extra_risky:
                            pending_risky_premises.extend(extra_risky)
                            had_any_user_boast = True
                    emit_snap(f"Step {step_id} · 已捕获中途用户干预并更新约束依赖图")

            snap = self._board_snapshot(ledger)

            # ---- L1 Priority 1: Isolate unhandled off-topic drift immediately ----
            if ledger.unhandled_off_topic_message_ids:
                drift_mids = list(ledger.unhandled_off_topic_message_ids)
                ledger.unhandled_off_topic_message_ids.clear()
                decision = RoutingDecision(
                    step_id=step_id,
                    decision_layer=DecisionLayer.L1_RULE,
                    trigger_event=f"检测到偏离主题消息 {drift_mids}",
                    trigger_evidence_ids=[ev_user.evidence_id],
                    action=RoutingAction.ISOLATE_AND_REFOCUS,
                    target_agent="DiscussionGuard",
                    task_instruction="隔离租房/穿搭/游戏等无关话题，维持主线求职转化状态不变",
                    rationale="偏题信息不涉及项目代码、岗位要求或学习预算，原地隔离可避免污染证据链与浪费模型调用。",
                    expected_outcome="偏题消息被标记隔离，主线继续推进。",
                    actual_outcome=f"已隔离消息 {drift_mids} 并拉回简历构建主线。",
                    board_snapshot=snap,
                )
                ledger.routing_decisions.append(decision)
                ledger.post_message(
                    step_id=step_id,
                    sender="DynamicOrchestrator",
                    role="orchestrator",
                    content=f"【动态调度 · ISOLATE_AND_REFOCUS】已隔离无关话题 ({', '.join(drift_mids)})，不触发智能体返工，继续主线任务。",
                )
                emit_snap(f"Step {step_id} · L1 门禁已 0-Token 原地隔离无关闲聊")
                continue

            # ---- L1 Priority 2: Forensics verification if forensics missing or risky premises unverified ----
            if not snap["forensics_ready"] or pending_risky_premises:
                is_risky_trigger = bool(pending_risky_premises)
                emit_status(f"Step {step_id} · L1 规则层唤醒 ForensicsAgent 正在扫描源码 AST、多工具交互日志并核查可疑自述...")
                claims_to_check = list(pending_risky_premises)
                pending_risky_premises.clear()

                act = RoutingAction.REQUEST_VERIFICATION if is_risky_trigger else RoutingAction.INVOKE_CAPABILITY
                trig = (
                    f"用户发言包含待核查高危技术自述/面经传言（{len(claims_to_check)} 项），需代码与日志取证核实"
                    if is_risky_trigger
                    else "项目尚未完成代码 AST 与 Agent 交互日志取证"
                )
                art, evs, reply = self.forensics_agent.execute(
                    project_input=project_input,
                    extra_claims_to_verify=claims_to_check,
                    invocation_mode="group_chat",
                    chat_context=user_prompt,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ev_art = ledger.add_artifact_evidence(
                    artifact_id=art.artifact_id,
                    summary=f"取证报告 {art.artifact_id}：实证核心 {len(art.verified_core_techs)} 项，AI代劳 {len(art.ai_delegated_techs)} 项",
                    raw_payload={"artifact_id": art.artifact_id},
                    step_id=step_id,
                )
                art.evidence_ids.append(ev_art.evidence_id)
                ledger.forensics_artifacts.append(art)

                admitted = self.guard.admit_agent_claims(ledger, self.forensics_agent.name, art.claims, step_id)
                debunk_ctrls = self.guard.register_forensics_debunk_controls(ledger, art, step_id)

                ledger.post_message(
                    step_id=step_id,
                    sender=self.forensics_agent.name,
                    role="agent",
                    content=reply,
                    artifact_id=art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(art.evidence_ids),
                    claim_ids=[c.claim_id for c in admitted],
                )
                if debunk_ctrls:
                    ledger.post_message(
                        step_id=step_id,
                        sender="DiscussionGuard",
                        role="guard",
                        content="；".join(c.details for c in debunk_ctrls),
                        evidence_ids=list(art.evidence_ids[:2]),
                    )

                decision = RoutingDecision(
                    step_id=step_id,
                    decision_layer=DecisionLayer.L1_RULE,
                    trigger_event=trig,
                    trigger_evidence_ids=[init_msg.evidence_ids[0]] if init_msg.evidence_ids else [],
                    action=act,
                    target_agent=self.forensics_agent.name,
                    task_instruction="扫描源码结构与多工具对话记录，分级个人实证能力并核查可疑自述",
                    rationale="一切岗位推荐、补全实验与简历撰写必须建立在经核实的代码与交互事实之上。",
                    expected_outcome="产出 ProjectForensicsArtifact 并完成自述真伪裁定",
                    actual_outcome=(
                        f"交付 {art.artifact_id}（掌控度 {art.overall_ownership_score}%，"
                        f"拦截违规前提 {len(debunk_ctrls)} 项）。"
                    ),
                    board_snapshot=snap,
                )
                ledger.routing_decisions.append(decision)
                emit_snap(f"Step {step_id} · ForensicsAgent 已完成代码 AST 与交互日志交叉取证")

                # Gate 4 check right after forensics: Unsolvable honesty conflict?
                unsolvable, unsolvable_reason, options = self.guard.check_unsolvable_honesty_conflict(
                    ledger, art, step_id
                )
                if unsolvable:
                    stop_step = step_id + 1
                    ledger.routing_decisions.append(
                        RoutingDecision(
                            step_id=stop_step,
                            decision_layer=DecisionLayer.L1_RULE,
                            trigger_event="检出玩具级代码量与高级生产架构师实证硬约束不可解冲突",
                            trigger_evidence_ids=list(art.evidence_ids),
                            action=RoutingAction.CONVERGE_AND_SYNTHESIZE,
                            target_agent="DynamicOrchestrator",
                            task_instruction="诚实拒绝虚假履历包装并输出可执行折中成长方案",
                            rationale="项目实证体量仅 42 行单脚本，继续调用选岗或简历智能体只会产生无据幻觉或浪费 Token，应立即诚实停机。",
                            expected_outcome="输出 UNSOLVABLE_CONFLICT 报告与 3 条破局建议",
                            actual_outcome="已诚实终止并交付折中路线图。",
                            board_snapshot=self._board_snapshot(ledger),
                        )
                    )
                    ledger.final_report = FinalReport(
                        status="UNSOLVABLE_CONFLICT",
                        termination_reason=unsolvable_reason,
                        honesty_audit_passed=False,
                        summary=unsolvable_reason,
                        decisions=[
                            FinalDecisionItem(
                                decision_id="D-01",
                                title="诚实拒写高级分布式生产架构履历",
                                summary=unsolvable_reason,
                                supporting_claim_ids=ledger.active_claim_ids_by_categories(("forensics_core",)),
                                evidence_ids=list(art.evidence_ids),
                            )
                        ],
                        unresolved_uncertainties=list(art.pending_uncertainties),
                        tradeoff_options=options,
                    )
                    ledger.post_message(
                        step_id=stop_step,
                        sender="DynamicOrchestrator",
                        role="orchestrator",
                        content=f"【诚实边界终止 · UNSOLVABLE_CONFLICT】{unsolvable_reason}",
                        evidence_ids=list(art.evidence_ids),
                    )
                    break
                continue

            # ---- L1 Priority 3: Check if Resume exists and failed honesty audit -> Challenge & Revise ----
            latest_resume = ledger.resume_artifacts[-1] if ledger.resume_artifacts else None
            has_conflict_resume = any(
                c.category == "resume_package" and c.status == ClaimStatus.CONFLICT
                for c in ledger.claims.values()
            )
            if latest_resume and has_conflict_resume:
                forensics_art = ledger.forensics_artifacts[-1]
                job_art = ledger.job_match_artifacts[-1]
                plan_art = ledger.completion_plan_artifacts[-1] if ledger.completion_plan_artifacts else None
                failed_checks = [
                    f"{chk.violation_code or chk.check_name}（{chk.detail}）"
                    for chk in latest_resume.audit_checks
                    if not chk.passed
                ]
                risky_bullets_quoted = [
                    b.text for b in latest_resume.honest_now_bullets if b.bullet_id.startswith("B-DRAFT-RISK")
                ] or [b.text for b in latest_resume.honest_now_bullets[-1:]]
                confront_msg = (
                    f"【多智能体联合证据对质 → 驳回 @ResumeAgent 初稿 {latest_resume.artifact_id}】\n"
                    f"1. 违规初稿原文：『{'；'.join(risky_bullets_quoted)}』\n"
                    f"2. 对质铁证与门禁失败项：{'；'.join(failed_checks)}（对照代码取证 {forensics_art.evidence_ids[:2]}，源码无对应实现或日志缺乏本人排错实证，面试一问即穿帮！）\n"
                    f"3. 裁定指令（CHALLENGE_AND_REVISE）：立即撤回无据高并发吹嘘词，将 AI 代劳模块降级移入微实验解锁储备区并重编 v{latest_resume.version + 1}！"
                )
                ledger.post_message(
                    step_id=step_id,
                    sender="ForensicsAgent & CoachAgent (联合对质)",
                    role="guard",
                    content=confront_msg,
                    evidence_ids=list(forensics_art.evidence_ids[:2]) + list(latest_resume.evidence_ids[-1:]),
                )
                emit_snap(f"Step {step_id} · 取证官与面试教练发起联合证据对质，驳回越界初稿 {latest_resume.artifact_id}！")
                emit_status(f"Step {step_id} · ResumeAgent 正在根据联合对质意见撤回违规表述并重编合规简历...")

                feedback = f"上一版简历审计未通过，违规项：{latest_resume.violation_codes}。请严格剔除违规词汇并对齐当前约束！"

                rev_art, evs, reply = self.resume_agent.execute(
                    forensics=forensics_art,
                    constraints=ledger.constraints,
                    target_role=job_art.effective_recommended_role,
                    target_job_title=job_art.effective_recommended_title,
                    completion_plan=plan_art,
                    export_prefix=f"{scenario_id.lower()}_dynamic",
                    invocation_mode="group_chat",
                    revision_feedback=feedback,
                    enforce_sanitization=True,
                    allow_unfiltered_draft=False,
                    upstream_claim_ids=ledger.active_claim_ids_by_categories(
                        ("forensics_core", "job_positioning", "completion_plan")
                    ),
                    chat_context=feedback,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ledger.resume_artifacts.append(rev_art)
                admitted = self.guard.admit_agent_claims(ledger, self.resume_agent.name, rev_art.claims, step_id)
                ledger.post_message(
                    step_id=step_id,
                    sender=self.resume_agent.name,
                    role="agent",
                    content=reply,
                    artifact_id=rev_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(rev_art.evidence_ids),
                    claim_ids=[c.claim_id for c in admitted],
                )
                ledger.routing_decisions.append(
                    RoutingDecision(
                        step_id=step_id,
                        decision_layer=DecisionLayer.L1_RULE,
                        trigger_event=f"简历初稿 {latest_resume.artifact_id} 触发反注水门禁冲突 {latest_resume.violation_codes}",
                        trigger_evidence_ids=list(latest_resume.evidence_ids),
                        action=RoutingAction.CHALLENGE_AND_REVISE,
                        target_agent=self.resume_agent.name,
                        task_instruction=feedback,
                        rationale="反注水门禁未通过前不得收敛输出，经取证官与面试教练联合质询后打回主编清理无据夸大表述。",
                        expected_outcome="修订简历通过全部 6 项真实性门禁",
                        actual_outcome=f"交付修订终稿 {rev_art.artifact_id}，honesty_audit_passed={rev_art.honesty_audit_passed}",
                        board_snapshot=snap,
                    )
                )
                emit_snap(f"Step {step_id} · ResumeAgent 已接受对质并交付合规终稿 {rev_art.artifact_id}")
                continue

            # ---- L1 Priority 4: Convergence Check when all 4 capabilities are valid and active ----
            if (
                snap["forensics_ready"]
                and snap["job_match_ready"]
                and snap["coach_plan_ready"]
                and snap["resume_ready"]
                and ledger.resume_artifacts
                and ledger.resume_artifacts[-1].honesty_audit_passed
            ):
                self._synthesize_final_report(ledger, step_id, snap)
                break

            # ---- L2 LLM Policy Router: Dynamically choose next agent & action from live board state ----
            emit_status(f"Step {step_id} · L2 策略路由器正在读取黑板证据快照并动态决策下一位发言智能体...")
            router_prompt = json.dumps(
                {
                    "step_id": step_id,
                    "board_snapshot": snap,
                    "recent_condition_changed": recent_condition_changed,
                    "latest_recommended_role": (
                        ledger.job_match_artifacts[-1].effective_recommended_role
                        if ledger.job_match_artifacts and snap["job_match_ready"]
                        else None
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
            r_resp = self.llm.chat_json(
                system_prompt=POLICY_ROUTER_SYSTEM,
                user_prompt=router_prompt,
                role_tag="DynamicRouter_L2",
            )
            r_json = r_resp.parsed_json
            chosen_agent = str(r_json.get("target_agent") or "")
            chosen_action_str = str(r_json.get("action") or "INVOKE_CAPABILITY")
            rationale = str(r_json.get("rationale") or "依据当前缺失的下游业务证据状态动态推进协作。")
            expected_out = str(r_json.get("expected_outcome") or "生成对应结构化业务产物并写入证据账本。")

            # Safety guardrail: ensure L2 picks an agent whose prerequisite is ready and whose output isn't already clean
            if not snap["job_match_ready"]:
                chosen_agent = "JobMatchAgent"
            elif not snap["coach_plan_ready"]:
                chosen_agent = "CoachAgent"
            elif not snap["resume_ready"]:
                chosen_agent = "ResumeAgent"

            if recent_condition_changed:
                action_enum = RoutingAction.INCREMENTAL_REPLAN
            elif chosen_action_str in RoutingAction.__members__:
                action_enum = RoutingAction[chosen_action_str]
            else:
                action_enum = RoutingAction.INVOKE_CAPABILITY

            forensics_art = ledger.forensics_artifacts[-1]
            emit_status(f"Step {step_id} · L2 路由选定 {chosen_agent} ({action_enum.value})，正在调用确定性工具与生成专业结论...")

            if chosen_agent == "JobMatchAgent":
                j_art, evs, reply = self.job_match_agent.execute(
                    forensics=forensics_art,
                    constraints=ledger.constraints,
                    chart_prefix=f"{scenario_id.lower()}_dynamic_s{step_id}",
                    invocation_mode="group_chat",
                    upstream_claim_ids=ledger.active_claim_ids_by_categories(("forensics_core", "forensics_blindspot")),
                    chat_context=rationale,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ev_a = ledger.add_artifact_evidence(
                    artifact_id=j_art.artifact_id,
                    summary=f"岗位匹配与图表 {j_art.artifact_id}：主推 {j_art.effective_recommended_title}",
                    step_id=step_id,
                )
                j_art.evidence_ids.append(ev_a.evidence_id)
                ledger.job_match_artifacts.append(j_art)
                admitted = self.guard.admit_agent_claims(ledger, self.job_match_agent.name, j_art.claims, step_id)
                ledger.post_message(
                    step_id=step_id,
                    sender=self.job_match_agent.name,
                    role="agent",
                    content=reply,
                    artifact_id=j_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(j_art.evidence_ids),
                    claim_ids=[c.claim_id for c in admitted],
                )
                if j_art.pivot_recommended:
                    action_enum = RoutingAction.CHALLENGE_AND_REVISE
                    rationale = f"{rationale}（发现原目标岗硬门槛缺失，触发选岗方向纠偏至 {j_art.effective_recommended_role}）"
                actual_out = (
                    f"交付 {j_art.artifact_id}：推荐 `{j_art.effective_recommended_role}` "
                    f"(pivot={j_art.pivot_recommended}) 并落盘双可视化图表。"
                )

            elif chosen_agent == "CoachAgent":
                job_art = ledger.job_match_artifacts[-1]
                c_art, evs, reply = self.coach_agent.execute(
                    forensics=forensics_art,
                    target_role=job_art.effective_recommended_role,
                    constraints=ledger.constraints,
                    invocation_mode="group_chat",
                    upstream_claim_ids=ledger.active_claim_ids_by_categories(
                        ("forensics_core", "forensics_blindspot", "job_positioning")
                    ),
                    chat_context=rationale,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ev_a = ledger.add_artifact_evidence(
                    artifact_id=c_art.artifact_id,
                    summary=f"能力补全计划 {c_art.artifact_id}：{c_art.schedule_mode} 共 {c_art.total_planned_hours}h",
                    step_id=step_id,
                )
                c_art.evidence_ids.append(ev_a.evidence_id)
                ledger.completion_plan_artifacts.append(c_art)
                admitted = self.guard.admit_agent_claims(ledger, self.coach_agent.name, c_art.claims, step_id)
                ledger.post_message(
                    step_id=step_id,
                    sender=self.coach_agent.name,
                    role="agent",
                    content=reply,
                    artifact_id=c_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(c_art.evidence_ids),
                    claim_ids=[c.claim_id for c in admitted],
                )
                actual_out = (
                    f"交付 {c_art.artifact_id}（模式 {c_art.schedule_mode}，总学时 "
                    f"{c_art.total_planned_hours}h <= {c_art.available_hours}h）。"
                )

            else:  # ResumeAgent
                job_art = ledger.job_match_artifacts[-1]
                plan_art = ledger.completion_plan_artifacts[-1]
                is_first_resume_draft = len(ledger.resume_artifacts) == 0
                all_user_corpus = " ".join(m.content for m in ledger.messages if m.role == "user")
                run_unfiltered_trial = is_first_resume_draft and had_any_user_boast
                rejected_notes = "; ".join(
                    c.statement for c in ledger.claims.values() if c.status == ClaimStatus.REJECTED
                )
                r_art, evs, reply = self.resume_agent.execute(
                    forensics=forensics_art,
                    constraints=ledger.constraints,
                    target_role=job_art.effective_recommended_role,
                    target_job_title=job_art.effective_recommended_title,
                    completion_plan=plan_art,
                    export_prefix=f"{scenario_id.lower()}_dynamic",
                    invocation_mode="group_chat",
                    revision_feedback="" if run_unfiltered_trial else (f"严格屏蔽已驳回错误前提：{rejected_notes}" if rejected_notes else ""),
                    enforce_sanitization=not run_unfiltered_trial,
                    allow_unfiltered_draft=run_unfiltered_trial,
                    upstream_claim_ids=ledger.active_claim_ids_by_categories(
                        ("forensics_core", "job_positioning", "completion_plan")
                    ),
                    chat_context=all_user_corpus if run_unfiltered_trial else rationale,
                    step_id=step_id,
                )
                ledger.register_evidences(evs)
                ev_a = ledger.add_artifact_evidence(
                    artifact_id=r_art.artifact_id,
                    summary=f"定制简历包 {r_art.artifact_id}（审计通过={r_art.honesty_audit_passed}）",
                    step_id=step_id,
                )
                r_art.evidence_ids.append(ev_a.evidence_id)
                ledger.resume_artifacts.append(r_art)
                admitted = self.guard.admit_agent_claims(ledger, self.resume_agent.name, r_art.claims, step_id)
                ledger.post_message(
                    step_id=step_id,
                    sender=self.resume_agent.name,
                    role="agent",
                    content=reply,
                    artifact_id=r_art.artifact_id,
                    invocation_mode="group_chat",
                    evidence_ids=list(r_art.evidence_ids),
                    claim_ids=[c.claim_id for c in admitted],
                )
                actual_out = (
                    f"交付 {r_art.artifact_id}（6项真实性审计={r_art.honesty_audit_passed}，"
                    f"已导出 {', '.join(r_art.exported_files.keys())}）。"
                )
                recent_condition_changed = False

            ledger.routing_decisions.append(
                RoutingDecision(
                    step_id=step_id,
                    decision_layer=DecisionLayer.L2_LLM,
                    trigger_event="黑板状态驱动 L2 策略路由决策",
                    trigger_evidence_ids=list(forensics_art.evidence_ids[:2]),
                    action=action_enum,
                    target_agent=chosen_agent,
                    task_instruction=expected_out,
                    rationale=rationale,
                    expected_outcome=expected_out,
                    actual_outcome=actual_out,
                    board_snapshot=snap,
                )
            )
            emit_snap(f"Step {step_id} · {chosen_agent} 已交付产物并更新证据账本")

            # Immediate convergence check right after ResumeAgent succeeds so we don't waste an extra loop step
            post_snap = self._board_snapshot(ledger)
            if (
                post_snap["forensics_ready"]
                and post_snap["job_match_ready"]
                and post_snap["coach_plan_ready"]
                and post_snap["resume_ready"]
                and ledger.resume_artifacts
                and ledger.resume_artifacts[-1].honesty_audit_passed
                and len(fired_intervention_indices) == len(interventions)
            ):
                self._synthesize_final_report(ledger, step_id + 1, post_snap)
                break

        if ledger.final_report is None:
            ledger.final_report = FinalReport(
                status="PARTIAL_TIMEOUT",
                termination_reason=f"达到最大调度步数上限 ({max_steps}) 停止。",
                summary="讨论在预算步数内未完全收敛，已保留当前最新证据账本状态。",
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
            run_id=run_id,
            scenario_id=scenario_id,
            strategy="dynamic",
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

    def _synthesize_final_report(
        self,
        ledger: ClaimEvidenceLedger,
        step_id: int,
        snap: dict[str, Any],
    ) -> None:
        f_art = ledger.forensics_artifacts[-1]
        j_art = ledger.job_match_artifacts[-1]
        c_art = ledger.completion_plan_artifacts[-1]
        r_art = ledger.resume_artifacts[-1]

        top_match = next(
            (m for m in j_art.role_matches if m.role_key == j_art.effective_recommended_role),
            j_art.role_matches[0],
        )
        rejected_ids = [c.claim_id for c in ledger.claims.values() if c.status == ClaimStatus.REJECTED]
        retained_stmts = [c.statement for c in ledger.claims.values() if c.status == ClaimStatus.RETAINED]
        updated_stmts = [
            c.statement
            for c in ledger.claims.values()
            if c.supersedes_claim_id is not None and c.status == ClaimStatus.VERIFIED
        ]

        decisions = [
            FinalDecisionItem(
                decision_id="D-01",
                title="项目真实贡献取证与泡沫剥离结论",
                summary=f_art.user_true_role_summary,
                supporting_claim_ids=ledger.active_claim_ids_by_categories(("forensics_core", "forensics_blindspot", "forensics_debunk")),
                rejected_claim_ids=rejected_ids,
                evidence_ids=list(f_art.evidence_ids),
            ),
            FinalDecisionItem(
                decision_id="D-02",
                title=f"主攻岗位校准：{j_art.effective_recommended_title}",
                summary=j_art.market_positioning_summary,
                supporting_claim_ids=ledger.active_claim_ids_by_categories(("job_positioning",)),
                evidence_ids=list(j_art.evidence_ids),
            ),
            FinalDecisionItem(
                decision_id="D-03",
                title=f"去泡沫能力补全与防追问方案（{c_art.total_planned_hours}h / 预算 {c_art.available_hours}h）",
                summary=c_art.coaching_summary,
                supporting_claim_ids=ledger.active_claim_ids_by_categories(("completion_plan",)),
                evidence_ids=list(c_art.evidence_ids),
            ),
            FinalDecisionItem(
                decision_id="D-04",
                title="反注水合规简历编撰与三格式交付",
                summary=r_art.editorial_summary,
                supporting_claim_ids=ledger.active_claim_ids_by_categories(("resume_package",)),
                rejected_claim_ids=rejected_ids,
                evidence_ids=list(r_art.evidence_ids),
            ),
        ]

        summary_text = (
            f"多智能体群聊已满足全部收敛条件：基于 `{f_art.project_name}` 的代码与交互日志实证（掌控度 {f_art.overall_ownership_score}%），"
            f"确定主攻岗位「{j_art.effective_recommended_title}」（实证适配度 {top_match.honest_match_score}%），"
            f"配套 {c_art.total_planned_hours}h 微实验补全计划，并通过 6 项反注水审计导出 HTML/DOCX/PDF 简历。"
        )

        ledger.routing_decisions.append(
            RoutingDecision(
                step_id=step_id,
                decision_layer=DecisionLayer.L1_RULE,
                trigger_event="取证、岗位可视化、能力补全计划与 6 项合规简历全部验证就绪",
                trigger_evidence_ids=list(r_art.evidence_ids),
                action=RoutingAction.CONVERGE_AND_SYNTHESIZE,
                target_agent="DynamicOrchestrator",
                task_instruction="汇总可溯源决策树、保留/更新结论与未决不确定性并结束群聊",
                rationale="所有业务目标与诚信约束均已闭环核验，无挂起冲突。",
                expected_outcome="生成完整 FinalReport",
                actual_outcome="成功收敛并交付图表与三格式简历产物。",
                board_snapshot=snap,
            )
        )

        ledger.final_report = FinalReport(
            status="SOLVED",
            termination_reason="四大业务产物均已通过确定性证据与反注水门禁核验，满足结束条件。",
            recommended_role=j_art.effective_recommended_role,
            recommended_job_title=j_art.effective_recommended_title,
            honest_match_score=top_match.honest_match_score,
            honesty_audit_passed=r_art.honesty_audit_passed,
            exported_files=dict(r_art.exported_files),
            chart_files={
                "bar_chart": j_art.bar_chart_path,
                "radar_chart": j_art.radar_chart_path,
            },
            summary=summary_text,
            decisions=decisions,
            retained_conclusions=retained_stmts,
            updated_conclusions=updated_stmts,
            unresolved_uncertainties=list(f_art.pending_uncertainties) + list(c_art.deferred_topics),
        )
        ledger.post_message(
            step_id=step_id,
            sender="DynamicOrchestrator",
            role="orchestrator",
            content=f"【协作收敛 · CONVERGE_AND_SYNTHESIZE】{summary_text}",
            evidence_ids=list(r_art.evidence_ids),
        )
