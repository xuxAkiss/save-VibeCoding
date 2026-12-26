"""Interactive conversational session handler for project-scoped group chat, @agent calls, and incremental follow-ups."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Any

from src.agents import CoachAgent, ForensicsAgent, JobMatchAgent, ResumeAgent
from src.engine.guard import DiscussionGuard
from src.engine.ledger import ClaimEvidenceLedger
from src.engine.orchestrator import DynamicOrchestrator
from src.llm_client import BaseLLMClient
from src.schemas import (
    CareerConstraints,
    ChatMessage,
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


ROLE_ALIASES: list[tuple[str, list[str]]] = [
    ("python_backend", ["python后端", "python 后端", "后端研发", "后端开发", "服务端开发", "后端岗", "python_backend"]),
    ("ai_agent_engineer", ["ai agent", "智能体开发", "agent应用", "agent开发", "大模型应用", "ai应用", "ai_agent_engineer"]),
    ("fullstack_web", ["全栈", "前端", "web开发", "fullstack", "fullstack_web"]),
    ("data_engineer", ["数据工程", "数据分析", "etl", "数据开发", "data_engineer"]),
    ("qa_dev", ["测试开发", "测开", "质量保障", "自动化测试", "qa_dev"]),
    ("llm_algorithm", ["大模型算法", "算法工程师", "预训练", "微调方向", "算法岗", "llm_algorithm"]),
]

DIRECTED_AGENT_PREFIXES: dict[str, tuple[str, ...]] = {
    "forensics": ("@forensicsagent", "@forensics", "@取证官", "@项目取证官", "@agent1"),
    "jobmatch": ("@jobmatchagent", "@jobmatch", "@选岗分析师", "@岗位分析师", "@岗位匹配", "@agent2"),
    "coach": ("@coachagent", "@coach", "@面试教练", "@补全教练", "@教练", "@agent3"),
    "resume": ("@resumeagent", "@resume", "@简历主编", "@简历官", "@主编", "@agent4"),
}


def detect_directed_agent(message_text: str, explicit_target: str = "") -> str | None:
    """Detect whether a chat message is a directional single-agent call (`@面试教练 ...`)."""
    exp = explicit_target.strip().lower()
    if exp in ("forensics", "jobmatch", "coach", "resume"):
        return exp
    lower = message_text.strip().lower()
    for key, prefixes in DIRECTED_AGENT_PREFIXES.items():
        if any(lower.startswith(p) or f" {p}" in lower for p in prefixes):
            return key
    return None


def parse_natural_constraint_patch(text: str, current: CareerConstraints) -> dict[str, Any]:
    """Extract constraint updates (target_role, prep_days, hours_per_day, frontend exclusion) from natural Chinese text."""
    lower = text.lower()
    patch: dict[str, Any] = {}

    for role_key, patterns in ROLE_ALIASES:
        if any(p in lower for p in patterns):
            # Avoid mistaking "不要写前端/剔除前端" as wanting a frontend role!
            if role_key == "fullstack_web" and any(
                neg in lower for neg in ("不要前端", "不要写前端", "剔除前端", "弱化前端", "删掉前端", "不提前端", "别写前端")
            ):
                continue
            if role_key != current.target_role:
                patch["target_role"] = role_key
            break

    # Extract prep days: e.g. "明天急面" -> 1 day, "只剩 2 天" / "准备 7 天" / "两周"
    if any(k in lower for k in ("明天急面", "明天下午", "次日急面", "今晚突击", "明天就要面")):
        patch["prep_days"] = 1
    elif "两周" in lower or "两个星期" in lower:
        patch["prep_days"] = 14
    elif "一周" in lower or "一个星期" in lower:
        patch["prep_days"] = 7
    else:
        m_days = re.search(r"(\d{1,2})\s*天", lower)
        if m_days:
            patch["prep_days"] = max(1, min(60, int(m_days.group(1))))

    # Extract hours: e.g. "只剩 3.5 小时" / "每天 3 小时" / "只有 2 小时"
    m_hours = re.search(r"(\d+(?:\.\d+)?)\s*(?:个)?(?:小时|h\b)", lower)
    if m_hours:
        h_val = max(0.5, min(16.0, float(m_hours.group(1))))
        # If user said "总共只有 3 小时 / 明天急面只有 3.5 小时", set prep_days=1, hours_per_day=h_val
        if any(k in lower for k in ("只剩", "总共", "只有", "今晚", "明天")):
            patch.setdefault("prep_days", 1)
        patch["hours_per_day"] = h_val

    if any(neg in lower for neg in ("不要前端", "不要写前端", "剔除前端", "弱化前端", "删掉前端", "不提前端", "别写前端")):
        patch["exclude_frontend_emphasis"] = True
    elif any(pos in lower for pos in ("保留前端", "加上前端", "恢复前端")):
        patch["exclude_frontend_emphasis"] = False

    if any(sr in lower for sr in ("高级分布式架构师", "高级系统架构师", "十年架构师", "百万并发生产主程")):
        patch["require_senior_production_proof"] = True

    return patch


def handle_project_chat_turn(
    llm: BaseLLMClient,
    toolbox: VibeResumeToolbox,
    project_bundle_dict: dict[str, Any],
    user_message: str,
    base_constraints_dict: dict[str, Any],
    existing_run_dict: dict[str, Any] | None = None,
    directed_target: str = "",
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> RunRecord:
    """Process one conversational turn in a project's workspace:
    - `@Agent` directional call -> runs ONLY that single agent without waking other roles;
    - First group-chat turn -> starts full DynamicOrchestrator collaboration on the project;
    - Follow-up turn on existing run -> isolates off-topic, debunks false premises, or incrementally replans STALE nodes while keeping forensics RETAINED!
    """
    bundle = toolbox.resolve_project_bundle(project_bundle_dict)
    constraints = CareerConstraints(**base_constraints_dict)

    # Apply any natural-language preferences mentioned in initial turn
    nl_patch = parse_natural_constraint_patch(user_message, constraints)

    target_single = detect_directed_agent(user_message, directed_target)

    def emit_status(txt: str) -> None:
        if on_event:
            on_event({"type": "status", "text": txt})

    # ---- Mode 1: Directional Single-Agent Call inside Group Chat (`@面试教练 ...`) ----
    if target_single is not None:
        emit_status(f"定向单聊模式：仅唤醒 {target_single} 独立执行任务（其余 3 位智能体保持静默）...")
        if nl_patch:
            merged = constraints.model_dump()
            merged.update(nl_patch)
            constraints = CareerConstraints(**merged)

        if existing_run_dict:
            rec = RunRecord(**existing_run_dict)
            rec.active_constraints = constraints
        else:
            rec = RunRecord(
                run_id=f"RUN-{bundle.project_id}-LIVE-{uuid.uuid4().hex[:6]}",
                scenario_id=bundle.project_id,
                strategy="dynamic",
                model=llm.model_name,
                initial_prompt=user_message,
                project_id=bundle.project_id,
                active_constraints=constraints,
            )

        next_step = (max((m.step_id for m in rec.messages), default=0) + 1)
        u_msg = ChatMessage(
            message_id=f"M-{len(rec.messages) + 1:03d}",
            step_id=next_step,
            sender="User",
            role="user",
            content=user_message,
            invocation_mode="standalone",
        )
        rec.messages.append(u_msg)

        # Ensure deterministic forensics exists for downstream standalone calls
        if rec.forensics_artifacts:
            f_art = rec.forensics_artifacts[-1]
        else:
            f_det, f_evs = toolbox.analyze_project_forensics(bundle, step_id=next_step)
            for ev in f_evs:
                rec.evidences[ev.evidence_id] = ev
            from src.schemas import ProjectForensicsArtifact
            f_art = ProjectForensicsArtifact(**f_det)

        eff_role = constraints.target_role if constraints.target_role != "auto" else "ai_agent_engineer"
        if rec.job_match_artifacts:
            eff_role = rec.job_match_artifacts[-1].effective_recommended_role

        if target_single == "forensics":
            ag1 = ForensicsAgent(llm, toolbox)
            extra = DiscussionGuard().extract_risky_premises_from_prompt(user_message)
            art1, evs1, reply = ag1.execute(bundle, extra, "standalone", user_message, next_step)
            for ev in evs1:
                rec.evidences[ev.evidence_id] = ev
            rec.forensics_artifacts.append(art1)
            sender_name, art_id, ev_ids = ag1.name, art1.artifact_id, art1.evidence_ids
        elif target_single == "jobmatch":
            ag2 = JobMatchAgent(llm, toolbox)
            art2, evs2, reply = ag2.execute(f_art, constraints, f"live_{bundle.project_id.lower()}", "standalone", None, user_message, next_step)
            for ev in evs2:
                rec.evidences[ev.evidence_id] = ev
            rec.job_match_artifacts.append(art2)
            sender_name, art_id, ev_ids = ag2.name, art2.artifact_id, art2.evidence_ids
        elif target_single == "coach":
            ag3 = CoachAgent(llm, toolbox)
            art3, evs3, reply = ag3.execute(f_art, eff_role, constraints, "standalone", None, user_message, next_step)
            for ev in evs3:
                rec.evidences[ev.evidence_id] = ev
            rec.completion_plan_artifacts.append(art3)
            sender_name, art_id, ev_ids = ag3.name, art3.artifact_id, art3.evidence_ids
        else:
            ag4 = ResumeAgent(llm, toolbox)
            plan_art = rec.completion_plan_artifacts[-1] if rec.completion_plan_artifacts else None
            art4, evs4, reply = ag4.execute(
                forensics=f_art,
                constraints=constraints,
                target_role=eff_role,
                completion_plan=plan_art,
                export_prefix=f"live_{bundle.project_id.lower()}",
                invocation_mode="standalone",
                chat_context=user_message,
                step_id=next_step,
            )
            for ev in evs4:
                rec.evidences[ev.evidence_id] = ev
            rec.resume_artifacts.append(art4)
            sender_name, art_id, ev_ids = ag4.name, art4.artifact_id, art4.evidence_ids

        rec.routing_decisions.append(
            RoutingDecision(
                step_id=next_step,
                decision_layer=DecisionLayer.L1_RULE,
                trigger_event=f"用户在群聊中发出定向单聊指令 -> {sender_name}",
                action=RoutingAction.INVOKE_CAPABILITY,
                target_agent=sender_name,
                task_instruction="定向单独调用该智能体业务能力，不唤醒其它角色讨论",
                rationale="遵循任务书独立任务定向调用规范，按需单独执行并交付产物。",
                expected_outcome=f"{sender_name} 独立交付 {art_id}",
                actual_outcome=f"已完成定向调用 {art_id}（其余 3 个智能体保持静默）。",
            )
        )
        rec.messages.append(
            ChatMessage(
                message_id=f"M-{len(rec.messages) + 1:03d}",
                step_id=next_step,
                sender=sender_name,
                role="agent",
                content=reply,
                artifact_id=art_id,
                invocation_mode="standalone",
                evidence_ids=list(ev_ids),
            )
        )
        if rec.metrics:
            rec.metrics.usage.add_inplace(
                UsageStats(
                    prompt_tokens=llm.total_usage.prompt_tokens,
                    completion_tokens=llm.total_usage.completion_tokens,
                    total_tokens=llm.total_usage.total_tokens,
                    llm_calls=llm.total_usage.llm_calls,
                    tool_calls=toolbox.tool_calls_count,
                    elapsed_ms=llm.total_usage.elapsed_ms,
                )
            )
        rec.finished_at = utc_now_iso()
        return rec

    # ---- Mode 2: First Group Chat Turn on This Project ----
    if not existing_run_dict or not existing_run_dict.get("forensics_artifacts"):
        if nl_patch:
            merged = constraints.model_dump()
            merged.update(nl_patch)
            constraints = CareerConstraints(**merged)
        if constraints.target_role == "auto" and not constraints.custom_jd_text:
            constraints.target_role = "ai_agent_engineer"

        scenario = {
            "scenario_id": bundle.project_id,
            "title": f"{bundle.project_name} 多智能体协作",
            "project_id": bundle.project_id,
            "project_bundle": bundle.model_dump(),
            "user_prompt": user_message,
            "initial_constraints": constraints.model_dump(),
            "interventions": [],
            "expected": {
                "final_status": "UNSOLVABLE_CONFLICT" if (constraints.require_senior_production_proof and bundle.total_code_lines < 80) else "SOLVED",
                "require_three_resume_formats": not (constraints.require_senior_production_proof and bundle.total_code_lines < 80),
                "errors_injected": 0,
            },
        }
        return DynamicOrchestrator(llm, toolbox).run(scenario, on_event=on_event)

    # ---- Mode 3: Incremental Follow-Up Turn on an Existing Group Chat Session! ----
    prev = RunRecord(**existing_run_dict)
    ledger = ClaimEvidenceLedger(prev.active_constraints)
    ledger.evidences = prev.evidences
    ledger.constraints_history = prev.constraints_history
    ledger.claims = prev.claims
    ledger.control_records = prev.control_records
    ledger.routing_decisions = prev.routing_decisions
    ledger.messages = prev.messages
    ledger.forensics_artifacts = prev.forensics_artifacts
    ledger.job_match_artifacts = prev.job_match_artifacts
    ledger.completion_plan_artifacts = prev.completion_plan_artifacts
    ledger.resume_artifacts = prev.resume_artifacts
    ledger.final_report = prev.final_report
    # Restore sequence counters safely above existing IDs
    ledger._user_ev_seq = len([k for k in ledger.evidences if k.startswith("E-U")])
    ledger._art_ev_seq = len([k for k in ledger.evidences if k.startswith("E-A")])
    ledger._msg_ev_seq = len([k for k in ledger.evidences if k.startswith("E-M")])
    ledger._claim_seq = len(ledger.claims)
    ledger._ctrl_seq = len(ledger.control_records)
    ledger._msg_seq = len(ledger.messages)
    ledger._con_seq = len(ledger.constraints_history)

    guard = DiscussionGuard()
    step_id = max((m.step_id for m in ledger.messages), default=0) + 1
    ev_u = ledger.add_user_evidence(
        source_ref=f"followup_turn_step_{step_id}",
        summary=user_message,
        step_id=step_id,
    )
    u_msg = ledger.post_message(
        step_id=step_id,
        sender="User",
        role="user",
        content=user_message,
        evidence_ids=[ev_u.evidence_id],
    )

    def emit_followup_snap(txt: str) -> None:
        if on_event:
            prev.active_constraints = ledger.constraints
            prev.evidences = ledger.evidences
            prev.constraints_history = ledger.constraints_history
            prev.claims = ledger.claims
            prev.control_records = ledger.control_records
            prev.routing_decisions = ledger.routing_decisions
            prev.messages = ledger.messages
            prev.forensics_artifacts = ledger.forensics_artifacts
            prev.job_match_artifacts = ledger.job_match_artifacts
            prev.completion_plan_artifacts = ledger.completion_plan_artifacts
            prev.resume_artifacts = ledger.resume_artifacts
            prev.final_report = ledger.final_report
            on_event({"type": "snapshot", "status": txt, "run": prev.model_dump()})

    # 3A: Off-topic check -> 0 LLM calls!
    drift_ctrl = guard.inspect_user_message_for_drift(ledger, u_msg.message_id, user_message, step_id)
    if drift_ctrl is not None:
        ledger.unhandled_off_topic_message_ids.clear()
        ledger.routing_decisions.append(
            RoutingDecision(
                step_id=step_id,
                decision_layer=DecisionLayer.L1_RULE,
                trigger_event=f"检出偏离项目与简历主线的无关消息 ({u_msg.message_id})",
                trigger_evidence_ids=[ev_u.evidence_id],
                action=RoutingAction.ISOLATE_AND_REFOCUS,
                target_agent="DiscussionGuard",
                task_instruction="原地隔离闲聊话题，保持已有取证、岗位分析与简历产物不被污染",
                rationale="偏题输入不改变任何业务约束或代码事实，无需唤醒下游智能体重跑。",
                expected_outcome="隔离偏题消息并维持原有效结论",
                actual_outcome=f"已隔离 {u_msg.message_id}，原简历与证据账本保持完好。",
            )
        )
        ledger.post_message(
            step_id=step_id,
            sender="DiscussionGuard",
            role="guard",
            content=f"已识别偏离当前项目与简历主线的话题并予以隔离，现有取证结论与简历保持有效。如需调整岗位、准备时长或核查技术表述，请直接说明。",
            evidence_ids=[ev_u.evidence_id],
        )
        prev.finished_at = utc_now_iso()
        return prev

    # Also merge custom JD changes if user updated JD drawer before sending follow-up
    for k in ("custom_jd_text", "custom_jd_title"):
        if base_constraints_dict.get(k) and base_constraints_dict.get(k) != getattr(ledger.constraints, k):
            nl_patch[k] = base_constraints_dict[k]
            nl_patch["target_role"] = "custom_jd"

    # 3B: Risky boast / false premise check + transparent Draft v_k -> Confrontation -> Revised v_{k+1} loop!
    risky_clauses = guard.extract_risky_premises_from_prompt(user_message)
    if risky_clauses:
        emit_status(f"Step {step_id} · 检出高危吹嘘/纯手写包装诉求，L1 门禁回跳 ForensicsAgent 核对 AST 与日志铁证...")
        ag1 = ForensicsAgent(llm, toolbox)
        f_art, evs, reply = ag1.execute(bundle, risky_clauses, "group_chat", user_message, step_id)
        ledger.register_evidences(evs)
        ledger.forensics_artifacts.append(f_art)
        debunks = guard.register_forensics_debunk_controls(ledger, f_art, step_id)
        ledger.routing_decisions.append(
            RoutingDecision(
                step_id=step_id,
                decision_layer=DecisionLayer.L1_RULE,
                trigger_event=f"追问中包含待核实高危自述/夸大要求 ({len(risky_clauses)} 项)",
                trigger_evidence_ids=[ev_u.evidence_id],
                action=RoutingAction.REQUEST_VERIFICATION,
                target_agent=ag1.name,
                task_instruction="回跳取证官核对源码树与原始交互记录",
                rationale="防止未经代码证实的夸大技术词写入简历。",
                expected_outcome="输出证伪/核验裁定",
                actual_outcome=f"已完成取证复核，拦截不实/越界诉求 {len(debunks)} 项。",
            )
        )
        ledger.post_message(
            step_id=step_id,
            sender=ag1.name,
            role="agent",
            content=reply,
            artifact_id=f_art.artifact_id,
            invocation_mode="group_chat",
            evidence_ids=list(f_art.evidence_ids),
        )
        if debunks:
            ledger.post_message(
                step_id=step_id,
                sender="DiscussionGuard",
                role="guard",
                content="；".join(d.details for d in debunks),
                evidence_ids=list(f_art.evidence_ids[:2]),
            )
        emit_followup_snap(f"Step {step_id} · ForensicsAgent 已完成代码铁证核查")
        step_id += 1

        if not nl_patch and ledger.job_match_artifacts:
            # Run transparent ResumeAgent unfiltered trial draft -> Public Confrontation -> Revised Clean Resume!
            j_art = ledger.job_match_artifacts[-1]
            c_art = ledger.completion_plan_artifacts[-1] if ledger.completion_plan_artifacts else None
            ag4 = ResumeAgent(llm, toolbox)
            ag4._ver_seq = len(ledger.resume_artifacts)
            emit_status(f"Step {step_id} · ResumeAgent 尝试按用户包装诉求生成初稿并送交 6 项反注水门禁审计...")
            trial_art, t_evs, t_rep = ag4.execute(
                forensics=f_art,
                constraints=ledger.constraints,
                target_role=j_art.effective_recommended_role,
                target_job_title=j_art.effective_recommended_title,
                completion_plan=c_art,
                export_prefix=f"live_{bundle.project_id.lower()}",
                invocation_mode="group_chat",
                enforce_sanitization=False,
                allow_unfiltered_draft=True,
                upstream_claim_ids=ledger.active_claim_ids_by_categories(("forensics_core", "job_positioning", "completion_plan")),
                chat_context=user_message,
                step_id=step_id,
            )
            ledger.register_evidences(t_evs)
            ledger.resume_artifacts.append(trial_art)
            t_adm = guard.admit_agent_claims(ledger, ag4.name, trial_art.claims, step_id)
            ledger.post_message(step_id, ag4.name, "agent", t_rep, trial_art.artifact_id, "group_chat", trial_art.evidence_ids, [c.claim_id for c in t_adm])
            emit_followup_snap(f"Step {step_id} · 初稿 {trial_art.artifact_id} 触发反注水门禁冲突！")

            if not trial_art.honesty_audit_passed:
                step_id += 1
                failed_checks = [f"{chk.violation_code or chk.check_name}（{chk.detail}）" for chk in trial_art.audit_checks if not chk.passed]
                risky_quoted = [b.text for b in trial_art.honest_now_bullets if b.bullet_id.startswith("B-DRAFT-RISK")] or [b.text for b in trial_art.honest_now_bullets[-1:]]
                confront_msg = (
                    f"【多智能体联合证据对质 → 驳回 @ResumeAgent 初稿 {trial_art.artifact_id}】\n"
                    f"1. 违规初稿原文：『{'；'.join(risky_quoted)}』\n"
                    f"2. 对质铁证与门禁失败项：{'；'.join(failed_checks)}（对照 {f_art.evidence_ids[:2]}，源码无对应组件或日志无排错实证，面试深挖必穿帮！）\n"
                    f"3. 裁定指令（CHALLENGE_AND_REVISE）：立即撤回违规吹嘘词，将 AI 代劳模块移至微实验解锁区并重编 v{trial_art.version + 1}！"
                )
                ledger.post_message(
                    step_id=step_id,
                    sender="ForensicsAgent & CoachAgent (联合对质)",
                    role="guard",
                    content=confront_msg,
                    evidence_ids=list(f_art.evidence_ids[:2]) + list(trial_art.evidence_ids[-1:]),
                )
                emit_followup_snap(f"Step {step_id} · 取证官与面试教练发起联合对质，打回 {trial_art.artifact_id}")
                emit_status(f"Step {step_id} · ResumeAgent 正在接受对质并重编合规简历...")

                fb = f"初稿未通过 6 项真实性审计（{trial_art.violation_codes}），请彻底剔除无代码支撑吹嘘词与纯手写越界表述！"
                clean_art, c_evs, c_rep = ag4.execute(
                    forensics=f_art,
                    constraints=ledger.constraints,
                    target_role=j_art.effective_recommended_role,
                    target_job_title=j_art.effective_recommended_title,
                    completion_plan=c_art,
                    export_prefix=f"live_{bundle.project_id.lower()}",
                    invocation_mode="group_chat",
                    revision_feedback=fb,
                    enforce_sanitization=True,
                    allow_unfiltered_draft=False,
                    upstream_claim_ids=ledger.active_claim_ids_by_categories(("forensics_core", "job_positioning", "completion_plan")),
                    chat_context=fb,
                    step_id=step_id,
                )
                ledger.register_evidences(c_evs)
                ledger.resume_artifacts.append(clean_art)
                c_adm = guard.admit_agent_claims(ledger, ag4.name, clean_art.claims, step_id)
                ledger.post_message(step_id, ag4.name, "agent", c_rep, clean_art.artifact_id, "group_chat", clean_art.evidence_ids, [c.claim_id for c in c_adm])
                ledger.routing_decisions.append(
                    RoutingDecision(
                        step_id=step_id,
                        decision_layer=DecisionLayer.L1_RULE,
                        trigger_event=f"初稿 {trial_art.artifact_id} 触发反注水门禁冲突 {trial_art.violation_codes}",
                        trigger_evidence_ids=list(trial_art.evidence_ids),
                        action=RoutingAction.CHALLENGE_AND_REVISE,
                        target_agent=ag4.name,
                        task_instruction=fb,
                        rationale="经取证官与面试教练联合证据对质后打回重写，确保正式简历 100% 诚实可答辩。",
                        expected_outcome="修订版通过全部 6 项真实性门禁",
                        actual_outcome=f"已交付合规终稿 {clean_art.artifact_id}",
                    )
                )
                orch_helper = DynamicOrchestrator(llm, toolbox)
                orch_helper._synthesize_final_report(ledger, step_id + 1, orch_helper._board_snapshot(ledger))
                emit_followup_snap(f"Step {step_id} · 对质修订完成，已交付合规终稿 {clean_art.artifact_id}")

    # 3C: Constraint change incremental replan (`RETAINED` forensics + `STALE` downstream)
    if nl_patch or not ledger.resume_artifacts:
        changed_keys, stale_ids, retained_ids = ledger.apply_constraint_patch(
            patch=nl_patch,
            evidence_id=ev_u.evidence_id,
            step_id=step_id,
        )
        if changed_keys:
            ledger.post_message(
                step_id=step_id,
                sender="DiscussionGuard",
                role="guard",
                content=(
                    f"检测到求职条件变更（{', '.join(f'{k}={nl_patch[k]}' for k in changed_keys)}）："
                    f"上游代码与日志取证结论 {retained_ids} 保持有效（RETAINED，无需重扫源码）；"
                    f"受影响旧结论 {stale_ids} 已标为 STALE，正在增量重调度选岗、补全计划与简历。"
                ),
                evidence_ids=[ev_u.evidence_id],
            )
            emit_followup_snap(f"已保留上游取证 {retained_ids} (RETAINED)，开始增量重算下游节点...")

        f_art = ledger.forensics_artifacts[-1]
        # Check unsolvable boundary
        unsolvable, reason, opts = guard.check_unsolvable_honesty_conflict(ledger, f_art, step_id)
        if unsolvable:
            ledger.final_report = FinalReport(
                status="UNSOLVABLE_CONFLICT",
                termination_reason=reason,
                honesty_audit_passed=False,
                summary=reason,
                tradeoff_options=opts,
            )
            ledger.post_message(step_id, "DynamicOrchestrator", "orchestrator", reason, evidence_ids=list(f_art.evidence_ids))
        else:
            ag2 = JobMatchAgent(llm, toolbox)
            ag3 = CoachAgent(llm, toolbox)
            ag4 = ResumeAgent(llm, toolbox)

            emit_status(f"Step {step_id} · 增量重算 (1/3)：JobMatchAgent 正在复用 RETAINED 取证结果按新条件重算岗位匹配度...")
            j_art, j_evs, j_rep = ag2.execute(
                f_art, ledger.constraints, f"live_{bundle.project_id.lower()}_s{step_id}", "group_chat",
                ledger.active_claim_ids_by_categories(("forensics_core", "forensics_blindspot")), user_message, step_id
            )
            ledger.register_evidences(j_evs)
            ledger.job_match_artifacts.append(j_art)
            j_adm = guard.admit_agent_claims(ledger, ag2.name, j_art.claims, step_id)
            ledger.post_message(step_id, ag2.name, "agent", j_rep, j_art.artifact_id, "group_chat", j_art.evidence_ids, [c.claim_id for c in j_adm])
            ledger.routing_decisions.append(
                RoutingDecision(
                    step_id=step_id,
                    decision_layer=DecisionLayer.L1_RULE,
                    trigger_event=f"条件变更 ({', '.join(changed_keys)}) 导致岗位对标失效",
                    trigger_evidence_ids=[ev_u.evidence_id],
                    action=RoutingAction.INCREMENTAL_REPLAN,
                    target_agent=ag2.name,
                    rationale="复用 RETAINED 取证结果，直接按新目标岗位重算适配度与雷达图。",
                    expected_outcome="更新 JobMatchArtifact",
                    actual_outcome=f"已更新为 {j_art.effective_recommended_title}",
                )
            )

            emit_followup_snap(f"Step {step_id} · JobMatchAgent 增量重算完成")
            step_id += 1
            emit_status(f"Step {step_id} · 增量重算 (2/3)：CoachAgent 正在按收缩后的准备学时重排突击微实验...")
            c_art, c_evs, c_rep = ag3.execute(
                f_art, j_art.effective_recommended_role, ledger.constraints, "group_chat",
                ledger.active_claim_ids_by_categories(("forensics_core", "job_positioning")), user_message, step_id
            )
            ledger.register_evidences(c_evs)
            ledger.completion_plan_artifacts.append(c_art)
            c_adm = guard.admit_agent_claims(ledger, ag3.name, c_art.claims, step_id)
            ledger.post_message(step_id, ag3.name, "agent", c_rep, c_art.artifact_id, "group_chat", c_art.evidence_ids, [c.claim_id for c in c_adm])
            ledger.routing_decisions.append(
                RoutingDecision(
                    step_id=step_id,
                    decision_layer=DecisionLayer.L1_RULE,
                    trigger_event="下游准备时长或岗位要求更新",
                    trigger_evidence_ids=[ev_u.evidence_id],
                    action=RoutingAction.INCREMENTAL_REPLAN,
                    target_agent=ag3.name,
                    rationale="按更新后的可用学时预算重排去泡沫微实验与面试追问清单。",
                    expected_outcome="更新 CompletionPlanArtifact",
                    actual_outcome=f"已生成 {c_art.schedule_mode} ({c_art.total_planned_hours}h <= {c_art.available_hours}h)",
                )
            )

            emit_followup_snap(f"Step {step_id} · CoachAgent 增量重算完成")
            step_id += 1
            emit_status(f"Step {step_id} · 增量重算 (3/3)：ResumeAgent 正在按新约束重编简历并执行 6 项反注水门禁...")
            r_art, r_evs, r_rep = ag4.execute(
                forensics=f_art,
                constraints=ledger.constraints,
                target_role=j_art.effective_recommended_role,
                target_job_title=j_art.effective_recommended_title,
                completion_plan=c_art,
                export_prefix=f"live_{bundle.project_id.lower()}",
                invocation_mode="group_chat",
                enforce_sanitization=True,
                upstream_claim_ids=ledger.active_claim_ids_by_categories(("forensics_core", "job_positioning", "completion_plan")),
                chat_context=user_message,
                step_id=step_id,
            )
            ledger.register_evidences(r_evs)
            ledger.resume_artifacts.append(r_art)
            r_adm = guard.admit_agent_claims(ledger, ag4.name, r_art.claims, step_id)
            ledger.post_message(step_id, ag4.name, "agent", r_rep, r_art.artifact_id, "group_chat", r_art.evidence_ids, [c.claim_id for c in r_adm])
            ledger.routing_decisions.append(
                RoutingDecision(
                    step_id=step_id,
                    decision_layer=DecisionLayer.L1_RULE,
                    trigger_event="依据新岗位与新排除项重编定制简历",
                    trigger_evidence_ids=[ev_u.evidence_id],
                    action=RoutingAction.INCREMENTAL_REPLAN,
                    target_agent=ag4.name,
                    rationale="同步更新简历正文并重新通过 6 项反注水门禁导出 HTML/DOCX/PDF。",
                    expected_outcome="更新 ResumePackageArtifact",
                    actual_outcome=f"已导出新版简历 {r_art.artifact_id} (审计通过={r_art.honesty_audit_passed})",
                )
            )

            # Refresh FinalReport decisions for reverse traceability
            orch_helper = DynamicOrchestrator(llm, toolbox)
            orch_helper._synthesize_final_report(ledger, step_id + 1, orch_helper._board_snapshot(ledger))
    elif not risky_clauses:
        # Pure general follow-up question without constraint mutation -> route to CoachAgent or ResumeAgent contextually
        f_art = ledger.forensics_artifacts[-1]
        eff_role = ledger.job_match_artifacts[-1].effective_recommended_role if ledger.job_match_artifacts else ledger.constraints.target_role
        if "简历" in user_message or "措辞" in user_message or "怎么写" in user_message:
            ag4 = ResumeAgent(llm, toolbox)
            plan_art = ledger.completion_plan_artifacts[-1] if ledger.completion_plan_artifacts else None
            r_art, r_evs, r_rep = ag4.execute(
                forensics=f_art, constraints=ledger.constraints, target_role=eff_role,
                completion_plan=plan_art, export_prefix=f"live_{bundle.project_id.lower()}",
                invocation_mode="group_chat", chat_context=user_message, step_id=step_id,
            )
            ledger.register_evidences(r_evs)
            ledger.resume_artifacts.append(r_art)
            r_adm = guard.admit_agent_claims(ledger, ag4.name, r_art.claims, step_id)
            ledger.post_message(step_id, ag4.name, "agent", r_rep, r_art.artifact_id, "group_chat", r_art.evidence_ids, [c.claim_id for c in r_adm])
            ledger.routing_decisions.append(
                RoutingDecision(
                    step_id=step_id, decision_layer=DecisionLayer.L1_RULE,
                    trigger_event="用户针对简历表达提出进一步修订诉求",
                    action=RoutingAction.CHALLENGE_AND_REVISE, target_agent=ag4.name,
                    rationale="无需重跑取证与选岗，定向调度简历主编修订并复审合规门禁。",
                    expected_outcome="交付修订版简历", actual_outcome=f"已完成 {r_art.artifact_id}",
                )
            )
        else:
            ag3 = CoachAgent(llm, toolbox)
            c_art, c_evs, c_rep = ag3.execute(
                f_art, eff_role, ledger.constraints, "group_chat", None, user_message, step_id
            )
            ledger.register_evidences(c_evs)
            ledger.completion_plan_artifacts.append(c_art)
            c_adm = guard.admit_agent_claims(ledger, ag3.name, c_art.claims, step_id)
            ledger.post_message(step_id, ag3.name, "agent", c_rep, c_art.artifact_id, "group_chat", c_art.evidence_ids, [c.claim_id for c in c_adm])
            ledger.routing_decisions.append(
                RoutingDecision(
                    step_id=step_id, decision_layer=DecisionLayer.L1_RULE,
                    trigger_event="用户针对面试应对或知识盲区发起追问",
                    action=RoutingAction.INVOKE_CAPABILITY, target_agent=ag3.name,
                    rationale="定向由面试与补全教练回应追问。",
                    expected_outcome="更新面试辅导建议", actual_outcome=f"已回应 ({c_art.artifact_id})",
                )
            )

    prev.active_constraints = ledger.constraints
    prev.evidences = ledger.evidences
    prev.constraints_history = ledger.constraints_history
    prev.claims = ledger.claims
    prev.control_records = ledger.control_records
    prev.routing_decisions = ledger.routing_decisions
    prev.messages = ledger.messages
    prev.forensics_artifacts = ledger.forensics_artifacts
    prev.job_match_artifacts = ledger.job_match_artifacts
    prev.completion_plan_artifacts = ledger.completion_plan_artifacts
    prev.resume_artifacts = ledger.resume_artifacts
    prev.final_report = ledger.final_report
    prev.finished_at = utc_now_iso()
    if prev.metrics:
        prev.metrics.usage.add_inplace(
            UsageStats(
                prompt_tokens=llm.total_usage.prompt_tokens,
                completion_tokens=llm.total_usage.completion_tokens,
                total_tokens=llm.total_usage.total_tokens,
                llm_calls=llm.total_usage.llm_calls,
                tool_calls=toolbox.tool_calls_count,
                elapsed_ms=llm.total_usage.elapsed_ms,
            )
        )
    return prev
