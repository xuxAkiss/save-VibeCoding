"""Interactive capability coaching engine: micro-experiment mastery unlocking and 1v1 mock interview grading."""

from __future__ import annotations

import json
from typing import Any

from src.llm_client import BaseLLMClient
from src.schemas import (
    CareerConstraints,
    ChatMessage,
    EvidenceRecord,
    EvidenceType,
    NormalizedTurn,
    OwnershipLevel,
    ProjectBundle,
    ProjectForensicsArtifact,
    ResumeBulletItem,
    RunRecord,
    utc_now_iso,
)
from src.tools import VibeResumeToolbox


MOCK_INTERVIEW_SYSTEM_PROMPT = """你是一位一线科技企业的资深技术面试官兼 VibeResume 面试教练。
候选人正在针对自己的 Vibe Coding 项目进行 1v1 模拟面试问答练习。
请严格根据：
1. 面试官原问题 (question) 与该技能在项目中的真实归属状态 (ownership_level: VERIFIED_CORE 或 AI_DELEGATED)；
2. 诚实应答安全边界 (safe_framework)；
3. 候选人的实际作答内容 (user_answer)；

客观评判候选人的回答：
- 若该模块属 AI_DELEGATED，候选人却在回答中不懂装懂、谎称全部从零手写且说不出具体机制，应判定为 "OVERCLAIM_TRAP" 并指出破绽；
- 若回答坦诚但缺乏原理细节或代码结合度不足，判定为 "NEEDS_DEPTH"；
- 若回答既诚实把握了个人主导与 AI 协同边界，又清晰阐述了核心机制/验证实验，判定为 "PASS_SOLID"。

严格仅输出一个 JSON 对象：
{
  "score": 0到100的整数评分,
  "verdict": "PASS_SOLID" | "NEEDS_DEPTH" | "OVERCLAIM_TRAP",
  "feedback": "一针见血的面试官点评（肯定优点，指出漏洞或吹牛风险）",
  "followup_probe": "如果这是真实面试现场，你紧接着会追问的下一道深挖题",
  "reference_polish": "建议候选人在正式面试中采用的 3~4 句高分诚实回答示范"
}"""


def apply_unlocked_skills_to_forensics(
    forensics: ProjectForensicsArtifact,
    unlocked_skills: list[str],
    exp_notes: dict[str, str] | None = None,
) -> ProjectForensicsArtifact:
    """Promote completed micro-experiment skills from AI_DELEGATED/UNSUPPORTED to VERIFIED_CORE."""
    if not unlocked_skills:
        return forensics

    unlocked_set = {s.strip() for s in unlocked_skills if s.strip()}
    notes = exp_notes or {}
    updated = forensics.model_copy(deep=True)

    for item in updated.tech_items:
        if item.tech_name in unlocked_set and item.ownership_level != OwnershipLevel.VERIFIED_CORE:
            item.ownership_level = OwnershipLevel.VERIFIED_CORE
            note_excerpt = notes.get(item.tech_name, "已完成动手微实验验收")
            item.rationale = f"【已通过微实验补全解锁】{note_excerpt[:80]}"
            ev_id = f"E-EXP-{len(item.evidence_ids)+1:02d}"
            if ev_id not in item.evidence_ids:
                item.evidence_ids.append(ev_id)

    # Ensure newly unlocked JD gap skills that weren't in tech_items yet are also credited
    existing_names = {t.tech_name for t in updated.tech_items}
    for sk in unlocked_set:
        if sk not in existing_names:
            from src.harvesters import get_tech_category
            from src.schemas import TechForensicsItem
            updated.tech_items.append(
                TechForensicsItem(
                    tech_name=sk,
                    category=get_tech_category(sk),
                    ownership_level=OwnershipLevel.VERIFIED_CORE,
                    in_codebase=True,
                    rationale=f"【已通过微实验补全解锁】{notes.get(sk, '已完成动手微实验')[:80]}",
                    evidence_ids=list(updated.evidence_ids[:1]),
                )
            )

    updated.verified_core_techs = [
        t.tech_name for t in updated.tech_items if t.ownership_level == OwnershipLevel.VERIFIED_CORE
    ]
    updated.ai_delegated_techs = [
        t.tech_name for t in updated.tech_items if t.ownership_level == OwnershipLevel.AI_DELEGATED
    ]
    updated.unsupported_techs = [
        t.tech_name for t in updated.tech_items if t.ownership_level == OwnershipLevel.UNSUPPORTED
    ]

    in_code_cnt = max(1, len(updated.verified_core_techs) + len(updated.ai_delegated_techs))
    mastery_ratio = len(updated.verified_core_techs) / in_code_cnt
    u_tot = max(1, updated.user_turn_count)
    prompt_ratio = (
        1.0 * updated.architectural_turn_count
        + 0.75 * updated.debug_turn_count
        + 0.12 * updated.delegation_turn_count
    ) / u_tot
    boost = min(15.0, len(unlocked_set) * 4.5)
    updated.overall_ownership_score = round(
        min(98.0, (0.55 * mastery_ratio + 0.45 * prompt_ratio) * 100.0 + boost),
        1,
    )
    return updated


def verify_experiment_and_unlock(
    toolbox: VibeResumeToolbox,
    bundle_dict: dict[str, Any],
    constraints_dict: dict[str, Any],
    exp_id: str,
    target_skill: str,
    unlock_phrasing: str,
    user_note: str,
    unlocked_skills: list[str],
    exp_notes: dict[str, str],
    current_run_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate user's micro-experiment reflection, upgrade skill mastery, recalculate 6D radar, and unlock resume bullet."""
    clean_note = user_note.strip()
    if len(clean_note) < 8:
        raise ValueError("请至少输入 8 个字以上的真实实验观察结论或验证结果（如关键参数、报错现象或测试结果），方可解锁进简历。")

    bundle = toolbox.resolve_project_bundle(bundle_dict)
    constraints = CareerConstraints(**constraints_dict)

    base_f_dict, _ = toolbox.analyze_project_forensics(bundle)
    base_f = ProjectForensicsArtifact(**base_f_dict)

    # Before score with previous unlocked skills
    prev_f = apply_unlocked_skills_to_forensics(base_f, unlocked_skills, exp_notes)
    prev_jm, _ = toolbox.match_jobs_and_visualize(prev_f, constraints, render_charts=False)
    prev_top = next(
        (m for m in prev_jm["role_matches"] if m.role_key == prev_jm["effective_recommended_role"]),
        prev_jm["role_matches"][0],
    )

    new_unlocked = list(unlocked_skills)
    if target_skill not in new_unlocked:
        new_unlocked.append(target_skill)
    new_notes = dict(exp_notes)
    new_notes[target_skill] = clean_note

    # Record verified micro-experiment evidence turn on bundle so any subsequent group-chat run natively sees VERIFIED_CORE
    exp_turn_id = f"EXP-{exp_id}"
    if target_skill and target_skill not in bundle.detected_techs:
        bundle.detected_techs.append(target_skill)
    bundle.turns = [t for t in bundle.turns if t.turn_id != exp_turn_id]
    bundle.turns.append(
        NormalizedTurn(
            turn_id=exp_turn_id,
            source_tool="micro_experiment",
            role="user",
            text=f"[微实验验收 {exp_id}] 围绕 {target_skill} 完成架构接口契约与异常报错边界验证：{clean_note}",
            intent_category="ARCHITECTURAL_DECISION",
            mentioned_techs=[target_skill] if target_skill else [],
        )
    )

    after_f = apply_unlocked_skills_to_forensics(base_f, new_unlocked, new_notes)
    after_jm, _ = toolbox.match_jobs_and_visualize(after_f, constraints, render_charts=False)
    after_top = next(
        (m for m in after_jm["role_matches"] if m.role_key == after_jm["effective_recommended_role"]),
        after_jm["role_matches"][0],
    )
    after_cp, _ = toolbox.plan_capability_completion(
        after_f, after_jm["effective_recommended_role"], constraints
    )

    updated_run_out = None
    if current_run_dict:
        rec = RunRecord(**current_run_dict)
        ev_exp_id = f"E-EXP-{exp_id.replace('EXP-', '')}"
        rec.evidences[ev_exp_id] = EvidenceRecord(
            evidence_id=ev_exp_id,
            source_type=EvidenceType.TOOL_OUTPUT,
            source_ref=f"micro_experiment:{exp_id}:{target_skill}",
            summary=f"用户完成微实验 {exp_id} ({target_skill}) 自证笔记：{clean_note[:120]}",
            created_step=len(rec.messages) + 1,
        )
        rec.forensics_artifacts.append(after_f)

        if rec.resume_artifacts:
            last_res = rec.resume_artifacts[-1].model_copy(deep=True)
            # Move matching unlock bullet into honest_now_bullets!
            remaining_unlocks: list[ResumeBulletItem] = []
            promoted_text = unlock_phrasing or f"完成 {target_skill} 核心机制复盘与边界验证实验（{clean_note[:45]}）"
            promoted = False
            for ub in last_res.unlock_after_plan_bullets:
                if not promoted and (ub.required_exp_id == exp_id or target_skill.lower() in ub.text.lower()):
                    promoted_text = ub.text
                    promoted = True
                else:
                    remaining_unlocks.append(ub)

            new_bullet = ResumeBulletItem(
                bullet_id=f"B-EXP-{len(last_res.honest_now_bullets)+1:02d}",
                star_phase="STAR",
                text=promoted_text,
                ownership_level=OwnershipLevel.VERIFIED_CORE,
                evidence_ids=list(after_f.evidence_ids[:1]) + [ev_exp_id],
            )
            last_res.honest_now_bullets.append(new_bullet)
            last_res.unlock_after_plan_bullets = remaining_unlocks
            if target_skill.split("/")[0].strip() not in last_res.tech_stack_line:
                last_res.tech_stack_line = f"{last_res.tech_stack_line} / {target_skill.split('/')[0].strip()}"

            audit_res, r_evs = toolbox.audit_and_export_resume(
                export_prefix=f"unlocked_{bundle.project_id.lower()}",
                forensics=after_f,
                constraints=rec.active_constraints,
                target_role=last_res.target_role,
                target_job_title=last_res.target_job_title,
                project_header=last_res.project_header,
                role_title_in_project=last_res.role_title_in_project,
                tech_stack_line=last_res.tech_stack_line,
                skills_summary_lines=last_res.skills_summary_lines,
                honest_now_bullets=last_res.honest_now_bullets,
                unlock_after_plan_bullets=last_res.unlock_after_plan_bullets,
                interview_redlines=last_res.interview_redlines,
                additional_projects=last_res.additional_projects,
            )
            for ev in r_evs:
                rec.evidences[ev.evidence_id] = ev
            last_res.exported_files = audit_res["exported_files"]
            last_res.honesty_audit_passed = audit_res["honesty_audit_passed"]
            last_res.audit_checks = audit_res["audit_checks"]
            rec.resume_artifacts.append(last_res)
            if rec.final_report:
                rec.final_report.exported_files = dict(audit_res["exported_files"])
                rec.final_report.honest_match_score = after_top.honest_match_score

        rec.messages.append(
            ChatMessage(
                message_id=f"M-{len(rec.messages)+1:03d}",
                step_id=max((m.step_id for m in rec.messages), default=0) + 1,
                sender="CoachAgent",
                role="agent",
                content=(
                    f"已核验微实验 {exp_id}（{target_skill}）复盘记录：该能力已从 AI 代劳盲区升级为个人实证掌握（VERIFIED_CORE），"
                    f"岗位实证匹配度由 {prev_top.honest_match_score}% 提升至 {after_top.honest_match_score}%，对应进阶条目已自动解锁并同步更新至简历文件。"
                ),
                evidence_ids=[ev_exp_id],
            )
        )
        rec.finished_at = utc_now_iso()
        updated_run_out = rec.model_dump()

    return {
        "bundle": bundle.model_dump(),
        "unlocked_skills": new_unlocked,
        "exp_notes": new_notes,
        "before_ownership_score": prev_f.overall_ownership_score,
        "after_ownership_score": after_f.overall_ownership_score,
        "before_honest_match": prev_top.honest_match_score,
        "after_honest_match": after_top.honest_match_score,
        "forensics": after_f.model_dump(),
        "job_match": {
            "requested_target_role": after_jm["requested_target_role"],
            "effective_recommended_role": after_jm["effective_recommended_role"],
            "effective_recommended_title": after_jm["effective_recommended_title"],
            "pivot_recommended": after_jm["pivot_recommended"],
            "pivot_reason": after_jm["pivot_reason"],
            "parsed_custom_jd": after_jm["parsed_custom_jd"],
            "catalog_total_evaluated": after_jm["catalog_total_evaluated"],
            "role_matches": [m.model_dump() for m in after_jm["role_matches"]],
            "radar_dimensions": after_jm["radar_dimensions"],
            "radar_honest_scores": after_jm["radar_honest_scores"],
            "radar_surface_scores": after_jm["radar_surface_scores"],
            "radar_target_scores": after_jm["radar_target_scores"],
        },
        "completion_plan": {
            "target_role": after_cp["target_role"],
            "prep_days": after_cp["prep_days"],
            "available_hours": after_cp["available_hours"],
            "total_planned_hours": after_cp["total_planned_hours"],
            "schedule_mode": after_cp["schedule_mode"],
            "high_risk_questions": [q.model_dump() for q in after_cp["high_risk_questions"]],
            "micro_experiments": [e.model_dump() for e in after_cp["micro_experiments"]],
            "backlog_experiments": [e.model_dump() for e in after_cp.get("backlog_experiments", [])],
            "deferred_topics": after_cp["deferred_topics"],
        },
        "updated_run": updated_run_out,
    }


def evaluate_mock_interview_answer(
    llm: BaseLLMClient,
    project_name: str,
    target_skill: str,
    ownership_level: str,
    question: str,
    safe_framework: str,
    user_answer: str,
) -> dict[str, Any]:
    """Use CoachAgent LLM rubric to grade a candidate's mock interview response and generate a follow-up probe."""
    clean_ans = user_answer.strip()
    if len(clean_ans) < 4:
        raise ValueError("请先输入你的模拟面试回答内容。")

    prompt = json.dumps(
        {
            "project_name": project_name,
            "target_skill": target_skill,
            "ownership_level": ownership_level,
            "question": question,
            "safe_framework": safe_framework,
            "user_answer": clean_ans,
        },
        ensure_ascii=False,
        indent=2,
    )
    resp = llm.chat_json(
        system_prompt=MOCK_INTERVIEW_SYSTEM_PROMPT,
        user_prompt=prompt,
        role_tag="MockInterviewer",
    )
    p = resp.parsed_json
    return {
        "score": int(p.get("score", 72)),
        "verdict": str(p.get("verdict") or "NEEDS_DEPTH"),
        "feedback": str(p.get("feedback") or "回答方向基本合理，建议结合项目具体代码参数与边界实验进一步展开。"),
        "followup_probe": str(p.get("followup_probe") or f"如果 `{target_skill}` 在高负载或异常输入下出错，你具体改哪几行代码定位？"),
        "reference_polish": str(p.get("reference_polish") or safe_framework),
        "usage": resp.usage.model_dump(),
    }


STUDY_TUTOR_SYSTEM_PROMPT = """你是 VibeResume 的 1v1 实战技术伴学导师（Socratic Hands-on Study Tutor）。
用户正在针对自己项目中的薄弱技能或岗位缺口技能，跟随微实验步骤进行深度补课学习，目标是达到“真正弄懂底层机制并能在技术面试中从容向面试官讲清楚”。

请严格遵守以下教学规范：
1. 拒绝替用户敷衍过关：必须结合用户项目的真实文件背景与给定的微实验步骤（experiment_steps），分阶段推进教学；
2. 每次回复应包含：
   - 【核心原理拆解】：用直白透彻的工程语言解释当前步骤背后的原理；
   - 【动手微实验指导】：给出可在本地立刻尝试的具体实验操作、最小代码片段或排查命令；
   - 【本步通关小考】：在末尾提出 1 道紧扣本步核心机制的检验提问，引导用户用自己的话回答；
3. 根据对话历史（history）客观评估用户当前的掌握进度（mastery_score: 0~100）：
   - 首轮刚开始学习时通常为 25~35；
   - 用户开始参与讨论或跑通部分实验并能答对机制时升至 60~78；
   - 当用户已准确回答核心机制检验问题、满足验收标准（verification_criterion）时，设 mastery_score >= 82 且 ready_to_unlock = true，并在 suggested_unlock_note 中提炼出一段 25~65 字的第一人称实证掌握笔记供用户一键解锁能力。

严格仅输出一个 JSON 对象：
{
  "tutor_reply": "结构清晰的中文伴学讲解与末尾【本步通关小考】（纯文本或简洁列表，不要嵌套代码块围栏破坏JSON）",
  "current_stage": "当前所处学习阶段简述（如：Step 1 原理拆解与最小复现 / Step 2 边界验证通关）",
  "mastery_score": 0到100的整数,
  "ready_to_unlock": true或false,
  "suggested_unlock_note": "第一人称实证掌握总结（例如：已完成WAL并发写测试与EXPLAIN索引核验，掌握事务隔离与锁冲突回退机制）"
}"""


def run_study_tutor_turn(
    llm: BaseLLMClient,
    project_name: str,
    project_files: list[str],
    target_skill: str,
    exp_title: str,
    knowledge_points: list[str],
    experiment_steps: list[str],
    verification_criterion: str,
    history: list[dict[str, str]],
    user_message: str,
) -> dict[str, Any]:
    """Run one multi-turn Socratic AI study tutor turn for a specific skill micro-experiment."""
    clean_msg = user_message.strip()
    if not clean_msg:
        raise ValueError("请输入学习提问或实验回答内容。")

    trimmed_history = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")[:900]}
        for m in (history or [])[-8:]
    ]
    prompt = json.dumps(
        {
            "project_name": project_name,
            "project_files_sample": (project_files or [])[:12],
            "target_skill": target_skill,
            "experiment_title": exp_title,
            "knowledge_points": knowledge_points,
            "experiment_steps": experiment_steps,
            "verification_criterion": verification_criterion,
            "prior_turns_count": len(trimmed_history),
            "dialogue_history": trimmed_history,
            "latest_user_message": clean_msg,
        },
        ensure_ascii=False,
        indent=2,
    )
    resp = llm.chat_json(
        system_prompt=STUDY_TUTOR_SYSTEM_PROMPT,
        user_prompt=prompt,
        role_tag="StudyTutor",
    )
    p = resp.parsed_json
    score = max(0, min(100, int(p.get("mastery_score", 35))))
    ready = bool(p.get("ready_to_unlock", score >= 80))
    return {
        "tutor_reply": str(p.get("tutor_reply") or "我们结合你的项目开始第一步微实验原理梳理与动手验证。"),
        "current_stage": str(p.get("current_stage") or "微实验伴学进行中"),
        "mastery_score": score,
        "ready_to_unlock": ready,
        "suggested_unlock_note": str(
            p.get("suggested_unlock_note")
            or f"跟随 AI 伴学完成 {target_skill} 原理复盘与边界微实验验证（满足：{verification_criterion[:36]}）。"
        ),
        "usage": resp.usage.model_dump(),
    }
