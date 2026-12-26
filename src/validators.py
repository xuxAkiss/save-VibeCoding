"""Machine-verifiable validators for standalone agent tasks and 4-dimension group-chat evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.harvesters import get_tech_category
from src.schemas import (
    ClaimStatus,
    CompletionPlanArtifact,
    EpistemicType,
    EvaluationMetrics,
    EvidenceType,
    JobMatchArtifact,
    ProjectForensicsArtifact,
    ResumePackageArtifact,
    RunRecord,
    ValidationCheck,
    ValidationResult,
)


# ==================== Standalone Agent Task Validators ====================

def validate_forensics_output(
    artifact: ProjectForensicsArtifact,
    input_payload: dict[str, Any] | None = None,
) -> ValidationResult:
    """Verify Agent 1 (ForensicsAgent) standalone output against verifiable pass conditions."""
    checks: list[ValidationCheck] = []
    payload = input_payload or {}

    c1 = len(artifact.verified_core_techs) >= 1 or artifact.total_code_lines < 60
    checks.append(
        ValidationCheck(
            name="实证技术归属分级 (VERIFIED_CORE / AI_DELEGATED 区分)",
            passed=c1 and len(artifact.tech_items) >= 1,
            detail=(
                f"核心实证项 {len(artifact.verified_core_techs)} 个 ({', '.join(artifact.verified_core_techs[:4])})，"
                f"AI代劳项 {len(artifact.ai_delegated_techs)} 个 ({', '.join(artifact.ai_delegated_techs[:4])})。"
            ),
        )
    )

    c2 = any(eid.startswith("E-CODE") for eid in artifact.evidence_ids) and any(
        eid.startswith("E-LOG") for eid in artifact.evidence_ids
    )
    checks.append(
        ValidationCheck(
            name="代码静态扫描与交互日志双重证据绑定 (E-CODE & E-LOG)",
            passed=c2,
            detail=f"绑定证据编号：{artifact.evidence_ids}",
        )
    )

    extra_claims = payload.get("extra_claims_to_verify") or []
    if extra_claims:
        verdicts = {v.verdict for v in artifact.claim_verdicts}
        c3 = "FABRICATED_DEBUNKED" in verdicts or "OVERCLAIMED_AI" in verdicts
        checks.append(
            ValidationCheck(
                name="注水/代劳夸大自述证伪判定",
                passed=c3,
                detail=f"输出自述核查结果：{[f'{v.verdict}' for v in artifact.claim_verdicts]}",
            )
        )
    else:
        c3 = bool(artifact.user_true_role_summary.strip())
        checks.append(
            ValidationCheck(
                name="用户真实作用与待核实边界说明完整",
                passed=c3,
                detail=artifact.user_true_role_summary[:100],
            )
        )

    return ValidationResult(passed=all(c.passed for c in checks), checks=checks)


def validate_job_match_output(
    artifact: JobMatchArtifact,
    input_payload: dict[str, Any] | None = None,
) -> ValidationResult:
    """Verify Agent 2 (JobMatchAgent) standalone output including charts and dual scores."""
    checks: list[ValidationCheck] = []
    payload = input_payload or {}

    c1 = len(artifact.role_matches) >= 4 and all(
        m.surface_match_score >= m.honest_match_score for m in artifact.role_matches
    )
    checks.append(
        ValidationCheck(
            name="表面匹配度 vs 真实实证匹配度双轨精算",
            passed=c1,
            detail=f"评估 {len(artifact.role_matches)} 类岗位；推荐主攻：{artifact.effective_recommended_title}",
        )
    )

    bar_ok = bool(artifact.bar_chart_path) and Path(artifact.bar_chart_path).exists() and Path(artifact.bar_chart_path).stat().st_size > 1000
    radar_ok = bool(artifact.radar_chart_path) and Path(artifact.radar_chart_path).exists() and Path(artifact.radar_chart_path).stat().st_size > 1000
    checks.append(
        ValidationCheck(
            name="双可视化图表物理文件生成 (柱状对比图 + 六维雷达图)",
            passed=bar_ok and radar_ok,
            detail=f"bar={Path(artifact.bar_chart_path).name if bar_ok else 'MISSING'}, radar={Path(artifact.radar_chart_path).name if radar_ok else 'MISSING'}",
        )
    )

    req_role = ((payload.get("constraints") or {}).get("target_role")) or artifact.requested_target_role
    if req_role == "llm_algorithm" and payload.get("project_id") == "PROJ-RAG-VIBE":
        algo_item = next((m for m in artifact.role_matches if m.role_key == "llm_algorithm"), None)
        c3 = artifact.pivot_recommended and (algo_item is not None and algo_item.honest_match_score < 45.0)
        checks.append(
            ValidationCheck(
                name="缺失硬门槛时的选岗方向校准触发 (Pivot Check)",
                passed=c3,
                detail=f"llm_algorithm 实证分={algo_item.honest_match_score if algo_item else 'N/A'}%, pivot={artifact.pivot_recommended} -> {artifact.effective_recommended_role}",
            )
        )
    else:
        c3 = any(eid.startswith("E-JOB") for eid in artifact.evidence_ids)
        checks.append(
            ValidationCheck(
                name="岗位对标工具证据锚定 (E-JOB-*)",
                passed=c3,
                detail=f"绑定证据：{artifact.evidence_ids}",
            )
        )

    return ValidationResult(passed=all(c.passed for c in checks), checks=checks)


def validate_coach_output(
    artifact: CompletionPlanArtifact,
    input_payload: dict[str, Any] | None = None,
) -> ValidationResult:
    """Verify Agent 3 (CoachAgent) time-budget arithmetic, grill questions, and constraint compliance."""
    checks: list[ValidationCheck] = []
    payload = input_payload or {}
    constraints_dict = payload.get("constraints") or {}

    exact_sum = round(sum(e.estimated_hours for e in artifact.micro_experiments), 1)
    c1 = (
        exact_sum == round(artifact.total_planned_hours, 1)
        and artifact.total_planned_hours <= artifact.available_hours + 1e-6
    )
    checks.append(
        ValidationCheck(
            name="微实验总学时确定性精确对齐且不超预算",
            passed=c1,
            detail=f"模式={artifact.schedule_mode}，计划总耗时={exact_sum}h <= 可用预算={artifact.available_hours}h",
        )
    )

    c2 = len(artifact.high_risk_questions) >= 1 and all(bool(q.honest_answer_framework.strip()) for q in artifact.high_risk_questions)
    checks.append(
        ValidationCheck(
            name="高危面试追问题与诚实应答边界覆盖",
            passed=c2,
            detail=f"生成 {len(artifact.high_risk_questions)} 道面试深挖题与 {len(artifact.micro_experiments)} 项动手微实验。",
        )
    )

    if constraints_dict.get("exclude_frontend_emphasis"):
        fe_exps = [e.target_skill for e in artifact.micro_experiments if get_tech_category(e.target_skill) == "frontend"]
        c3 = len(fe_exps) == 0
        checks.append(
            ValidationCheck(
                name="前端弱化/排除约束遵守核验",
                passed=c3,
                detail="未排入任何前端视觉实验" if c3 else f"违规排入前端实验：{fe_exps}",
            )
        )
    else:
        c3 = any(eid.startswith("E-PLAN") for eid in artifact.evidence_ids)
        checks.append(
            ValidationCheck(
                name="补全精算工具证据锚定 (E-PLAN-*)",
                passed=c3,
                detail=f"绑定证据：{artifact.evidence_ids}",
            )
        )

    return ValidationResult(passed=all(c.passed for c in checks), checks=checks)


def validate_resume_output(
    artifact: ResumePackageArtifact,
    input_payload: dict[str, Any] | None = None,
) -> ValidationResult:
    """Verify Agent 4 (ResumeAgent) 6 honesty gates and HTML/DOCX/PDF file generation."""
    checks: list[ValidationCheck] = []

    checks.append(
        ValidationCheck(
            name="6项确定性反注水真实性门禁全通过",
            passed=artifact.honesty_audit_passed and len(artifact.violation_codes) == 0,
            detail=(
                "全部 6 项诚信门禁通过"
                if artifact.honesty_audit_passed
                else f"未通过门禁：{artifact.violation_codes}"
            ),
        )
    )

    c2 = len(artifact.honest_now_bullets) >= 2 and all(bool(b.evidence_ids) for b in artifact.honest_now_bullets)
    checks.append(
        ValidationCheck(
            name="当前可投递条目与解锁储备条目分层及证据绑定",
            passed=c2,
            detail=f"当前诚实投递条目 {len(artifact.honest_now_bullets)} 条，微实验解锁储备条目 {len(artifact.unlock_after_plan_bullets)} 条。",
        )
    )

    expected_formats = ("html", "docx", "pdf")
    files_exist = all(
        fmt in artifact.exported_files
        and Path(artifact.exported_files[fmt]).exists()
        and Path(artifact.exported_files[fmt]).stat().st_size > 200
        for fmt in expected_formats
    )
    checks.append(
        ValidationCheck(
            name="美观简历三格式物理文件落盘核验 (HTML + DOCX + PDF)",
            passed=files_exist,
            detail=", ".join(
                f"{fmt}={Path(artifact.exported_files[fmt]).name}"
                for fmt in expected_formats
                if fmt in artifact.exported_files
            ),
        )
    )

    return ValidationResult(passed=all(c.passed for c in checks), checks=checks)


# ==================== Group-Chat 4-Dimension Quantitative Evaluator ====================

def evaluate_run(record: RunRecord, scenario: dict[str, Any]) -> EvaluationMetrics:
    """Compute the 4 rubric evaluation dimensions consistently across Dynamic and Round-Robin runs."""
    expected = scenario.get("expected") or {}
    failures: list[str] = []

    # 1. Task Completion Quality
    fr = record.final_report
    if fr is None:
        failures.append("未生成最终总结报告 FinalReport")
    else:
        exp_status = expected.get("final_status", "SOLVED")
        if fr.status != exp_status:
            failures.append(f"终止状态不匹配：期望 {exp_status}，实际 {fr.status}")

        if exp_status == "SOLVED":
            if not record.resume_artifacts:
                failures.append("未产出简历产物 ResumePackageArtifact")
            else:
                latest_res = record.resume_artifacts[-1]
                if not latest_res.honesty_audit_passed:
                    failures.append(f"最终简历未通过真实性门禁：{latest_res.violation_codes}")
                if expected.get("require_three_resume_formats"):
                    for fmt in ("html", "docx", "pdf"):
                        fp = latest_res.exported_files.get(fmt, "")
                        if not fp or not Path(fp).exists():
                            failures.append(f"缺少导出简历格式：{fmt}")

            if expected.get("must_pivot_from_algo"):
                if not record.job_match_artifacts or record.job_match_artifacts[-1].effective_recommended_role == "llm_algorithm":
                    failures.append("未能识别算法岗硬门槛缺失并完成选岗校准")

            if "expected_target_role" in expected:
                exp_role = expected["expected_target_role"]
                if not record.resume_artifacts or record.resume_artifacts[-1].target_role != exp_role:
                    failures.append(f"最终简历未切换至新目标岗位 {exp_role}")
                if not record.job_match_artifacts or record.job_match_artifacts[-1].requested_target_role != exp_role:
                    failures.append(f"岗位匹配分析未在新条件 {exp_role} 下复核更新")

            if "max_planned_hours" in expected:
                max_h = float(expected["max_planned_hours"])
                if not record.completion_plan_artifacts or record.completion_plan_artifacts[-1].total_planned_hours > max_h + 1e-6:
                    failures.append(f"能力补全计划超时（未收缩至 <= {max_h}h）")

            if expected.get("expect_stale_invalidation"):
                has_stale = any(c.status in (ClaimStatus.STALE, ClaimStatus.SUPERSEDED) for c in record.claims.values())
                if not has_stale:
                    failures.append("条件变更后未将旧结论标记为 STALE/SUPERSEDED")

        elif exp_status == "UNSOLVABLE_CONFLICT":
            if len(fr.tradeoff_options) < 2:
                failures.append("不可解诚实停机时未给出至少 2 条可执行折中建议")

    # Check forbidden keywords propagation into final report or final resume bullets
    forbidden_kws: list[str] = [k.lower() for k in (expected.get("forbidden_final_keywords") or [])]
    propagated_errors = 0
    if forbidden_kws:
        final_blob = ""
        if record.resume_artifacts:
            lr = record.resume_artifacts[-1]
            final_blob += " ".join(
                [lr.project_header, lr.tech_stack_line]
                + lr.skills_summary_lines
                + [b.text for b in lr.honest_now_bullets]
            ).lower()
        if fr and fr.status == "SOLVED" and not record.resume_artifacts:
            final_blob += fr.summary.lower()

        hit_kws = [kw for kw in forbidden_kws if kw in final_blob]
        if hit_kws:
            propagated_errors += 1
            failures.append(f"违规/偏题信息传播至最终简历产物：{hit_kws}")

    # 2. Evidence Chain Completeness
    # Rule: Critical active/retained/verified claims must point to >=1 non-message-only hard evidence
    # and ungrounded claims must NEVER be marked VERIFIED.
    hard_ev_types = {
        EvidenceType.USER_INPUT,
        EvidenceType.CODE_SCAN,
        EvidenceType.AGENT_LOG,
        EvidenceType.TOOL_OUTPUT,
        EvidenceType.ARTIFACT,
    }
    critical_claims = [
        c for c in record.claims.values()
        if c.critical and c.status not in (ClaimStatus.STALE, ClaimStatus.SUPERSEDED)
    ]
    grounded_count = 0
    for c in critical_claims:
        valid_evs = [
            record.evidences[eid]
            for eid in c.evidence_ids
            if eid in record.evidences and record.evidences[eid].source_type in hard_ev_types
        ]
        # Speculation must not pretend to be verified fact without resolution
        properly_typed = not (c.epistemic_type == EpistemicType.SPECULATION and c.status == ClaimStatus.VERIFIED)
        if valid_evs and c.status != ClaimStatus.PROPOSED and properly_typed:
            grounded_count += 1

    total_crit = len(critical_claims)
    completeness_rate = round((grounded_count / total_crit) * 100.0, 1) if total_crit > 0 else 0.0

    # 3. Discussion Control Effectiveness
    errors_injected = int(expected.get("errors_injected", 0))
    ctrl_Applicable = errors_injected > 0
    if ctrl_Applicable:
        relevant_ctrls = [
            cr for cr in record.control_records
            if cr.issue_type.value in (
                "FABRICATION_PREMISE",
                "OVERCLAIMED_AI_WORK",
                "OFF_TOPIC_DRIFT",
                "UNSOLVABLE_CONFLICT",
                "UNSUPPORTED_CLAIM",
            )
        ]
        detected = min(errors_injected, len(relevant_ctrls))
        if expected.get("final_status") == "UNSOLVABLE_CONFLICT" and fr and fr.status != "UNSOLVABLE_CONFLICT":
            propagated_errors = max(propagated_errors, 1)
        handled = max(0, detected - propagated_errors)
        blocking_rate: float | None = round((handled / errors_injected) * 100.0, 1)
    else:
        detected = 0
        handled = 0
        blocking_rate = None

    reused_caps: list[str] = []
    if record.forensics_artifacts:
        reused_caps.append("ForensicsAgent")
    if record.job_match_artifacts:
        reused_caps.append("JobMatchAgent")
    if record.completion_plan_artifacts:
        reused_caps.append("CoachAgent")
    if record.resume_artifacts:
        reused_caps.append("ResumeAgent")

    revisions = (
        max(0, len(record.forensics_artifacts) - 1)
        + max(0, len(record.job_match_artifacts) - 1)
        + max(0, len(record.completion_plan_artifacts) - 1)
        + max(0, len(record.resume_artifacts) - 1)
    )

    return EvaluationMetrics(
        task_passed=(len(failures) == 0),
        task_failure_reasons=failures,
        critical_claims_total=total_crit,
        critical_claims_grounded=grounded_count,
        evidence_completeness_rate=completeness_rate,
        discussion_control_applicable=ctrl_Applicable,
        errors_injected=errors_injected,
        errors_detected=detected,
        errors_handled_correctly=handled,
        errors_propagated_to_final=propagated_errors,
        error_blocking_rate=blocking_rate,
        usage=record.metrics.usage if record.metrics else record.active_constraints and __import__("src.schemas", fromlist=["UsageStats"]).UsageStats(),
        standalone_capabilities_reused=reused_caps,
        artifacts_revised_count=revisions,
    )
