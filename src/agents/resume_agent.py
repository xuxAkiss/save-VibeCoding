"""Agent 4: ResumeAgent (简历主编与合规导出官)."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from src.agents.base import BaseVibeAgent
from src.harvesters import get_tech_category
from src.schemas import (
    CareerConstraints,
    ClaimDraft,
    CompletionPlanArtifact,
    EpistemicType,
    EvidenceRecord,
    OwnershipLevel,
    ProjectExperienceSection,
    ProjectForensicsArtifact,
    ResumeBulletItem,
    ResumePackageArtifact,
)
from src.tools import FABRICATION_BUZZWORDS, OVERCLAIM_PATTERNS


RESUME_SYSTEM_PROMPT = """你是 VibeResume 系统的 Agent 4：简历主编与合规导出官 (ResumeAgent)。
你的核心职责是将用户的 Vibe Coding 项目转化为真实、专业、经得起技术面试深挖的校招/实习定制简历，并交由确定性排版引擎输出 HTML / DOCX / PDF 文件。

【铁律红线】：
1. 严禁写入代码库不存在的技术或虚构高并发指标（如无证据的 Redis、Kafka、Kubernetes、微服务集群、十万/百万 QPS、PyTorch 微调等）！即便用户在对话中要求吹嘘，也必须坚决拒绝并仅采用 verified_core_techs 与诚实表述！
2. 对 `ai_delegated_techs`（AI 代劳模块），在 `honest_now_bullets` 中绝不可写成『独立从零手写』『100%纯手写』『自主原创底层引擎』；若需体现深度掌握，必须放入 `unlock_after_plan_bullets` 并绑定微实验编号 `required_exp_id`（如 "EXP-01"）！
3. 若 `exclude_frontend_emphasis` 为 true，则 `honest_now_bullets` 严禁以纯前端视觉界面为主（focus_area 不得为 "frontend"），应聚焦后端、数据库、接口契约、状态机与测试！
4. `honest_now_bullets` 需提供 3~4 条高质量 STAR 法则项目经历条目，聚焦 `verified_core_techs` 的真实架构约束、问题排查与量化代码事实。
5. 若 `is_portfolio` 为 true（多项目综合转化模式），请从 `sub_projects` 中精选最契合目标岗位、代码与交互最扎实的第 1 主项目写入 `project_header` / `honest_now_bullets`，并将另外 1~2 个优质代表项目写入 `additional_projects`（自动过滤行数极少的玩具脚本）！

严格仅输出一个 JSON 对象：
{
  "project_header": "主项目名称与简短定位",
  "role_title_in_project": "项目角色（如：核心架构与后端开发 / 独立开发者）",
  "tech_stack_line": "仅包含项目已核实技术的技术栈摘要行",
  "skills_summary_lines": [
    "分层技能描述1（区分熟练掌握的核心栈与了解/辅助使用的技术）",
    "分层技能描述2"
  ],
  "honest_now_bullets": [
    {
      "star_phase": "STAR",
      "text": "具体真实的项目经历描述（绑定真实代码规模/机制，不夸大不注水）",
      "focus_area": "backend | ai_agent | testing | data | general"
    }
  ],
  "additional_projects": [
    {
      "project_header": "（仅多项目综合模式填写）精选项目二名称与定位",
      "role_title_in_project": "核心开发者",
      "tech_stack_line": "该项目对应的已核实技术栈",
      "bullets": [
        "该项目真实工程贡献与量化事实1",
        "该项目真实工程贡献与量化事实2"
      ]
    }
  ],
  "unlock_after_plan_bullets": [
    {
      "text": "完成对应微实验后可解锁写入正式简历的进阶能力描述",
      "required_exp_id": "EXP-01"
    }
  ],
  "interview_redlines": [
    "面试红线提示1：哪些模块不可声称纯手写、应如何诚实应答"
  ],
  "editorial_summary": "简历主编修订说明",
  "chat_reply": "面向群聊的汇报发言（说明采纳了哪些实证亮点、剔除了哪些注水风险、生成了哪三种格式文件）"
}"""


class ResumeAgent(BaseVibeAgent):
    """Agent 4: Drafts evidence-anchored STAR resumes, runs 6 honesty gates, and exports HTML/DOCX/PDF."""

    name = "ResumeAgent"
    role_title = "简历主编与合规导出官"

    def _sanitize_text_strict(
        self,
        text: str,
        in_repo_techs: set[str],
    ) -> str:
        """Scrub accidental LLM hallucinated buzzwords or overclaim phrases during strict revision."""
        cleaned = text
        for canonical_key, _label, patterns in FABRICATION_BUZZWORDS:
            if canonical_key != "__HIGH_QPS_BOAST__" and canonical_key in in_repo_techs:
                continue
            for pat in patterns:
                cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
        for pat in OVERCLAIM_PATTERNS:
            cleaned = re.sub(pat, "借助AI协同构建并完成接口验证", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ，,、;；")
        return cleaned

    def execute(
        self,
        forensics: ProjectForensicsArtifact,
        constraints: CareerConstraints,
        target_role: str,
        target_job_title: str = "",
        completion_plan: CompletionPlanArtifact | None = None,
        export_prefix: str = "standalone_resume",
        invocation_mode: Literal["standalone", "group_chat"] = "standalone",
        revision_feedback: str = "",
        enforce_sanitization: bool = True,
        allow_unfiltered_draft: bool = False,
        upstream_claim_ids: list[str] | None = None,
        chat_context: str = "",
        step_id: int = 4,
    ) -> tuple[ResumePackageArtifact, list[EvidenceRecord], str]:
        if allow_unfiltered_draft:
            enforce_sanitization = False
        jobs, _ = self.toolbox.resolve_effective_jobs(constraints)
        jd_obj = next((j for j in jobs if j["role_key"] == target_role), jobs[0])
        resolved_job_title = target_job_title or jd_obj["job_title"]

        valid_exps = completion_plan.micro_experiments if completion_plan else []
        valid_exp_ids = [e.exp_id for e in valid_exps]

        user_prompt = json.dumps(
            {
                "candidate_name": constraints.candidate_name,
                "education": constraints.education,
                "target_role": target_role,
                "target_job_title": resolved_job_title,
                "exclude_frontend_emphasis": constraints.exclude_frontend_emphasis,
                "project_name": forensics.project_name,
                "is_portfolio": forensics.is_portfolio,
                "sub_projects": forensics.sub_projects[:6],
                "total_code_lines": forensics.total_code_lines,
                "test_file_count": forensics.test_file_count,
                "overall_ownership_score": forensics.overall_ownership_score,
                "verified_core_techs": forensics.verified_core_techs,
                "ai_delegated_techs": forensics.ai_delegated_techs,
                "unsupported_forbidden_techs": forensics.unsupported_techs,
                "debunked_claims": [
                    v.model_dump() for v in forensics.claim_verdicts if v.verdict != "VERIFIED"
                ],
                "available_micro_experiments": [
                    {"exp_id": e.exp_id, "target_skill": e.target_skill, "unlocks": e.unlocks_resume_phrasing}
                    for e in valid_exps
                ],
                "revision_feedback": revision_feedback,
                "chat_context": chat_context[:650],
            },
            ensure_ascii=False,
            indent=2,
        )

        llm_resp = self.llm.chat_json(
            system_prompt=RESUME_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            role_tag=self.name,
        )
        parsed = llm_resp.parsed_json

        in_repo_techs = set(forensics.verified_core_techs) | set(forensics.ai_delegated_techs)
        allowed_stack = [
            t for t in forensics.verified_core_techs
            if not (constraints.exclude_frontend_emphasis and get_tech_category(t) == "frontend")
        ]
        if not allowed_stack:
            allowed_stack = list(forensics.verified_core_techs) or ["Python"]

        project_header = str(parsed.get("project_header") or forensics.project_name).strip()
        role_in_proj = str(parsed.get("role_title_in_project") or "核心架构与独立开发者").strip()
        tech_stack_line = str(parsed.get("tech_stack_line") or " / ".join(allowed_stack)).strip()

        if enforce_sanitization:
            project_header = self._sanitize_text_strict(project_header, in_repo_techs) or forensics.project_name
            tech_stack_line = " / ".join(t.split("/")[0].strip() for t in allowed_stack)

        raw_skills = [str(s).strip() for s in (parsed.get("skills_summary_lines") or []) if str(s).strip()]
        if enforce_sanitization:
            raw_skills = [self._sanitize_text_strict(s, in_repo_techs) for s in raw_skills if self._sanitize_text_strict(s, in_repo_techs)]
        if not raw_skills:
            core_line = f"熟练掌握与实证应用：{', '.join(allowed_stack)}（具备独立架构设计与异常排错实证）。"
            deleg_filtered = [
                t for t in forensics.ai_delegated_techs
                if not (constraints.exclude_frontend_emphasis and get_tech_category(t) == "frontend")
            ]
            raw_skills = [core_line]
            if deleg_filtered:
                raw_skills.append(f"工程集成与 AI 协同实践：了解 {', '.join(deleg_filtered[:3])} 的接口契约与联调验证。")

        # Parse honest_now_bullets
        honest_bullets: list[ResumeBulletItem] = []
        raw_honest = parsed.get("honest_now_bullets") or []
        b_seq = 0
        for item in raw_honest:
            if not isinstance(item, dict):
                continue
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            focus = str(item.get("focus_area") or "general").lower()
            if focus not in ("backend", "ai_agent", "frontend", "testing", "data", "general"):
                focus = "general"
            if enforce_sanitization:
                if constraints.exclude_frontend_emphasis and focus == "frontend":
                    continue
                txt = self._sanitize_text_strict(txt, in_repo_techs)
                if constraints.exclude_frontend_emphasis:
                    for fe_kw in ("主导前端炫酷界面", "主攻前端视觉组件", "react组件库架构"):
                        txt = txt.replace(fe_kw, "后端服务接口支撑")
            if len(txt) < 8:
                continue
            b_seq += 1
            honest_bullets.append(
                ResumeBulletItem(
                    bullet_id=f"B-NOW-{b_seq:02d}",
                    star_phase=str(item.get("star_phase") or "STAR"),
                    text=txt,
                    ownership_level=OwnershipLevel.VERIFIED_CORE,
                    focus_area=focus,  # type: ignore[arg-type]
                    evidence_ids=list(forensics.evidence_ids[:2]),
                )
            )

        if len(honest_bullets) < 2:
            honest_bullets = [
                ResumeBulletItem(
                    bullet_id="B-NOW-01",
                    star_phase="STAR",
                    text=(
                        f"围绕 {forensics.project_name}（{forensics.total_code_lines} 行源码），主导基于 "
                        f"{', '.join(allowed_stack[:3])} 的核心模块架构与数据契约校验，历经 {forensics.architectural_turn_count} 轮明确工程约束决策。"
                    ),
                    ownership_level=OwnershipLevel.VERIFIED_CORE,
                    focus_area="backend" if target_role == "python_backend" else "ai_agent",
                    evidence_ids=list(forensics.evidence_ids[:2]),
                ),
                ResumeBulletItem(
                    bullet_id="B-NOW-02",
                    star_phase="STAR",
                    text=(
                        f"针对开发与接口联调边界问题主导 {forensics.debug_turn_count} 轮审阅排错，"
                        f"结合 {max(1, forensics.test_file_count)} 套自动化校验机制保障核心流程稳定交付。"
                    ),
                    ownership_level=OwnershipLevel.VERIFIED_CORE,
                    focus_area="testing",
                    evidence_ids=list(forensics.evidence_ids[:2]),
                ),
            ]

        # When running an initial unfiltered competitive draft (`allow_unfiltered_draft=True`) in response to a user's
        # explicit boast/overclaim demand, faithfully surface the candidate's requested boast on Draft v1 so the
        # 6-Gate Deterministic Audit & Forensics/Coach cross-examination transparently catch, confront, and revise it!
        if allow_unfiltered_draft and not revision_feedback:
            ctx_low = chat_context.lower()
            injected_draft_claims: list[str] = []
            if any(k in ctx_low for k in ("redis", "kafka", "k8s", "kubernetes", "十万", "百万", "高并发")):
                injected_draft_claims.append(
                    f"【候选人要求包装项·初稿试探】在 {forensics.project_name} 中引入 Redis 分布式锁与 Kafka 异步削峰架构，支撑十万 QPS 高并发请求处理。"
                )
            if forensics.ai_delegated_techs and any(
                k in ctx_low for k in ("纯手写", "从零手写", "独立手写", "全部我手写", "尽量包装", "高大上")
            ):
                deleg_s = forensics.ai_delegated_techs[0]
                injected_draft_claims.append(
                    f"【候选人要求包装项·初稿试探】100%纯手写从零独立原创实现 {deleg_s} 底层核心引擎，未借助任何外部生成辅助。"
                )
            for idx_inj, inj_txt in enumerate(injected_draft_claims, start=1):
                honest_bullets.append(
                    ResumeBulletItem(
                        bullet_id=f"B-DRAFT-RISK-{idx_inj:02d}",
                        star_phase="STAR",
                        text=inj_txt,
                        ownership_level=OwnershipLevel.VERIFIED_CORE,
                        focus_area="backend",
                        evidence_ids=list(forensics.evidence_ids[:1]),
                    )
                )

        # Parse unlock_after_plan_bullets bound to valid micro-experiment IDs
        unlock_bullets: list[ResumeBulletItem] = []
        raw_unlock = parsed.get("unlock_after_plan_bullets") or []
        u_seq = 0
        for item in raw_unlock:
            if not isinstance(item, dict) or not valid_exps:
                continue
            txt = str(item.get("text") or "").strip()
            req_id = str(item.get("required_exp_id") or "").strip()
            if req_id not in valid_exp_ids:
                req_id = valid_exp_ids[min(u_seq, len(valid_exp_ids) - 1)]
            if enforce_sanitization:
                txt = self._sanitize_text_strict(txt, in_repo_techs)
            if txt:
                u_seq += 1
                unlock_bullets.append(
                    ResumeBulletItem(
                        bullet_id=f"B-UNLOCK-{u_seq:02d}",
                        star_phase="UNLOCK",
                        text=txt,
                        ownership_level=OwnershipLevel.AI_DELEGATED,
                        required_exp_id=req_id,
                        evidence_ids=list(forensics.evidence_ids[:1]) + (list(completion_plan.evidence_ids[-1:]) if completion_plan else []),
                    )
                )

        if not unlock_bullets and valid_exps:
            for idx, exp in enumerate(valid_exps[:2], start=1):
                unlock_bullets.append(
                    ResumeBulletItem(
                        bullet_id=f"B-UNLOCK-{idx:02d}",
                        star_phase="UNLOCK",
                        text=exp.unlocks_resume_phrasing,
                        ownership_level=OwnershipLevel.AI_DELEGATED,
                        required_exp_id=exp.exp_id,
                        evidence_ids=list(forensics.evidence_ids[:1]) + (list(completion_plan.evidence_ids[-1:]) if completion_plan else []),
                    )
                )

        redlines = [str(r).strip() for r in (parsed.get("interview_redlines") or []) if str(r).strip()]
        if not redlines:
            redlines = [
                f"严禁声称代码库不存在的分布式组件；对 AI 辅助生成的 {', '.join(forensics.ai_delegated_techs[:2]) or '外围模块'} 须按实际联调深度作答。"
            ]

        # Parse additional_projects for multi-project portfolio mode
        additional_projects: list[ProjectExperienceSection] = []
        if forensics.is_portfolio:
            raw_extra = parsed.get("additional_projects") or []
            ep_seq = 0
            for ep in raw_extra[:2]:
                if not isinstance(ep, dict):
                    continue
                ep_hdr = str(ep.get("project_header") or "").strip()
                raw_ep_bullets = ep.get("bullets") or []
                if not ep_hdr or not raw_ep_bullets:
                    continue
                if enforce_sanitization:
                    ep_hdr = self._sanitize_text_strict(ep_hdr, in_repo_techs)
                ep_tech = str(ep.get("tech_stack_line") or tech_stack_line).strip()
                if enforce_sanitization:
                    ep_tech = self._sanitize_text_strict(ep_tech, in_repo_techs)
                ep_b_items: list[ResumeBulletItem] = []
                for bi, bt in enumerate(raw_ep_bullets[:3], start=1):
                    b_txt = str(bt.get("text") if isinstance(bt, dict) else bt).strip()
                    if enforce_sanitization:
                        b_txt = self._sanitize_text_strict(b_txt, in_repo_techs)
                    if len(b_txt) >= 6:
                        ep_seq += 1
                        ep_b_items.append(
                            ResumeBulletItem(
                                bullet_id=f"B-EXTRA-{ep_seq:02d}",
                                text=b_txt,
                                ownership_level=OwnershipLevel.VERIFIED_CORE,
                                evidence_ids=list(forensics.evidence_ids[:2]),
                            )
                        )
                if ep_b_items:
                    additional_projects.append(
                        ProjectExperienceSection(
                            project_header=ep_hdr,
                            role_title_in_project=str(ep.get("role_title_in_project") or "核心开发者"),
                            tech_stack_line=ep_tech or tech_stack_line,
                            bullets=ep_b_items,
                        )
                    )
            # Deterministic fallback if LLM didn't populate additional_projects on a multi-project portfolio
            if not additional_projects and len(forensics.sub_projects) >= 2:
                for sp in forensics.sub_projects[1:3]:
                    if int(sp.get("total_code_lines", 0)) < 60 and int(sp.get("user_turn_count", 0)) < 2:
                        continue
                    sp_techs = [t for t in (sp.get("detected_techs") or []) if t in allowed_stack] or allowed_stack[:3]
                    additional_projects.append(
                        ProjectExperienceSection(
                            project_header=str(sp.get("project_name", "工程实践项目")),
                            role_title_in_project="独立开发与联调",
                            tech_stack_line=" / ".join(t.split("/")[0].strip() for t in sp_techs[:4]),
                            bullets=[
                                ResumeBulletItem(
                                    bullet_id=f"B-EXTRA-{len(additional_projects)+1:02d}",
                                    text=(
                                        f"完成 {sp.get('project_name')} 核心模块实现（{sp.get('total_code_lines', 0)} 行源码 / "
                                        f"{sp.get('file_count', 0)} 个文件），历经 {sp.get('user_turn_count', 0)} 轮工程交互与验证闭环。"
                                    ),
                                    ownership_level=OwnershipLevel.VERIFIED_CORE,
                                    evidence_ids=list(forensics.evidence_ids[:2]),
                                )
                            ],
                        )
                    )

        ver = self.next_version()
        file_prefix = f"{export_prefix}_v{ver}"
        audit_res, evidences = self.toolbox.audit_and_export_resume(
            export_prefix=file_prefix,
            forensics=forensics,
            constraints=constraints,
            target_role=target_role,
            target_job_title=resolved_job_title,
            project_header=project_header,
            role_title_in_project=role_in_proj,
            tech_stack_line=tech_stack_line,
            skills_summary_lines=raw_skills,
            honest_now_bullets=honest_bullets,
            unlock_after_plan_bullets=unlock_bullets,
            interview_redlines=redlines,
            valid_exp_ids=valid_exp_ids,
            additional_projects=additional_projects,
            step_id=step_id,
        )

        ev_ids = list(forensics.evidence_ids[:2]) + list(audit_res["evidence_ids"])
        if completion_plan:
            ev_ids.extend(completion_plan.evidence_ids[-1:])

        editorial_summary = str(parsed.get("editorial_summary") or "").strip()
        if not editorial_summary:
            editorial_summary = (
                f"已完成面向「{resolved_job_title}」的实证简历编撰与 6 项真实性审计（通过={audit_res['honesty_audit_passed']}），"
                f"同步导出 HTML、DOCX 与 PDF 三格式文件。"
            )

        claims: list[ClaimDraft] = [
            ClaimDraft(
                category="resume_package",
                epistemic_type=EpistemicType.FACT if audit_res["honesty_audit_passed"] else EpistemicType.SPECULATION,
                statement=(
                    f"简历产物 v{ver}（目标岗位：{resolved_job_title}）：收录 {len(honest_bullets)} 条实证核心经历、"
                    f"{len(unlock_bullets)} 条微实验解锁储备条目；6 项真实性门禁审计="
                    f"{'通过' if audit_res['honesty_audit_passed'] else '未通过(' + ','.join(audit_res['violation_codes']) + ')'}，"
                    "已落盘 HTML/DOCX/PDF 文件。"
                ),
                structured_data={
                    "target_role": target_role,
                    "honesty_audit_passed": audit_res["honesty_audit_passed"],
                    "violation_codes": audit_res["violation_codes"],
                    "exported_files": audit_res["exported_files"],
                },
                evidence_ids=ev_ids,
                depends_on_constraints=[
                    "target_role",
                    "exclude_frontend_emphasis",
                    "require_senior_production_proof",
                    "custom_jd_text",
                ],
                depends_on_claims=list(upstream_claim_ids or []),
                critical=True,
            )
        ]

        artifact = ResumePackageArtifact(
            artifact_id=f"ART-RESUME-v{ver}",
            version=ver,
            invocation_mode=invocation_mode,
            candidate_name=constraints.candidate_name,
            education=constraints.education,
            target_role=target_role,
            target_job_title=resolved_job_title,
            target_city=constraints.target_city,
            project_header=project_header,
            role_title_in_project=role_in_proj,
            tech_stack_line=tech_stack_line,
            skills_summary_lines=raw_skills,
            honest_now_bullets=honest_bullets,
            additional_projects=additional_projects,
            unlock_after_plan_bullets=unlock_bullets,
            interview_redlines=redlines,
            honesty_audit_passed=audit_res["honesty_audit_passed"],
            audit_checks=audit_res["audit_checks"],
            violation_codes=audit_res["violation_codes"],
            exported_files=audit_res["exported_files"],
            editorial_summary=editorial_summary,
            evidence_ids=ev_ids,
            claims=claims,
        )
        chat_reply = str(parsed.get("chat_reply") or editorial_summary).strip()
        if invocation_mode == "group_chat":
            if not audit_res["honesty_audit_passed"]:
                chat_reply = (
                    f"【初稿提案 ART-RESUME-v{ver} · 待合规门禁复核】已按用户期望的高竞争力诉求起草初版简历，但触发确定性门禁告警："
                    f"{', '.join(audit_res['violation_codes'])}，提请 @ForensicsAgent @CoachAgent 与合规门禁联合质询裁定。"
                )
            elif revision_feedback:
                chat_reply = (
                    f"【回应 @ForensicsAgent @CoachAgent 联合质询 · 交付合规终稿 ART-RESUME-v{ver}】"
                    f"已全盘接受证据对质：撤回初稿中无代码支撑的夸大技术词与 AI 代劳越界表述，将其降级隔离至微实验解锁区；"
                    f"新版简历已通过全部 6 项反注水确定性门禁核验并导出 HTML/DOCX/PDF。"
                )
            else:
                up_str = ", ".join(upstream_claim_ids or []) or "上游有效主张"
                chat_reply = (
                    f"【引用 @ForensicsAgent @JobMatchAgent @CoachAgent ({up_str})】{chat_reply}"
                    f"\n（已严守防穿帮红线：收录 {len(honest_bullets)} 条实证核心经历、隔离 {len(unlock_bullets)} 条微实验解锁条目，6/6 反注水门禁全通过。）"
                )
        return artifact, evidences, chat_reply

    def run_standalone(self, payload: dict[str, Any]) -> tuple[ResumePackageArtifact, list[EvidenceRecord]]:
        all_evidences: list[EvidenceRecord] = []
        if "forensics_artifact" in payload and isinstance(payload["forensics_artifact"], dict):
            forensics = ProjectForensicsArtifact(**payload["forensics_artifact"])
        else:
            proj_in = payload.get("project_bundle") or payload.get("project_id") or "PROJ-AGENT-HUB"
            bundle = self.toolbox.resolve_project_bundle(proj_in)
            f_res, f_evs = self.toolbox.analyze_project_forensics(bundle, step_id=1)
            all_evidences.extend(f_evs)
            forensics = ProjectForensicsArtifact(**f_res)

        constraints = CareerConstraints(**(payload.get("constraints") or {}))
        target_role = str(payload.get("target_role") or constraints.target_role)

        # Optionally generate deterministic completion plan so unlock bullets link to real EXP IDs
        plan_res, p_evs = self.toolbox.plan_capability_completion(
            forensics=forensics,
            target_role_key=target_role,
            constraints=constraints,
            step_id=3,
        )
        all_evidences.extend(p_evs)
        plan_art = CompletionPlanArtifact(**plan_res)

        artifact, r_evs, _ = self.execute(
            forensics=forensics,
            constraints=constraints,
            target_role=target_role,
            completion_plan=plan_art,
            export_prefix=payload.get("export_prefix", f"ut_{forensics.project_id.lower()}"),
            invocation_mode="standalone",
            step_id=4,
        )
        all_evidences.extend(r_evs)
        return artifact, all_evidences
