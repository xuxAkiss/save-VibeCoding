"""Agent 2: JobMatchAgent (岗位匹配与可视化分析师)."""

from __future__ import annotations

import json
from typing import Any, Literal

from src.agents.base import BaseVibeAgent
from src.schemas import (
    CareerConstraints,
    ClaimDraft,
    EpistemicType,
    EvidenceRecord,
    JobMatchArtifact,
    ProjectForensicsArtifact,
)


JOB_MATCH_SYSTEM_PROMPT = """你是 VibeResume 系统的 Agent 2：岗位匹配与可视化分析师 (JobMatchAgent)。
你已调用确定性岗位对标与绘图工具（E-JOB-*），获得了该项目在市场岗位上的：
- 表面技术栈匹配度 (surface_match_score) vs 用户真实实证匹配度 (honest_match_score) 与泡沫差 (inflation_gap)；
- 六维技术能力雷达图数据及两张落盘可视化图表路径；
- 是否需要触发选岗方向校准 (pivot_recommended)。

请基于上述硬核数据输出简洁专业的分析，严禁篡改工具计算出的分值。
严格仅输出一个 JSON 对象：
{
  "market_positioning_summary": "客观解读该项目真实偏向哪类岗位、为何表面匹配度与真实匹配度存在差距，以及选岗建议",
  "chat_reply": "面向群聊的角色发言（点明推荐岗位、实证得分、泡沫风险点及已生成的可视化图表）"
}"""


class JobMatchAgent(BaseVibeAgent):
    """Agent 2: Matches verified vs surface project skills to market JDs and renders visual charts."""

    name = "JobMatchAgent"
    role_title = "岗位匹配与可视化分析师"

    def execute(
        self,
        forensics: ProjectForensicsArtifact,
        constraints: CareerConstraints,
        chart_prefix: str = "standalone_job",
        invocation_mode: Literal["standalone", "group_chat"] = "standalone",
        upstream_claim_ids: list[str] | None = None,
        chat_context: str = "",
        step_id: int = 2,
    ) -> tuple[JobMatchArtifact, list[EvidenceRecord], str]:
        det_res, evidences = self.toolbox.match_jobs_and_visualize(
            forensics=forensics,
            constraints=constraints,
            chart_prefix=chart_prefix,
            step_id=step_id,
        )
        ev_ids = list(forensics.evidence_ids[:2]) + list(det_res["evidence_ids"])

        user_prompt = json.dumps(
            {
                "project_name": forensics.project_name,
                "requested_target_role": det_res["requested_target_role"],
                "effective_recommended_role": det_res["effective_recommended_role"],
                "effective_recommended_title": det_res["effective_recommended_title"],
                "pivot_recommended": det_res["pivot_recommended"],
                "pivot_reason": det_res["pivot_reason"],
                "top_matches": [m.model_dump() for m in det_res["role_matches"][:4]],
                "radar_dimensions": det_res["radar_dimensions"],
                "radar_honest_scores": det_res["radar_honest_scores"],
                "radar_surface_scores": det_res["radar_surface_scores"],
                "exclude_frontend_emphasis": constraints.exclude_frontend_emphasis,
                "chat_context": chat_context[:600],
            },
            ensure_ascii=False,
            indent=2,
        )

        llm_resp = self.llm.chat_json(
            system_prompt=JOB_MATCH_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            role_tag=self.name,
        )
        parsed = llm_resp.parsed_json

        top_eff = next(
            (m for m in det_res["role_matches"] if m.role_key == det_res["effective_recommended_role"]),
            det_res["role_matches"][0],
        )
        pos_summary = str(parsed.get("market_positioning_summary") or "").strip()
        if not pos_summary:
            pos_summary = (
                f"该项目最契合「{top_eff.job_title}」（实证匹配度 {top_eff.honest_match_score}% / 表面栈匹配度 {top_eff.surface_match_score}%）。"
                + (f" {det_res['pivot_reason']}" if det_res["pivot_recommended"] else "")
            )

        ver = self.next_version()
        claims: list[ClaimDraft] = [
            ClaimDraft(
                category="job_positioning",
                epistemic_type=EpistemicType.INFERENCE,
                statement=(
                    f"岗位适配结论：主推投递「{top_eff.job_title}」（实证匹配度 {top_eff.honest_match_score}%，"
                    f"表面匹配度 {top_eff.surface_match_score}%，Vibe 泡沫差 {top_eff.inflation_gap}%）。"
                    + (f" 已触发选岗校准：{det_res['pivot_reason']}" if det_res["pivot_recommended"] else "")
                ),
                structured_data={
                    "recommended_role": det_res["effective_recommended_role"],
                    "recommended_title": det_res["effective_recommended_title"],
                    "honest_match_score": top_eff.honest_match_score,
                    "surface_match_score": top_eff.surface_match_score,
                    "pivot_recommended": det_res["pivot_recommended"],
                },
                evidence_ids=ev_ids,
                depends_on_constraints=["target_role", "exclude_frontend_emphasis", "custom_jd_text"],
                depends_on_claims=list(upstream_claim_ids or []),
                critical=True,
            )
        ]

        artifact = JobMatchArtifact(
            artifact_id=f"ART-JOBMATCH-v{ver}",
            version=ver,
            invocation_mode=invocation_mode,
            requested_target_role=det_res["requested_target_role"],
            effective_recommended_role=det_res["effective_recommended_role"],
            effective_recommended_title=det_res["effective_recommended_title"],
            pivot_recommended=det_res["pivot_recommended"],
            pivot_reason=det_res["pivot_reason"],
            parsed_custom_jd=det_res.get("parsed_custom_jd"),
            catalog_total_evaluated=det_res.get("catalog_total_evaluated", len(det_res["role_matches"])),
            role_matches=det_res["role_matches"],
            radar_dimensions=det_res["radar_dimensions"],
            radar_honest_scores=det_res["radar_honest_scores"],
            radar_surface_scores=det_res["radar_surface_scores"],
            radar_target_scores=det_res["radar_target_scores"],
            bar_chart_path=det_res["bar_chart_path"],
            radar_chart_path=det_res["radar_chart_path"],
            market_positioning_summary=pos_summary,
            evidence_ids=ev_ids,
            claims=claims,
        )
        chat_reply = str(parsed.get("chat_reply") or pos_summary).strip()
        if invocation_mode == "group_chat":
            up_str = ", ".join(upstream_claim_ids or []) or "上游取证事实"
            pivot_tag = (
                f"\n【选岗方向对质校准 → @CoachAgent @ResumeAgent】{det_res['pivot_reason']}"
                if det_res["pivot_recommended"]
                else f"\n【致 @CoachAgent @ResumeAgent 选岗同步】表面技术栈匹配度 {top_eff.surface_match_score}% vs 个人实证匹配度 {top_eff.honest_match_score}%（泡沫差 {top_eff.inflation_gap}%），请围绕「{top_eff.job_title}」对齐补全与简历重点。"
            )
            chat_reply = f"【引用 @ForensicsAgent ({up_str})】{chat_reply}{pivot_tag}"
        return artifact, evidences, chat_reply

    def run_standalone(self, payload: dict[str, Any]) -> tuple[JobMatchArtifact, list[EvidenceRecord]]:
        all_evidences: list[EvidenceRecord] = []
        if "forensics_artifact" in payload and isinstance(payload["forensics_artifact"], dict):
            forensics = ProjectForensicsArtifact(**payload["forensics_artifact"])
        else:
            proj_in = payload.get("project_bundle") or payload.get("project_id") or "PROJ-RAG-VIBE"
            bundle = self.toolbox.resolve_project_bundle(proj_in)
            f_res, f_evs = self.toolbox.analyze_project_forensics(bundle, step_id=1)
            all_evidences.extend(f_evs)
            forensics = ProjectForensicsArtifact(**f_res)

        constraints = CareerConstraints(**(payload.get("constraints") or {}))
        artifact, j_evs, _ = self.execute(
            forensics=forensics,
            constraints=constraints,
            chart_prefix=payload.get("chart_prefix", f"ut_{forensics.project_id.lower()}"),
            invocation_mode="standalone",
            step_id=2,
        )
        all_evidences.extend(j_evs)
        return artifact, all_evidences
