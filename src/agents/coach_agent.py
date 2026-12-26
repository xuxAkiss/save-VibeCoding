"""Agent 3: CoachAgent (面试质询与能力补全教练)."""

from __future__ import annotations

import json
from typing import Any, Literal

from src.agents.base import BaseVibeAgent
from src.schemas import (
    CareerConstraints,
    ClaimDraft,
    CompletionPlanArtifact,
    EpistemicType,
    EvidenceRecord,
    ProjectForensicsArtifact,
)


COACH_SYSTEM_PROMPT = """你是 VibeResume 系统的 Agent 3：面试质询与能力补全教练 (CoachAgent)。
你的职责是站在严苛技术面试官与导师双重角度，基于：
- Agent 1 查出的 AI 代劳盲区 (ai_delegated_techs) 与实证核心技术 (verified_core_techs)；
- 确定性学时规划工具在用户时间预算内排出的微实验清单（E-PLAN-*，严禁超出预算学时）；
给出：
1. storytelling_pitch_guide：教用户在面试 2 分钟项目介绍中如何诚实、自信地讲清楚『自己主导的架构决策』与『如何利用并驾驭 AI 工具完成工程闭环』；
2. coaching_summary：对当前准备策略（深度补全或急面突击止损）的总结建议；
3. chat_reply：面向群聊的质询与辅导发言（指出哪些模块一旦在简历吹过头会被问穿，以及需要配合 Agent 4 放到『微实验解锁区』的边界）。

严格仅输出一个 JSON 对象：
{
  "storytelling_pitch_guide": "面向面试官的 STAR 项目讲述话术指南",
  "coaching_summary": "能力补全与时间分配策略总结",
  "chat_reply": "面向群聊的角色发言"
}"""


class CoachAgent(BaseVibeAgent):
    """Agent 3: Challenges AI-delegated blindspots and builds time-boxed hands-on completion plans."""

    name = "CoachAgent"
    role_title = "面试质询与能力补全教练"

    def execute(
        self,
        forensics: ProjectForensicsArtifact,
        target_role: str,
        constraints: CareerConstraints,
        invocation_mode: Literal["standalone", "group_chat"] = "standalone",
        upstream_claim_ids: list[str] | None = None,
        chat_context: str = "",
        step_id: int = 3,
    ) -> tuple[CompletionPlanArtifact, list[EvidenceRecord], str]:
        det_res, evidences = self.toolbox.plan_capability_completion(
            forensics=forensics,
            target_role_key=target_role,
            constraints=constraints,
            step_id=step_id,
        )
        ev_ids = list(forensics.evidence_ids[:2]) + list(det_res["evidence_ids"])

        user_prompt = json.dumps(
            {
                "project_name": forensics.project_name,
                "target_role": target_role,
                "schedule_mode": det_res["schedule_mode"],
                "prep_days": det_res["prep_days"],
                "available_hours": det_res["available_hours"],
                "total_planned_hours": det_res["total_planned_hours"],
                "exclude_frontend_emphasis": constraints.exclude_frontend_emphasis,
                "verified_core_techs": forensics.verified_core_techs,
                "ai_delegated_techs": forensics.ai_delegated_techs,
                "micro_experiments": [e.model_dump() for e in det_res["micro_experiments"]],
                "high_risk_questions": [q.model_dump() for q in det_res["high_risk_questions"]],
                "deferred_topics": det_res["deferred_topics"],
                "chat_context": chat_context[:600],
            },
            ensure_ascii=False,
            indent=2,
        )

        llm_resp = self.llm.chat_json(
            system_prompt=COACH_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            role_tag=self.name,
        )
        parsed = llm_resp.parsed_json

        pitch_guide = str(parsed.get("storytelling_pitch_guide") or "").strip()
        if not pitch_guide:
            pitch_guide = (
                f"开场聚焦本人主导的 {', '.join(forensics.verified_core_techs[:3]) or '核心设计'} 架构权衡与问题排查；"
                f"对 {', '.join(forensics.ai_delegated_techs[:2]) or '辅助模块'} 坦诚说明采用 AI 协同提效并主动展示微实验边界验证成果。"
            )

        coaching_summary = str(parsed.get("coaching_summary") or "").strip()
        if not coaching_summary:
            coaching_summary = (
                f"采用 `{det_res['schedule_mode']}` 模式：在 {det_res['available_hours']}h 预算内规划 "
                f"{len(det_res['micro_experiments'])} 项微实验（共 {det_res['total_planned_hours']}h），"
                f"覆盖高危追问点 {len(det_res['high_risk_questions'])} 个。"
            )

        ver = self.next_version()
        claims: list[ClaimDraft] = [
            ClaimDraft(
                category="completion_plan",
                epistemic_type=EpistemicType.INFERENCE,
                statement=(
                    f"能力补全计划（{det_res['schedule_mode']}）：针对岗位 `{target_role}`，在 {det_res['available_hours']}h 上限内"
                    f"排入 {len(det_res['micro_experiments'])} 个去泡沫微实验（总计 {det_res['total_planned_hours']}h），"
                    f"识别 {len(det_res['high_risk_questions'])} 个高危面试追问边界。"
                ),
                structured_data={
                    "target_role": target_role,
                    "schedule_mode": det_res["schedule_mode"],
                    "available_hours": det_res["available_hours"],
                    "total_planned_hours": det_res["total_planned_hours"],
                    "exp_ids": [e.exp_id for e in det_res["micro_experiments"]],
                },
                evidence_ids=ev_ids,
                depends_on_constraints=["target_role", "prep_days", "hours_per_day", "exclude_frontend_emphasis", "custom_jd_text"],
                depends_on_claims=list(upstream_claim_ids or []),
                critical=True,
            )
        ]

        artifact = CompletionPlanArtifact(
            artifact_id=f"ART-COACH-v{ver}",
            version=ver,
            invocation_mode=invocation_mode,
            target_role=target_role,
            prep_days=det_res["prep_days"],
            available_hours=det_res["available_hours"],
            total_planned_hours=det_res["total_planned_hours"],
            schedule_mode=det_res["schedule_mode"],
            high_risk_questions=det_res["high_risk_questions"],
            micro_experiments=det_res["micro_experiments"],
            backlog_experiments=det_res.get("backlog_experiments", []),
            deferred_topics=det_res["deferred_topics"],
            storytelling_pitch_guide=pitch_guide,
            coaching_summary=coaching_summary,
            evidence_ids=ev_ids,
            claims=claims,
        )
        chat_reply = str(parsed.get("chat_reply") or coaching_summary).strip()
        if invocation_mode == "group_chat":
            up_str = ", ".join(upstream_claim_ids or []) or "上游结论"
            blind_preview = ", ".join(forensics.ai_delegated_techs[:4]) or "无"
            redline_warn = (
                f"\n【面试官视角红线质询 → @ResumeAgent】基于 {up_str}，项目中的 [{blind_preview}] 缺乏本人架构/排错日志支撑，"
                f"面试深挖必穿帮！我已在 {det_res['available_hours']}h 预算内排入 {len(det_res['micro_experiments'])} 项微实验（{det_res['total_planned_hours']}h），"
                "请主编在正文中严禁将其包装为『独立从零纯手写』，必须隔离至微实验解锁储备区！"
            )
            chat_reply = f"{chat_reply}{redline_warn}"
        return artifact, evidences, chat_reply

    def run_standalone(self, payload: dict[str, Any]) -> tuple[CompletionPlanArtifact, list[EvidenceRecord]]:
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
        artifact, c_evs, _ = self.execute(
            forensics=forensics,
            target_role=target_role,
            constraints=constraints,
            invocation_mode="standalone",
            step_id=3,
        )
        all_evidences.extend(c_evs)
        return artifact, all_evidences
