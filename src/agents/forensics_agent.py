"""Agent 1: ForensicsAgent (项目与交互取证官)."""

from __future__ import annotations

import json
from typing import Any, Literal

from src.agents.base import BaseVibeAgent
from src.schemas import (
    ClaimDraft,
    EpistemicType,
    EvidenceRecord,
    FalseClaimVerdict,
    ProjectBundle,
    ProjectForensicsArtifact,
)


FORENSICS_SYSTEM_PROMPT = """你是 VibeResume 系统的 Agent 1：项目与交互取证官 (ForensicsAgent)。
你的核心职责是依据确定性静态代码扫描结果（E-CODE-*）与多工具 Agent 交互日志统计（E-LOG-*），提炼：
1. 项目核心技术特点（project_highlights，2~4条，严禁编造代码库中不存在的技术）；
2. 用户在该项目中的真实作用总结（user_true_role_summary，客观区分用户亲自做的架构/排错决策与 AI 代劳生成的盲区模块）；
3. 尚待核实的不确定性（pending_uncertainties，例如缺少线上压测数据或部分 AI 生成模块未做破坏性测试）；
4. 对群聊上下文的回应说明（chat_reply）。

严格仅输出一个 JSON 对象，格式如下：
{
  "project_highlights": ["亮点1", "亮点2"],
  "user_true_role_summary": "客观总结用户在项目中的真实工程贡献与 AI 代劳边界",
  "pending_uncertainties": ["待核实项1"],
  "chat_reply": "面向群聊或用户的简洁取证汇报（引用证据编号并点明是否存在虚假夸大或代劳盲区）"
}"""


class ForensicsAgent(BaseVibeAgent):
    """Agent 1: Extracts verified ownership vs AI-delegated blindspots from code AST and agent logs."""

    name = "ForensicsAgent"
    role_title = "项目与交互取证官"

    def execute(
        self,
        project_input: str | dict[str, Any] | ProjectBundle,
        extra_claims_to_verify: list[str] | None = None,
        invocation_mode: Literal["standalone", "group_chat"] = "standalone",
        chat_context: str = "",
        step_id: int = 1,
    ) -> tuple[ProjectForensicsArtifact, list[EvidenceRecord], str]:
        bundle = self.toolbox.resolve_project_bundle(project_input)
        det_res, evidences = self.toolbox.analyze_project_forensics(
            bundle=bundle,
            extra_claims_to_verify=extra_claims_to_verify,
            step_id=step_id,
        )
        ev_ids = det_res["evidence_ids"]

        user_prompt = json.dumps(
            {
                "project_id": bundle.project_id,
                "project_name": bundle.project_name,
                "source_tools": det_res["source_tools"],
                "total_code_lines": det_res["total_code_lines"],
                "test_file_count": det_res["test_file_count"],
                "turn_breakdown": {
                    "user_total": det_res["user_turn_count"],
                    "architectural_decisions": det_res["architectural_turn_count"],
                    "debug_reviews": det_res["debug_turn_count"],
                    "vibe_delegations": det_res["delegation_turn_count"],
                },
                "overall_ownership_score": det_res["overall_ownership_score"],
                "verified_core_techs": det_res["verified_core_techs"],
                "ai_delegated_techs": det_res["ai_delegated_techs"],
                "unsupported_techs": det_res["unsupported_techs"],
                "claim_verdicts": [v.model_dump() for v in det_res["claim_verdicts"]],
                "evidence_ids": ev_ids,
                "chat_context": chat_context[:800],
            },
            ensure_ascii=False,
            indent=2,
        )

        llm_resp = self.llm.chat_json(
            system_prompt=FORENSICS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            role_tag=self.name,
        )
        parsed = llm_resp.parsed_json

        highlights = [str(x) for x in (parsed.get("project_highlights") or []) if str(x).strip()]
        if not highlights:
            highlights = [
                f"基于 {', '.join(det_res['verified_core_techs'][:3]) or 'Python'} 构建 {bundle.project_name}（共 {det_res['total_code_lines']} 行代码）",
                f"跨 {', '.join(det_res['source_tools']) or 'Agent'} 协同开发，完成 {det_res['architectural_turn_count']} 轮架构决策与 {det_res['debug_turn_count']} 轮审阅排错",
            ]

        true_role_summary = str(parsed.get("user_true_role_summary") or "").strip()
        if not true_role_summary:
            true_role_summary = (
                f"用户实证掌控度 {det_res['overall_ownership_score']}%：亲自把控了 "
                f"{', '.join(det_res['verified_core_techs']) or '基础脚本逻辑'}；"
                f"而 {', '.join(det_res['ai_delegated_techs']) or '其余辅助模块'} 主要由 AI 代写生成，需补全实验后方可深入讲述。"
            )

        uncertainties = [str(x) for x in (parsed.get("pending_uncertainties") or []) if str(x).strip()]
        if not uncertainties and det_res["ai_delegated_techs"]:
            uncertainties = [
                f"AI 代劳模块（{', '.join(det_res['ai_delegated_techs'][:3])}）尚未见到用户脱离 AI 的破坏性边界实验记录，标为待核实能力。"
            ]

        # Build structured ClaimDrafts for the Claim-Evidence DAG Ledger
        claims: list[ClaimDraft] = [
            ClaimDraft(
                category="forensics_core",
                epistemic_type=EpistemicType.FACT,
                statement=(
                    f"项目 `{bundle.project_name}` 代码共 {det_res['total_code_lines']} 行，用户实证核心掌握技术栈为："
                    f"{', '.join(det_res['verified_core_techs']) or '仅基础脚本'}（综合掌控度 {det_res['overall_ownership_score']}%）。"
                ),
                structured_data={
                    "verified_core_techs": det_res["verified_core_techs"],
                    "overall_ownership_score": det_res["overall_ownership_score"],
                    "total_code_lines": det_res["total_code_lines"],
                },
                evidence_ids=list(ev_ids),
                critical=True,
            )
        ]

        if det_res["ai_delegated_techs"]:
            claims.append(
                ClaimDraft(
                    category="forensics_blindspot",
                    epistemic_type=EpistemicType.SPECULATION,
                    statement=(
                        f"检出 AI 代劳盲区技术：{', '.join(det_res['ai_delegated_techs'])}；"
                        "代码虽已存在但日志缺乏用户实质设计/排错证据，面试深挖风险高，归为待补全核实项。"
                    ),
                    structured_data={"ai_delegated_techs": det_res["ai_delegated_techs"]},
                    evidence_ids=list(ev_ids),
                    critical=True,
                )
            )

        for cv in det_res["claim_verdicts"]:
             cv_obj: FalseClaimVerdict = cv
             if cv_obj.verdict in ("FABRICATED_DEBUNKED", "OVERCLAIMED_AI"):
                 claims.append(
                     ClaimDraft(
                         category="forensics_debunk",
                         epistemic_type=EpistemicType.FACT,
                         statement=f"证伪/纠偏结论：针对自述『{cv_obj.claim_text}』判定为 {cv_obj.verdict}（{cv_obj.explanation}）",
                         structured_data=cv_obj.model_dump(),
                         evidence_ids=list(ev_ids),
                         critical=True,
                     )
                 )

        ver = self.next_version()
        artifact = ProjectForensicsArtifact(
            artifact_id=f"ART-FORENSICS-v{ver}",
            version=ver,
            invocation_mode=invocation_mode,
            project_id=det_res["project_id"],
            project_name=det_res["project_name"],
            is_portfolio=bool(det_res.get("is_portfolio", False)),
            sub_projects=list(det_res.get("sub_projects") or []),
            source_tools=det_res["source_tools"],
            total_code_lines=det_res["total_code_lines"],
            test_file_count=det_res["test_file_count"],
            user_turn_count=det_res["user_turn_count"],
            architectural_turn_count=det_res["architectural_turn_count"],
            debug_turn_count=det_res["debug_turn_count"],
            delegation_turn_count=det_res["delegation_turn_count"],
            pasted_turn_count=int(det_res.get("pasted_turn_count", 0)),
            overall_ownership_score=det_res["overall_ownership_score"],
            project_highlights=highlights,
            tech_items=det_res["tech_items"],
            verified_core_techs=det_res["verified_core_techs"],
            ai_delegated_techs=det_res["ai_delegated_techs"],
            unsupported_techs=det_res["unsupported_techs"],
            claim_verdicts=det_res["claim_verdicts"],
            pending_uncertainties=uncertainties,
            user_true_role_summary=true_role_summary,
            evidence_ids=list(ev_ids),
            claims=claims,
        )
        chat_reply = str(parsed.get("chat_reply") or true_role_summary).strip()
        if invocation_mode == "group_chat":
            pasted_cnt = int(det_res.get("pasted_turn_count", 0))
            debunk_lines = [
                f"驳回『{v.claim_text[:42]}』（{v.verdict}：{v.explanation}）"
                for v in det_res["claim_verdicts"]
                if v.verdict in ("FABRICATED_DEBUNKED", "OVERCLAIMED_AI")
            ]
            handoff = (
                f"\n【致 @JobMatchAgent @CoachAgent @ResumeAgent 取证边界移交】"
                f"源码共 {det_res['total_code_lines']} 行，实证主导栈 {len(det_res['verified_core_techs'])} 项"
                f"（{', '.join(det_res['verified_core_techs'][:4]) or '基础脚本'}），"
                f"AI 代劳盲区 {len(det_res['ai_delegated_techs'])} 项"
                f"（{', '.join(det_res['ai_delegated_techs'][:4]) or '无'}）"
                + (f"，另已通过长度质疑剥离 {pasted_cnt} 条疑似复制粘贴 Prompt 的虚假加权。" if pasted_cnt else "。")
            )
            if debunk_lines:
                handoff += "\n【证据证伪警示】" + "；".join(debunk_lines) + " —— 严禁下游写入正式简历！"
            chat_reply = f"{chat_reply}{handoff}"
        return artifact, evidences, chat_reply

    def run_standalone(self, payload: dict[str, Any]) -> tuple[ProjectForensicsArtifact, list[EvidenceRecord]]:
        project_input = payload.get("project_bundle") or payload.get("project_id") or payload
        extra_claims = payload.get("extra_claims_to_verify") or []
        artifact, evidences, _ = self.execute(
            project_input=project_input,
            extra_claims_to_verify=extra_claims,
            invocation_mode="standalone",
            step_id=1,
        )
        return artifact, evidences
